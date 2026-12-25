"""Context-bound fitting with explicit structural execution lineage."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np

from pyedel.data.targets import ExternalIdentifier
from pyedel.features.representations import (
    LigandFeatureCoordinate,
    ReceptorFeatureCoordinate,
)
from pyedel.modeling.contracts import (
    Fold,
    RegressionTarget,
    Regressor,
    RegressorFactory,
)
from pyedel.modeling.matrices import (
    AlignedRegressionData,
    ModelingMatrix,
    align_regression_target,
)
from pyedel.modeling.prediction_tensor import (
    CandidateConfigurationIdentity,
    FittedLearnerIdentity,
    PredictionCell,
    PredictionTensor,
)
from pyedel.receptors.execution import StructuralExecutionPlan
from pyedel.receptors.leakage import EvaluationContext
from pyedel.receptors.states import ReceptorStateIdentity


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorView:
    """One registered origin/state binding and its context-specific matrices.

    Origin and chain bindings must come from the caller's verified registry.
    The library checks them against the structural plan, not against filenames.
    """

    context: EvaluationContext
    origin: ExternalIdentifier
    chain_id: str | None
    receptor: ReceptorStateIdentity
    training: ModelingMatrix
    held_out: ModelingMatrix


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorLearner:
    """A caller-selected configuration and its distinct member-axis identity."""

    candidate: CandidateConfigurationIdentity
    member: FittedLearnerIdentity
    factory: RegressorFactory


type ReceptorSeedPolicy = Callable[
    [EvaluationContext, ReceptorStateIdentity, FittedLearnerIdentity], int
]
type MemberPhase = Literal["create", "fit", "predict", "validate_prediction"]


class ReceptorMemberError(RuntimeError):
    """A member failed; no partial tensor is returned."""

    def __init__(
        self,
        *,
        context: EvaluationContext,
        receptor: ReceptorStateIdentity,
        member: FittedLearnerIdentity,
        phase: MemberPhase,
    ) -> None:
        self.context = context
        self.receptor = receptor
        self.member = member
        self.phase = phase
        super().__init__(
            f"{context.context_id}/{receptor.receptor_state_id}/{member.value}: {phase}"
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorFitReceipt:
    """Identity and fit provenance for one receptor/member coordinate."""

    receptor: ReceptorStateIdentity
    origin: ExternalIdentifier
    chain_id: str | None
    member: FittedLearnerIdentity
    candidate: CandidateConfigurationIdentity
    learner_id: str
    seed: int
    coordinate_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorEnsemblePrediction:
    """Complete held-out tensor and the provenance of its training operation."""

    plan: StructuralExecutionPlan
    fold: Fold
    target_id: str
    target_unit: str
    fits: tuple[ReceptorFitReceipt, ...]
    tensor: PredictionTensor[FittedLearnerIdentity]


def _is_feature_coordinate(value: object) -> bool:
    return isinstance(value, (LigandFeatureCoordinate, ReceptorFeatureCoordinate))


def _valid_member_identities(candidate: object, member: object) -> bool:
    return isinstance(candidate, CandidateConfigurationIdentity) and isinstance(
        member, FittedLearnerIdentity
    )


def _valid_seed(seed: object) -> bool:
    return isinstance(seed, int) and not isinstance(seed, bool) and 0 <= seed < 2**32


def _validate_view(
    view: ReceptorView, plan: StructuralExecutionPlan, fold: Fold
) -> None:
    if view.context != plan.context:
        raise ValueError("Receptor view belongs to another context.")
    if view.training.compounds != fold.training_compounds:
        raise ValueError("Training rows must match the ordered training membership.")
    if view.held_out.compounds != fold.validation_compounds:
        raise ValueError("Held-out rows must match the ordered validation membership.")
    if view.training.coordinates != view.held_out.coordinates:
        raise ValueError("Training and held-out feature schemas differ.")
    for matrix in (view.training, view.held_out):
        structural = tuple(
            coordinate
            for coordinate in matrix.coordinates
            if isinstance(coordinate, ReceptorFeatureCoordinate)
        )
        if not structural or not all(
            coordinate.receptor_state == view.receptor
            and coordinate.receptor_state.structure_reference
            == view.receptor.structure_reference
            and coordinate.receptor_state.construct == view.receptor.construct
            and coordinate.receptor_state.construct.target
            == view.receptor.construct.target
            for coordinate in structural
        ):
            raise ValueError("Receptor feature coordinates do not match the view.")
        if not all(map(_is_feature_coordinate, matrix.coordinates)):
            raise ValueError("Unknown feature coordinate type.")
        if not np.isfinite(matrix.values).all():
            raise ValueError("Receptor view contains non-finite features.")
    reference = view.receptor.structure_reference.structure_identifier
    if (
        view.origin.namespace.casefold() == "pdb_entry"
        and reference.namespace.casefold() in {"pdb", "pdb_entry"}
        and view.origin.value.casefold() != reference.value.casefold()
    ):
        raise ValueError(
            "Registered origin contradicts the receptor structure reference."
        )


def validate_receptor_views(
    plan: StructuralExecutionPlan,
    fold: Fold,
    views: tuple[ReceptorView, ...],
) -> None:
    """Validate the structural roster and ordered context matrices before fitting."""
    expected_fold = plan.context.inner_fold_id or plan.context.outer_fold_id
    if fold.fold_id != expected_fold:
        raise ValueError("Fold does not match the structural plan context.")
    if not views:
        raise ValueError("Receptor axis must be nonempty.")
    if len({view.receptor for view in views}) != len(views):
        raise ValueError("Duplicate receptor state.")
    if len({view.receptor.construct.target for view in views}) != 1:
        raise ValueError("Receptor views must belong to one biological target.")
    bindings = {(view.origin, view.chain_id) for view in views}
    if len(bindings) != len(views):
        raise ValueError("Duplicate registered origin/chain binding.")
    if {view.origin for view in views} != set(plan.eligible_receptors):
        raise ValueError("Receptor views must cover the declared eligible origin pool.")
    if any(
        request.clearance.decision != plan.granted_decision for request in plan.requests
    ):
        raise ValueError("Structural request has a different eligibility decision.")
    expected = {
        (parent, view.origin, view.chain_id)
        for parent in fold.validation_compounds
        for view in views
    }
    actual = {
        (request.compound, request.clearance.receptor, request.chain_id)
        for request in plan.requests
    }
    if actual != expected or len(actual) != len(plan.requests):
        raise ValueError("Structural plan must cover exactly the held-out view pairs.")
    for view in views:
        _validate_view(view, plan, fold)


def fit_predict_receptor_ensemble(
    *,
    plan: StructuralExecutionPlan,
    fold: Fold,
    views: tuple[ReceptorView, ...],
    learners: tuple[ReceptorLearner, ...],
    training_target: RegressionTarget,
    seed_policy: ReceptorSeedPolicy,
) -> ReceptorEnsemblePrediction:
    """Fit each receptor/member pair independently and predict held-out rows.

    The caller supplies frozen context membership, the verified registry binding,
    candidate choices and a deterministic seed policy. Preprocessing learned from
    data belongs inside the fresh estimator returned by each factory. This
    operation performs no selection, weighting, or evaluation using held-out labels.
    """
    if not views or not learners:
        raise ValueError("Receptor and member axes must be nonempty.")
    validate_receptor_views(plan, fold, views)
    if any(
        not _valid_member_identities(learner.candidate, learner.member)
        for learner in learners
    ):
        raise ValueError("Candidate and fitted member identities have different types.")
    if len({learner.member for learner in learners}) != len(learners):
        raise ValueError("Duplicate fitted member identity.")
    aligned: tuple[AlignedRegressionData, ...] = tuple(
        align_regression_target(view.training, training_target) for view in views
    )
    seeds = tuple(
        tuple(
            seed_policy(plan.context, view.receptor, learner.member)
            for learner in learners
        )
        for view in views
    )
    if not all(_valid_seed(seed) for row in seeds for seed in row):
        raise ValueError("Every member seed must be an integer in [0, 2**32).")
    created: list[Regressor] = []
    cells: list[PredictionCell[FittedLearnerIdentity]] = []
    receipts: list[ReceptorFitReceipt] = []
    for view, data, row_seeds in zip(views, aligned, seeds, strict=True):
        for learner, seed in zip(learners, row_seeds, strict=True):
            phase: MemberPhase = "create"
            try:
                estimator = learner.factory.create(seed=seed)
                if any(estimator is previous for previous in created):
                    raise ValueError("Factory reused an estimator in this context.")
                created.append(estimator)
                phase = "fit"
                fitted = estimator.fit(data.x.copy(), data.y.copy())
                if fitted is not estimator:
                    if any(fitted is previous for previous in created):
                        raise ValueError("Fit returned a previously used estimator.")
                    created.append(fitted)
                phase = "predict"
                prediction = fitted.predict(view.held_out.values.copy())
                phase = "validate_prediction"
                if (
                    prediction.shape != (len(view.held_out.compounds),)
                    or prediction.dtype.kind not in "fiu"
                    or not np.isfinite(prediction).all()
                ):
                    raise ValueError(
                        "Expected one finite real prediction per held-out parent."
                    )
                cells.extend(
                    PredictionCell(
                        plan.context.context_id,
                        parent,
                        view.receptor,
                        learner.member,
                        float(value),
                    )
                    for parent, value in zip(
                        view.held_out.compounds, prediction, strict=True
                    )
                )
                receipts.append(
                    ReceptorFitReceipt(
                        receptor=view.receptor,
                        origin=view.origin,
                        chain_id=view.chain_id,
                        member=learner.member,
                        candidate=learner.candidate,
                        learner_id=learner.factory.learner_id,
                        seed=seed,
                        coordinate_ids=view.training.coordinate_ids,
                    )
                )
            except Exception as error:
                raise ReceptorMemberError(
                    context=plan.context,
                    receptor=view.receptor,
                    member=learner.member,
                    phase=phase,
                ) from error
    return ReceptorEnsemblePrediction(
        plan=plan,
        fold=fold,
        target_id=training_target.target_id,
        target_unit=training_target.unit,
        fits=tuple(receipts),
        tensor=PredictionTensor(
            context_id=plan.context.context_id,
            parents=fold.validation_compounds,
            receptors=tuple(view.receptor for view in views),
            members=tuple(learner.member for learner in learners),
            cells=cells,
        ),
    )
