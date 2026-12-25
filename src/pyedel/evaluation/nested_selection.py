"""Grouped nested selection over explicit joint or receptor-local views."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from statistics import fmean
from types import MappingProxyType
from typing import Self
from weakref import WeakValueDictionary

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.assignments import FoldAssignment, verify_fold_assignment
from pyedel.evaluation.contracts import LeakageGroup
from pyedel.evaluation.fitting_contract import derive_seed
from pyedel.evaluation.nested import NestedEvaluationPlan
from pyedel.features.representations import ReceptorFeatureCoordinate
from pyedel.modeling.contracts import (
    Fold,
    FoldPlan,
    RegressionTarget,
    Regressor,
    RegressorFactory,
)
from pyedel.modeling.ensembles import (
    CandidateMatrix,
    LearnerCandidate,
    fit_averaging_regressor,
)
from pyedel.modeling.matrices import ModelingMatrix
from pyedel.modeling.prediction_tensor import (
    AxisPredictions,
    CandidateConfigurationIdentity,
    FittedLearnerIdentity,
    PredictionReducer,
    PredictionTensor,
    ordered_tensor_values,
)
from pyedel.modeling.receptor_ensemble import (
    ReceptorEnsemblePrediction,
    ReceptorLearner,
    ReceptorView,
    fit_predict_receptor_ensemble,
    validate_receptor_views,
)
from pyedel.receptors.execution import StructuralExecutionPlan
from pyedel.receptors.leakage import EvaluationContext
from pyedel.receptors.states import ReceptorStateIdentity

type ReceptorReduction = PredictionReducer[
    tuple[CompoundIdentity, FittedLearnerIdentity], ReceptorStateIdentity
]
type CandidateReduction = PredictionReducer[
    CompoundIdentity, CandidateConfigurationIdentity
]


def _require_candidate_identity(value: object) -> None:
    if not isinstance(value, CandidateConfigurationIdentity):
        raise ValueError("Candidate identity must be a configuration identity.")


def _require_seed(value: object) -> None:
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value < 2**32:
        raise ValueError("Master seed must be an integer in [0, 2**32).")


@dataclass(frozen=True, slots=True, kw_only=True)
class SelectionCandidate:
    """One fixed candidate configuration with caller-declared family membership."""

    identity: CandidateConfigurationIdentity
    family_id: str
    factory: RegressorFactory

    def __post_init__(self) -> None:
        _require_candidate_identity(self.identity)
        if not self.family_id or self.family_id != self.family_id.strip():
            raise ValueError("Family identity must be nonempty without padding.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorSelectionContext:
    """Authorized receptor-local feature matrices for one partition."""

    plan: StructuralExecutionPlan
    views: tuple[ReceptorView, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class JointSelectionContext(ReceptorSelectionContext):
    """Early-fusion matrices containing exactly the supplied local feature blocks."""

    training: ModelingMatrix
    held_out: ModelingMatrix


@dataclass(frozen=True, slots=True, kw_only=True)
class JointFitReceipt:
    candidate: CandidateConfigurationIdentity
    learner_id: str
    seed: int
    coordinate_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class ContextCandidatePredictions:
    """Context-reduced candidate predictions and actual fit lineage."""

    plan: StructuralExecutionPlan
    fold: Fold
    predictions: AxisPredictions[CandidateConfigurationIdentity]
    receptor_fit: ReceptorEnsemblePrediction | None = None
    joint_fits: tuple[JointFitReceipt, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class SelectionScore:
    candidate: CandidateConfigurationIdentity
    family_id: str
    pooled_mae: float
    validation_count: int


@dataclass(frozen=True, slots=True, kw_only=True)
class NestedSelectionResult:
    """One outer assessment, without outer-test labels or scores."""

    assignment_fingerprint: str
    nested_plan_id: str
    outer_fold: Fold
    target_id: str
    target_unit: str
    master_seed: int
    scores: tuple[SelectionScore, ...]
    selected: tuple[SelectionScore, ...]
    inner_predictions: tuple[ContextCandidatePredictions, ...]
    outer_predictions: ContextCandidatePredictions
    predictions: Mapping[CompoundIdentity, float]


class _EstimatorRegistry:
    """Detect live estimator reuse without retaining weak-referenceable models."""

    def __init__(self) -> None:
        self._weak: WeakValueDictionary[int, Regressor] = WeakValueDictionary()
        self._strong: dict[int, Regressor] = {}

    def register(self, estimator: Regressor) -> None:
        key = id(estimator)
        if self._weak.get(key) is estimator or self._strong.get(key) is estimator:
            raise ValueError("Factory or fit reused an estimator across nested fits.")
        try:
            self._weak[key] = estimator
        except TypeError:
            self._strong[key] = estimator


@dataclass(slots=True)
class _FreshFactory:
    """Guard factory instance reuse across all fits of this outer assessment."""

    factory: RegressorFactory
    created: _EstimatorRegistry
    seeds: list[int]

    @property
    def learner_id(self) -> str:
        return self.factory.learner_id

    def create(self, *, seed: int) -> Regressor:
        estimator = self.factory.create(seed=seed)
        self.created.register(estimator)
        self.seeds.append(seed)
        return _GuardedRegressor(estimator, self.created)


@dataclass(slots=True)
class _GuardedRegressor:
    """Retain the actual fitted object and reject reuse of a returned estimator."""

    estimator: Regressor
    created: _EstimatorRegistry

    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> Self:
        fitted = self.estimator.fit(x.copy(), y.copy())
        if fitted is not self.estimator:
            self.created.register(fitted)
        self.estimator = fitted
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return self.estimator.predict(x.copy())


def _subset_target(
    target: RegressionTarget,
    values: Mapping[CompoundIdentity, float],
    compounds: tuple[CompoundIdentity, ...],
) -> RegressionTarget:
    return RegressionTarget(
        target_id=target.target_id,
        compounds=compounds,
        values=tuple(values[parent] for parent in compounds),
        unit=target.unit,
        description=target.description,
    )


def _verify_joint(context: JointSelectionContext, fold: Fold) -> None:
    if context.training.coordinates != context.held_out.coordinates:
        raise ValueError("Joint training and held-out feature schemas differ.")
    for training, joint, parents in (
        (True, context.training, fold.training_compounds),
        (False, context.held_out, fold.validation_compounds),
    ):
        if joint.compounds != parents:
            raise ValueError("Joint matrix does not match ordered fold membership.")
        index = {key: i for i, key in enumerate(joint.coordinate_ids)}
        covered: set[str] = set()
        for view in context.views:
            local = view.training if training else view.held_out
            for i, key in enumerate(local.coordinate_ids):
                j = index.get(key)
                if (
                    j is None
                    or joint.coordinates[j] != local.coordinates[i]
                    or not np.array_equal(joint.values[:, j], local.values[:, i])
                ):
                    raise ValueError(
                        "Joint features differ from authorized local views."
                    )
                joint_coordinate = joint.coordinates[j]
                if isinstance(joint_coordinate, ReceptorFeatureCoordinate):
                    state = joint_coordinate.receptor_state
                    if (
                        state.structure_reference != view.receptor.structure_reference
                        or state.construct != view.receptor.construct
                        or state.construct.target != view.receptor.construct.target
                    ):
                        raise ValueError(
                            "Joint receptor lineage differs from local view."
                        )
                covered.add(key)
        if covered != set(index):
            raise ValueError("Joint features contain unauthorized coordinates.")


def _context_predictions(
    *,
    context: ReceptorSelectionContext,
    fold: Fold,
    candidates: tuple[SelectionCandidate, ...],
    target: RegressionTarget,
    master_seed: int,
    receptor_reducer: ReceptorReduction | None,
    created: _EstimatorRegistry,
) -> ContextCandidatePredictions:
    members = tuple(FittedLearnerIdentity(c.identity.value) for c in candidates)
    identities = tuple(c.identity for c in candidates)
    if isinstance(context, JointSelectionContext):
        values: dict[
            tuple[CompoundIdentity, CandidateConfigurationIdentity], float
        ] = {}
        receipts: list[JointFitReceipt] = []
        for candidate in candidates:
            factory = _FreshFactory(candidate.factory, created, [])
            seed = derive_seed(
                master_seed, context.plan.context.context_id, candidate.identity.value
            )
            fitted = fit_averaging_regressor(
                (
                    LearnerCandidate(
                        candidate_id="candidate",
                        matrix=context.training,
                        factory=factory,
                    ),
                ),
                target,
                seed=seed,
            )
            prediction = fitted.predict(
                (CandidateMatrix(candidate_id="candidate", matrix=context.held_out),)
            )
            if prediction.compounds != fold.validation_compounds:
                raise ValueError("Joint predictions have incorrect parent identities.")
            for parent, value in zip(
                prediction.compounds, prediction.values, strict=True
            ):
                values[parent, candidate.identity] = value
            receipts.append(
                JointFitReceipt(
                    candidate=candidate.identity,
                    learner_id=factory.learner_id,
                    seed=factory.seeds[0],
                    coordinate_ids=context.training.coordinate_ids,
                )
            )
        return ContextCandidatePredictions(
            plan=context.plan,
            fold=fold,
            predictions=AxisPredictions(
                context_id=context.plan.context.context_id,
                parents=fold.validation_compounds,
                remaining_axis=identities,
                values=values,
            ),
            joint_fits=tuple(receipts),
        )

    if receptor_reducer is None:
        raise ValueError(
            "Receptor-local fitting requires an explicit receptor reducer."
        )
    result = fit_predict_receptor_ensemble(
        plan=context.plan,
        fold=fold,
        views=context.views,
        learners=tuple(
            ReceptorLearner(
                candidate=candidate.identity,
                member=member,
                factory=_FreshFactory(candidate.factory, created, []),
            )
            for candidate, member in zip(candidates, members, strict=True)
        ),
        training_target=target,
        seed_policy=lambda ctx, receptor, member: derive_seed(
            master_seed, ctx.context_id, receptor.receptor_state_id, member.value
        ),
    )
    reduced = result.tensor.reduce_receptors(receptor_reducer)
    return ContextCandidatePredictions(
        plan=context.plan,
        fold=fold,
        predictions=AxisPredictions(
            context_id=reduced.context_id,
            parents=reduced.parents,
            remaining_axis=identities,
            values={
                (parent, candidate): reduced.values[parent, member]
                for parent in reduced.parents
                for candidate, member in zip(identities, members, strict=True)
            },
        ),
        receptor_fit=result,
    )


def select_nested_outer_fold(
    *,
    outer_plan: FoldPlan,
    nested_plan: NestedEvaluationPlan,
    assignment: FoldAssignment,
    groups: tuple[LeakageGroup, ...],
    outer_fold_id: str,
    contexts: tuple[ReceptorSelectionContext, ...],
    candidates: tuple[SelectionCandidate, ...],
    training_target: RegressionTarget,
    master_seed: int,
    member_reducer: CandidateReduction,
    receptor_reducer: ReceptorReduction | None = None,
) -> NestedSelectionResult:
    """Select one configuration per family by pooled inner OOF MAE, then refit.

    Only labels from this outer training fold are accepted. Ties use lexical
    candidate identity. The caller supplies verified context-local features,
    immutable grouping and eligibility evidence, and fixed label-free reducers.
    No held-out outer labels are needed or scored by this operation.
    """
    if {fold.fold_id: fold for fold in outer_plan.folds} != {
        item.outer_fold.fold_id: item.outer_fold for item in nested_plan.folds
    }:
        raise ValueError("Outer and nested plans differ.")
    if {p.compound_id for g in groups for p in g.compounds} != {
        item.compound_id for item in assignment.assignments
    }:
        raise ValueError("Group universe differs from the frozen assignment.")
    verify_fold_assignment(
        assignment, outer_plan=outer_plan, nested=nested_plan, groups=groups
    )
    selected_fold = next(
        (
            item
            for item in nested_plan.folds
            if item.outer_fold.fold_id == outer_fold_id
        ),
        None,
    )
    if selected_fold is None:
        raise ValueError("Unknown outer fold.")
    outer = selected_fold.outer_fold
    if set(training_target.compounds) != set(outer.training_compounds):
        raise ValueError("Target must contain exactly the outer training labels.")
    if not candidates or len({c.identity for c in candidates}) != len(candidates):
        raise ValueError("Candidate identities must be nonempty and unique.")
    _require_seed(master_seed)
    ordered = tuple(sorted(candidates, key=lambda c: c.identity.value))
    inner = tuple(sorted(selected_fold.inner_plan.folds, key=lambda f: f.fold_id))
    outer_context = EvaluationContext(outer_fold_id=outer_fold_id)
    partitions = {outer_context: outer} | {
        EvaluationContext(outer_fold_id=outer_fold_id, inner_fold_id=f.fold_id): f
        for f in inner
    }
    by_context = {context.plan.context: context for context in contexts}
    if len(by_context) != len(contexts) or set(by_context) != set(partitions):
        raise ValueError("Contexts must cover the outer and inner folds exactly.")
    if len({c.plan.policy_id for c in contexts}) != 1:
        raise ValueError("Nested contexts must use one eligibility policy.")
    joint = isinstance(by_context[outer_context], JointSelectionContext)
    component_of = {p: g.group_id for g in groups for p in g.compounds}
    for key, fold in partitions.items():
        context = by_context[key]
        if isinstance(context, JointSelectionContext) != joint:
            raise ValueError("Cannot mix joint and receptor-local selection contexts.")
        validate_receptor_views(context.plan, fold, context.views)
        held_out = {
            component_of[parent]
            for parent in (*outer.validation_compounds, *fold.validation_compounds)
        }
        if set(context.plan.granted_decision.held_out_components) != held_out:
            raise ValueError("Eligibility does not cover the complete held-out scope.")
        if isinstance(context, JointSelectionContext):
            _verify_joint(context, fold)
        elif receptor_reducer is None:
            raise ValueError("Receptor-local selection requires a receptor reducer.")
    if len({v.receptor.construct.target for c in contexts for v in c.views}) != 1:
        raise ValueError("Nested contexts must belong to one biological target.")
    truth = dict(zip(training_target.compounds, training_target.values, strict=True))
    created = _EstimatorRegistry()
    inner_results = tuple(
        _context_predictions(
            context=by_context[key],
            fold=fold,
            candidates=ordered,
            target=_subset_target(training_target, truth, fold.training_compounds),
            master_seed=master_seed,
            receptor_reducer=receptor_reducer,
            created=created,
        )
        for key, fold in partitions.items()
        if key != outer_context
    )
    pooled: dict[CompoundIdentity, ContextCandidatePredictions] = {}
    for result in inner_results:
        for parent in result.predictions.parents:
            if parent in pooled:
                raise ValueError("Duplicate inner held-out prediction parent.")
            pooled[parent] = result
    if set(pooled) != set(truth):
        raise ValueError("Inner predictions must cover outer training parents exactly.")
    scores = tuple(
        SelectionScore(
            candidate=candidate.identity,
            family_id=candidate.family_id,
            pooled_mae=fmean(
                abs(pooled[p].predictions.values[p, candidate.identity] - truth[p])
                for p in sorted(truth, key=lambda p: p.compound_id)
            ),
            validation_count=len(truth),
        )
        for candidate in ordered
    )
    if not all(isfinite(score.pooled_mae) for score in scores):
        raise ValueError("Pooled candidate scores must be finite.")
    winners = {
        min(
            (score for score in scores if score.family_id == family),
            key=lambda score: (score.pooled_mae, score.candidate.value),
        ).candidate
        for family in {c.family_id for c in ordered}
    }
    chosen = tuple(c for c in ordered if c.identity in winners)
    outer_result = _context_predictions(
        context=by_context[outer_context],
        fold=outer,
        candidates=chosen,
        target=_subset_target(training_target, truth, outer.training_compounds),
        master_seed=master_seed,
        receptor_reducer=receptor_reducer,
        created=created,
    )
    return NestedSelectionResult(
        assignment_fingerprint=assignment.fingerprint(),
        nested_plan_id=nested_plan.plan_id,
        outer_fold=outer,
        target_id=training_target.target_id,
        target_unit=training_target.unit,
        master_seed=master_seed,
        scores=scores,
        selected=tuple(score for score in scores if score.candidate in winners),
        inner_predictions=inner_results,
        outer_predictions=outer_result,
        predictions=outer_result.predictions.reduce(member_reducer),
    )


def first_minimum_index(values: tuple[float, ...], *, tolerance: float) -> int:
    """Select the first supplied candidate within tolerance of the minimum."""
    if not values or not all(map(isfinite, values)):
        raise ValueError("Candidate losses must be nonempty and finite.")
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tie tolerance must be nonnegative and finite.")
    best = min(values)
    return next(i for i, value in enumerate(values) if value <= best + tolerance)


def pooled_tensor_mae(
    tensors: tuple[PredictionTensor[CandidateConfigurationIdentity], ...],
    target: RegressionTarget,
    *,
    receptor: ReceptorStateIdentity | None = None,
) -> Mapping[CandidateConfigurationIdentity, float]:
    """Score ordered inner partitions against exact outer-training coverage."""
    if not tensors:
        raise ValueError("Inner partitions are required.")
    truth = dict(zip(target.compounds, target.values, strict=True))
    parents = tuple(parent for tensor in tensors for parent in tensor.parents)
    if len(parents) != len(set(parents)) or set(parents) != set(truth):
        raise ValueError("Inner partitions must exactly cover training compounds.")
    members = tensors[0].members
    errors: list[NDArray[np.float64]] = []
    for tensor in tensors:
        if tensor.members != members:
            raise ValueError("Candidate-axis order changed across partitions.")
        values = ordered_tensor_values(tensor)
        reductions = (
            values.mean(axis=1)
            if receptor is None
            else values[:, tensor.receptors.index(receptor), :]
        )
        labels = np.asarray(
            [truth[parent] for parent in tensor.parents], dtype=np.float64
        )
        errors.append(np.abs(reductions - labels[:, None]))
    losses = np.concatenate(errors, axis=0).mean(axis=0)
    if not np.isfinite(losses).all():
        raise ValueError("Pooled losses must be finite.")
    return MappingProxyType(dict(zip(members, map(float, losses), strict=True)))


@dataclass(frozen=True, slots=True)
class SharedCandidateSelection:
    """One selected candidate per ordered family and a reference-only choice."""

    selected: tuple[SelectionScore, ...]
    reference_scores: tuple[float, ...]
    reference_family: str


def select_shared_candidates(
    tensors: tuple[PredictionTensor[CandidateConfigurationIdentity], ...],
    target: RegressionTarget,
    *,
    families: tuple[str, ...],
    candidate_families: Mapping[CandidateConfigurationIdentity, str],
    reference: ReceptorStateIdentity,
    tolerance: float,
) -> SharedCandidateSelection:
    """Select ordered family winners by pooled receptor-averaged error."""
    losses = pooled_tensor_mae(tensors, target)
    reference_losses = pooled_tensor_mae(tensors, target, receptor=reference)
    if (
        len(set(families)) != len(families)
        or set(candidate_families) != set(losses)
        or set(candidate_families.values()) != set(families)
    ):
        raise ValueError("Candidate family coverage is invalid.")
    selected: list[SelectionScore] = []
    for family in families:
        candidates = tuple(key for key in losses if candidate_families[key] == family)
        index = first_minimum_index(
            tuple(losses[key] for key in candidates), tolerance=tolerance
        )
        key = candidates[index]
        selected.append(
            SelectionScore(
                candidate=key,
                family_id=family,
                pooled_mae=losses[key],
                validation_count=len(target.compounds),
            )
        )
    scores = tuple(reference_losses[choice.candidate] for choice in selected)
    reference_choice = first_minimum_index(scores, tolerance=tolerance)
    return SharedCandidateSelection(tuple(selected), scores, families[reference_choice])
