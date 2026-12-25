"""Synthetic witnesses for context-bound receptor-local fitting."""

from dataclasses import dataclass, field, replace
from itertools import product
from typing import Literal, Self

import numpy as np
import pytest
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.features.representations import (
    FOUNDATION8_V1,
    FeatureFamily,
    FeatureTerm,
    LigandFeatureCoordinate,
)
from pyedel.features.state_aggregation import materialize_context_matrix
from pyedel.modeling import (
    CandidateConfigurationIdentity,
    CandidateMatrix,
    FittedLearnerIdentity,
    Fold,
    LearnerCandidate,
    ModelingMatrix,
    ReceptorLearner,
    ReceptorMemberError,
    ReceptorView,
    RegressionTarget,
    fit_averaging_regressor,
    fit_predict_receptor_ensemble,
    uniform_mean,
)
from pyedel.receptors.execution import (
    ReceptorClearance,
    StructuralExecutionPlan,
    StructuralExecutionRequest,
)
from pyedel.receptors.leakage import EvaluationContext, ReceptorEligibilityDecision
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)

PARENTS = tuple(
    CompoundIdentity(
        compound_id=f"CMPD_{i:06d}",
        preferred_name=f"Synthetic compound {i}",
    )
    for i in range(1, 5)
)
TARGET = TargetIdentity(
    target_id="TOY_P00001_000001",
    canonical_name="TOY",
    protein_name="Toy protein",
    organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
    preferred_external_identifier=ExternalIdentifier(
        namespace="UniProt", value="P00001"
    ),
)
ORIGINS = tuple(
    ExternalIdentifier(namespace="pdb_entry", value=f"1X{i:02d}") for i in (1, 2)
)
RECEPTORS = tuple(
    ReceptorStateIdentity(
        receptor_state_id=f"RSTATE_{i:06d}",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=TARGET,
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB", value=origin.value
            ),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )
    for i, origin in enumerate(ORIGINS, 1)
)
TERM = FeatureTerm(
    feature_id="toy_structural",
    name="Toy structural term",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="fixture",
    description="Synthetic structural coordinate.",
)
LIGAND = ModelingMatrix(
    compounds=PARENTS,
    coordinates=(
        LigandFeatureCoordinate(
            schema_id=FOUNDATION8_V1.schema_id, term=FOUNDATION8_V1.terms[0]
        ),
    ),
    values=np.asarray([[1.0], [2.0], [3.0], [4.0]], dtype=np.float64),
)
BLOCKS = {
    (parent.compound_id, origin.value): (float(10 * i + j),)
    for i, origin in enumerate(ORIGINS, 1)
    for j, parent in enumerate(PARENTS, 1)
}


def _matrix(
    compounds: tuple[CompoundIdentity, ...], origins: tuple[ExternalIdentifier, ...]
) -> ModelingMatrix:
    return materialize_context_matrix(
        ligand=LIGAND,
        structural_by_pair=BLOCKS,
        compounds=compounds,
        receptors=dict(
            zip((origin.value for origin in ORIGINS), RECEPTORS, strict=True)
        ),
        eligible_origins=tuple(origin.value for origin in origins),
        terms=(TERM,),
        schema_id="toy_v1",
    )


def _inputs(
    *, inner: bool = False, panel: tuple[int, ...] = (0, 1)
) -> tuple[StructuralExecutionPlan, Fold, tuple[ReceptorView, ...], RegressionTarget]:
    context = EvaluationContext(
        outer_fold_id="outer_one", inner_fold_id="inner_one" if inner else None
    )
    fold = Fold(
        fold_id=context.inner_fold_id or context.outer_fold_id,
        training_compounds=PARENTS[:2],
        validation_compounds=PARENTS[2:],
    )
    origins = tuple(ORIGINS[i] for i in panel)
    decision = ReceptorEligibilityDecision(
        policy_id="toy_policy",
        context=context,
        held_out_components=("held_out",),
        excluded_origin_keys=tuple(
            f"pdb_entry:{o.value}" for o in ORIGINS if o not in origins
        ),
        excluded_derivative_keys=(),
        eligible_origin_keys=tuple(f"pdb_entry:{o.value}" for o in origins),
    )
    plan = StructuralExecutionPlan(
        plan_id="toy_plan",
        context=context,
        policy_id=decision.policy_id,
        eligible_receptors=origins,
        requests=tuple(
            StructuralExecutionRequest(
                request_id=f"request_{i}",
                compound=parent,
                clearance=ReceptorClearance(decision=decision, receptor=origin),
            )
            for i, (parent, origin) in enumerate(
                product(fold.validation_compounds, origins)
            )
        ),
        granted_decision=decision,
    )
    views = tuple(
        ReceptorView(
            context=context,
            origin=ORIGINS[i],
            chain_id=None,
            receptor=RECEPTORS[i],
            training=_matrix(fold.training_compounds, (ORIGINS[i],)),
            held_out=_matrix(fold.validation_compounds, (ORIGINS[i],)),
        )
        for i in panel
    )
    target = RegressionTarget(
        target_id="toy_affinity",
        compounds=fold.training_compounds[::-1],
        values=(8.0, 4.0),
        unit="fixture",
        description="Synthetic training-only labels.",
    )
    return plan, fold, views, target


type Mode = Literal[
    "normal", "create_error", "fit_error", "predict_error", "nan", "shape", "reuse"
]


@dataclass
class SpyRegressor:
    offset: float
    mode: Mode
    rows: list[tuple[float, ...]] = field(default_factory=list[tuple[float, ...]])
    labels: list[tuple[float, ...]] = field(default_factory=list[tuple[float, ...]])

    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> Self:
        if self.mode == "fit_error":
            raise RuntimeError("synthetic fit failure")
        self.rows.append(tuple(map(float, x[:, 0])))
        self.labels.append(tuple(map(float, y)))
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if self.mode == "predict_error":
            raise RuntimeError("synthetic prediction failure")
        if self.mode == "nan":
            return np.full(len(x), np.nan, dtype=np.float64)
        if self.mode == "shape":
            return np.zeros((len(x), 1), dtype=np.float64)
        return np.asarray(x[:, 1] + self.offset, dtype=np.float64)


@dataclass
class SpyFactory:
    offset: float = 0.0
    mode: Mode = "normal"
    created: list[SpyRegressor] = field(default_factory=list[SpyRegressor])
    seeds: list[int] = field(default_factory=list[int])

    @property
    def learner_id(self) -> str:
        return "spy"

    def create(self, *, seed: int) -> SpyRegressor:
        if self.mode == "create_error":
            raise RuntimeError("synthetic creation failure")
        self.seeds.append(seed)
        if self.mode == "reuse" and self.created:
            return self.created[0]
        estimator = SpyRegressor(offset=self.offset, mode=self.mode)
        self.created.append(estimator)
        return estimator


def _learner(factory: SpyFactory, index: int = 1) -> ReceptorLearner:
    return ReceptorLearner(
        candidate=CandidateConfigurationIdentity(f"candidate_{index}"),
        member=FittedLearnerIdentity(f"member_{index}"),
        factory=factory,
    )


def _seed(
    context: EvaluationContext,
    receptor: ReceptorStateIdentity,
    member: FittedLearnerIdentity,
) -> int:
    return (
        100 * len(context.context_id)
        + 10 * int(receptor.receptor_state_id[-1])
        + int(member.value[-1])
    )


def test_fits_only_training_rows_and_returns_keyed_tensor() -> None:
    plan, fold, views, target = _inputs()
    first, second = SpyFactory(), SpyFactory(offset=2.0)
    learners = (_learner(first), _learner(second, 2))
    result = fit_predict_receptor_ensemble(
        plan=plan,
        fold=fold,
        views=views[::-1],
        learners=learners,
        training_target=target,
        seed_policy=_seed,
    )
    tensor = result.tensor
    assert tensor.receptors == RECEPTORS[::-1]
    assert tensor.parents == fold.validation_compounds
    assert len(result.fits) == 4
    assert len(tensor.values) == 8
    for factory in (first, second):
        assert len(factory.created) == 2
        assert all(estimator.rows == [(1.0, 2.0)] for estimator in factory.created)
        assert all(estimator.labels == [(4.0, 8.0)] for estimator in factory.created)
    assert tensor.values[PARENTS[2], RECEPTORS[0], learners[0].member] == 13.0
    assert tuple(
        tensor.reduce_receptors(uniform_mean).reduce(uniform_mean).values()
    ) == (19.0, 20.0)
    assert result.fits[0].seed == _seed(plan.context, RECEPTORS[1], learners[0].member)
    assert result.fits[0].candidate == learners[0].candidate
    assert result.plan.fingerprint() == plan.fingerprint()


def test_independent_contexts_can_use_different_panels() -> None:
    factory = SpyFactory()
    learner = _learner(factory)
    for inner, panel in ((False, (0, 1)), (True, (1,))):
        plan, fold, views, target = _inputs(inner=inner, panel=panel)
        result = fit_predict_receptor_ensemble(
            plan=plan,
            fold=fold,
            views=views,
            learners=(learner,),
            training_target=target,
            seed_policy=_seed,
        )
        assert result.tensor.receptors == tuple(RECEPTORS[i] for i in panel)
    assert len(factory.created) == 3
    assert len({id(estimator) for estimator in factory.created}) == 3
    assert len(set(factory.seeds)) == 3


@pytest.mark.parametrize(
    "defect",
    (
        "context",
        "missing_view",
        "rows",
        "schema",
        "wrong_receptor",
        "wrong_origin",
        "duplicate_member",
        "labels",
        "missing_pair",
    ),
)
def test_preflight_rejects_bad_inputs_before_factory_creation(defect: str) -> None:
    plan, fold, views, target = _inputs()
    factory = SpyFactory()
    learners = (_learner(factory),)
    if defect == "context":
        views = (
            replace(views[0], context=EvaluationContext(outer_fold_id="other")),
            views[1],
        )
    elif defect == "missing_view":
        views = views[:1]
    elif defect == "rows":
        views = (replace(views[0], training=views[0].held_out), views[1])
    elif defect == "schema":
        views = (replace(views[0], held_out=views[1].held_out), views[1])
    elif defect == "wrong_receptor":
        views = (
            replace(views[0], training=views[1].training, held_out=views[1].held_out),
            views[1],
        )
    elif defect == "wrong_origin":
        views = (
            replace(views[0], origin=views[1].origin),
            replace(views[1], origin=views[0].origin),
        )
    elif defect == "duplicate_member":
        learners = learners * 2
    elif defect == "labels":
        target = replace(target, compounds=PARENTS[:3], values=(4.0, 8.0, 99.0))
    elif defect == "missing_pair":
        plan = replace(plan, requests=plan.requests[:-1])
    with pytest.raises(ValueError):
        fit_predict_receptor_ensemble(
            plan=plan,
            fold=fold,
            views=views,
            learners=learners,
            training_target=target,
            seed_policy=_seed,
        )
    assert not factory.created


@pytest.mark.parametrize(
    "mode,phase",
    (
        ("create_error", "create"),
        ("fit_error", "fit"),
        ("predict_error", "predict"),
        ("nan", "validate_prediction"),
        ("shape", "validate_prediction"),
        ("reuse", "create"),
    ),
)
def test_member_failures_are_contextual_and_fail_closed(mode: Mode, phase: str) -> None:
    plan, fold, views, target = _inputs()
    learner = _learner(SpyFactory(mode=mode))
    with pytest.raises(ReceptorMemberError) as caught:
        fit_predict_receptor_ensemble(
            plan=plan,
            fold=fold,
            views=views,
            learners=(learner,),
            training_target=target,
            seed_policy=_seed,
        )
    assert caught.value.context == plan.context
    assert caught.value.member == learner.member
    assert caught.value.phase == phase
    assert caught.value.__cause__ is not None


def test_existing_early_fusion_path_remains_available() -> None:
    _, fold, _, target = _inputs()
    training = _matrix(fold.training_compounds, ORIGINS)
    held_out = _matrix(fold.validation_compounds, ORIGINS)
    factories = (SpyFactory(), SpyFactory(offset=2.0))
    candidates = tuple(
        LearnerCandidate(
            candidate_id=f"candidate_{i}", matrix=training, factory=factory
        )
        for i, factory in enumerate(factories, 1)
    )
    model = fit_averaging_regressor(candidates, target, seed=2)
    prediction = model.predict(
        tuple(
            CandidateMatrix(candidate_id=candidate.candidate_id, matrix=held_out)
            for candidate in candidates
        )
    )
    assert prediction.compounds == fold.validation_compounds
    assert prediction.values == (14.0, 15.0)


def test_invalid_seed_policy_fails_before_fit() -> None:
    plan, fold, views, target = _inputs()
    factory = SpyFactory()
    with pytest.raises(ValueError, match="seed"):
        fit_predict_receptor_ensemble(
            plan=plan,
            fold=fold,
            views=views,
            learners=(_learner(factory),),
            training_target=target,
            seed_policy=lambda context, receptor, member: -1,
        )
    assert not factory.created
