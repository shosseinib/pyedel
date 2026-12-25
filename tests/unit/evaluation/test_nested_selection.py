"""Synthetic grouped selection witnesses. No research cohort is used."""

from dataclasses import dataclass, field, replace
from itertools import product
from typing import Self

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
from pyedel.evaluation import (
    FoldAssignment,
    JointSelectionContext,
    LeakageGroup,
    NestedEvaluationPlan,
    NestedSelectionResult,
    ReceptorSelectionContext,
    SelectionCandidate,
    build_fold_assignment,
    build_nested_evaluation_plan,
    select_nested_outer_fold,
)
from pyedel.features.representations import (
    FOUNDATION8_V1,
    FeatureFamily,
    FeatureTerm,
    LigandFeatureCoordinate,
)
from pyedel.features.state_aggregation import materialize_context_matrix
from pyedel.modeling import (
    CandidateConfigurationIdentity,
    Fold,
    FoldPlan,
    ModelingMatrix,
    ReceptorMemberError,
    ReceptorView,
    RegressionTarget,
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
        preferred_name=f"Synthetic nested parent {i}",
    )
    for i in range(1, 7)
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
    values=np.asarray([[float(i)] for i in range(1, 7)], dtype=np.float64),
)
BLOCKS = {
    (parent.compound_id, origin.value): (float(2 * i),)
    for i, origin in enumerate(ORIGINS)
    for parent in PARENTS
}
GROUPS = (
    LeakageGroup(group_id="group_a", compounds=PARENTS[:1]),
    LeakageGroup(group_id="group_b", compounds=PARENTS[1:3]),
    LeakageGroup(group_id="group_c", compounds=PARENTS[3:]),
)


def _matrix(
    parents: tuple[CompoundIdentity, ...], panel: tuple[int, ...]
) -> ModelingMatrix:
    return materialize_context_matrix(
        ligand=LIGAND,
        structural_by_pair=BLOCKS,
        compounds=parents,
        receptors=dict(zip((o.value for o in ORIGINS), RECEPTORS, strict=True)),
        eligible_origins=tuple(ORIGINS[i].value for i in panel),
        terms=(TERM,),
        schema_id="toy_v1",
    )


def _fold(
    fold_id: str, held_out: LeakageGroup, other: tuple[LeakageGroup, ...]
) -> Fold:
    return Fold(
        fold_id=fold_id,
        training_compounds=tuple(p for g in other for p in g.compounds),
        validation_compounds=held_out.compounds,
    )


def _context(
    outer: Fold,
    fold: Fold,
    *,
    panel: tuple[int, ...],
    joint: bool,
) -> ReceptorSelectionContext:
    context = EvaluationContext(
        outer_fold_id=outer.fold_id,
        inner_fold_id=None if fold == outer else fold.fold_id,
    )
    held_out = set(outer.validation_compounds) | set(fold.validation_compounds)
    components = tuple(g.group_id for g in GROUPS if set(g.compounds) & held_out)
    origins = tuple(ORIGINS[i] for i in panel)
    decision = ReceptorEligibilityDecision(
        policy_id="toy_policy",
        context=context,
        held_out_components=components,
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
            training=_matrix(fold.training_compounds, (i,)),
            held_out=_matrix(fold.validation_compounds, (i,)),
        )
        for i in panel
    )
    if joint:
        return JointSelectionContext(
            plan=plan,
            views=views,
            training=_matrix(fold.training_compounds, panel),
            held_out=_matrix(fold.validation_compounds, panel),
        )
    return ReceptorSelectionContext(plan=plan, views=views)


@dataclass(slots=True)
class ToyRegressor:
    offset: float
    fits: list[tuple[tuple[float, ...], tuple[float, ...]]]

    def fit(self, x: NDArray[np.float64], y: NDArray[np.float64]) -> Self:
        self.fits.append((tuple(map(float, x[:, 0])), tuple(map(float, y))))
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(np.mean(x[:, 1:], axis=1) + self.offset, dtype=np.float64)


@dataclass(slots=True)
class ToyFactory:
    offset: float
    reuse: bool = False
    created: list[ToyRegressor] = field(default_factory=list[ToyRegressor])
    fits: list[tuple[tuple[float, ...], tuple[float, ...]]] = field(
        default_factory=list[tuple[tuple[float, ...], tuple[float, ...]]]
    )
    seeds: list[int] = field(default_factory=list[int])

    @property
    def learner_id(self) -> str:
        return "toy"

    def create(self, *, seed: int) -> ToyRegressor:
        self.seeds.append(seed)
        if self.reuse and self.created:
            return self.created[0]
        estimator = ToyRegressor(self.offset, self.fits)
        self.created.append(estimator)
        return estimator


@dataclass(frozen=True, slots=True)
class Fixture:
    outer: FoldPlan
    nested: NestedEvaluationPlan
    assignment: FoldAssignment
    contexts: tuple[ReceptorSelectionContext, ...]
    candidates: tuple[SelectionCandidate, ...]
    factories: tuple[ToyFactory, ...]
    target: RegressionTarget


def _fixture(*, joint: bool = False, reuse: bool = False) -> Fixture:
    outer = FoldPlan(
        plan_id="outer",
        folds=tuple(
            _fold(f"outer_{i}", g, tuple(other for other in GROUPS if other != g))
            for i, g in enumerate(GROUPS)
        ),
    )
    inner = tuple(
        FoldPlan(
            plan_id="inner",
            folds=tuple(
                _fold(
                    f"inner_{i}",
                    g,
                    tuple(other for other in GROUPS if other not in (g, held)),
                )
                for i, g in enumerate(GROUPS)
                if g != held
            ),
        )
        for held in GROUPS
    )
    nested = build_nested_evaluation_plan(
        plan_id="nested", outer_plan=outer, inner_plans=inner
    )
    assignment = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=GROUPS, seed=7
    )
    outer_fold = outer.folds[0]
    contexts = (
        _context(outer_fold, outer_fold, panel=(0, 1), joint=joint),
        _context(outer_fold, inner[0].folds[0], panel=(0,), joint=joint),
        _context(outer_fold, inner[0].folds[1], panel=(0, 1), joint=joint),
    )
    factories = tuple(
        ToyFactory(offset, reuse=reuse) for offset in (0.0, 10.0, 10.0, 4.0)
    )
    candidates = tuple(
        SelectionCandidate(
            identity=CandidateConfigurationIdentity(name),
            family_id=family,
            factory=factory,
        )
        for name, family, factory in zip(
            ("a", "b", "c", "d"), ("one", "one", "one", "two"), factories, strict=True
        )
    )
    target = RegressionTarget(
        target_id="toy_affinity",
        compounds=PARENTS[1:],
        values=(0.0, 0.0, 11.0, 11.0, 11.0),
        unit="fixture",
        description="Synthetic outer training labels.",
    )
    return Fixture(outer, nested, assignment, contexts, candidates, factories, target)


def _run(fixture: Fixture) -> NestedSelectionResult:
    return select_nested_outer_fold(
        outer_plan=fixture.outer,
        nested_plan=fixture.nested,
        assignment=fixture.assignment,
        groups=GROUPS,
        outer_fold_id="outer_0",
        contexts=fixture.contexts,
        candidates=fixture.candidates,
        training_target=fixture.target,
        master_seed=19,
        receptor_reducer=uniform_mean,
        member_reducer=uniform_mean,
    )


@pytest.mark.parametrize("joint", [False, True])
def test_pooled_selection_tie_and_outer_refit(joint: bool) -> None:
    fixture = _fixture(joint=joint)
    result = _run(fixture)
    assert tuple(s.pooled_mae for s in result.scores) == (6.0, 4.0, 4.0, 5.2)
    assert tuple(s.candidate.value for s in result.selected) == ("b", "d")
    assert all(s.validation_count == 5 for s in result.scores)
    assert result.predictions == {PARENTS[0]: 8.0}
    assert result.assignment_fingerprint == fixture.assignment.fingerprint()
    assert len(result.inner_predictions) == 2
    assert tuple(len(r.plan.eligible_receptors) for r in result.inner_predictions) == (
        1,
        2,
    )
    for i, factory in enumerate(fixture.factories):
        counts = [len(rows) for rows, _ in factory.fits]
        assert counts.count(5) == ((1 if joint else 2) if i in (1, 3) else 0)
        assert counts.count(3) == 1
        assert counts.count(2) == (1 if joint else 2)
        for rows, labels in factory.fits:
            assert 1.0 not in rows
            assert labels == tuple(0.0 if row in (2.0, 3.0) else 11.0 for row in rows)
    if joint:
        assert len(result.outer_predictions.joint_fits) == 2
    else:
        fit = result.outer_predictions.receptor_fit
        assert fit is not None
        assert len(fit.fits) == 4


@pytest.mark.parametrize("joint", [False, True])
def test_keyed_order_invariance(joint: bool) -> None:
    first = _fixture(joint=joint)
    a = _run(first)
    second = _fixture(joint=joint)
    b = _run(
        replace(
            second,
            candidates=second.candidates[::-1],
            contexts=tuple(
                replace(c, views=c.views[::-1]) for c in second.contexts[::-1]
            ),
            target=replace(
                second.target,
                compounds=second.target.compounds[::-1],
                values=second.target.values[::-1],
            ),
        )
    )
    assert a.scores == b.scores
    assert a.selected == b.selected
    assert a.predictions == b.predictions
    for left, right in zip(first.factories, second.factories, strict=True):
        assert sorted(left.seeds) == sorted(right.seeds)


def test_outer_test_labels_are_not_accepted() -> None:
    fixture = _fixture()
    for label in (-999.0, 999.0):
        target = replace(
            fixture.target, compounds=PARENTS, values=(label, *fixture.target.values)
        )
        with pytest.raises(ValueError, match="exactly the outer training labels"):
            _run(replace(fixture, target=target))
    assert all(not f.created for f in fixture.factories)


def test_inner_eligibility_must_inherit_outer_exclusions() -> None:
    fixture = _fixture()
    context = fixture.contexts[1]
    decision = replace(context.plan.granted_decision, held_out_components=("group_b",))
    plan = replace(
        context.plan,
        granted_decision=decision,
        requests=tuple(
            replace(r, clearance=replace(r.clearance, decision=decision))
            for r in context.plan.requests
        ),
    )
    with pytest.raises(ValueError, match="complete held-out scope"):
        _run(
            replace(
                fixture,
                contexts=(
                    fixture.contexts[0],
                    replace(context, plan=plan),
                    fixture.contexts[2],
                ),
            )
        )
    assert all(not f.created for f in fixture.factories)


def test_joint_feature_drift_rejected_before_fitting() -> None:
    fixture = _fixture(joint=True)
    context = fixture.contexts[-1]
    assert isinstance(context, JointSelectionContext)
    matrix = replace(context.held_out, values=context.held_out.values + 1.0)
    with pytest.raises(ValueError, match="Joint features differ"):
        _run(
            replace(
                fixture,
                contexts=(*fixture.contexts[:-1], replace(context, held_out=matrix)),
            )
        )
    assert all(not f.created for f in fixture.factories)


@pytest.mark.parametrize("joint", [False, True])
def test_reused_estimators_fail_across_contexts(joint: bool) -> None:
    fixture = _fixture(joint=joint, reuse=True)
    if joint:
        with pytest.raises(ValueError, match="reused an estimator"):
            _run(fixture)
    else:
        with pytest.raises(ReceptorMemberError) as error:
            _run(fixture)
        assert error.value.phase == "create"
        assert "reused an estimator" in str(error.value.__cause__)


def test_missing_or_duplicate_context_rejected() -> None:
    fixture = _fixture()
    for contexts in (fixture.contexts[:-1], (*fixture.contexts, fixture.contexts[0])):
        with pytest.raises(ValueError, match="cover the outer and inner folds exactly"):
            _run(replace(fixture, contexts=contexts))
    assert all(not f.created for f in fixture.factories)


def test_invalid_reducer_output_fails_closed() -> None:
    fixture = _fixture()
    from collections.abc import Mapping
    from pyedel.modeling import FittedLearnerIdentity

    def invalid_reducer(
        groups: Mapping[
            tuple[CompoundIdentity, FittedLearnerIdentity],
            Mapping[ReceptorStateIdentity, float],
        ],
    ) -> Mapping[tuple[CompoundIdentity, FittedLearnerIdentity], float]:
        return {key: float("nan") for key in groups}

    with pytest.raises(ValueError, match="finite scalar"):
        select_nested_outer_fold(
            outer_plan=fixture.outer,
            nested_plan=fixture.nested,
            assignment=fixture.assignment,
            groups=GROUPS,
            outer_fold_id="outer_0",
            contexts=fixture.contexts,
            candidates=fixture.candidates,
            training_target=fixture.target,
            master_seed=19,
            receptor_reducer=invalid_reducer,
            member_reducer=uniform_mean,
        )
    assert all(not any(len(rows) == 5 for rows, _ in f.fits) for f in fixture.factories)


def test_frozen_group_assignment_is_checked_before_fit() -> None:
    fixture = _fixture()
    first = fixture.assignment.assignments[0]
    corrupted = replace(
        fixture.assignment,
        assignments=(
            replace(first, component_id="other"),
            *fixture.assignment.assignments[1:],
        ),
    )
    with pytest.raises(ValueError, match="does not match the grouping component"):
        _run(replace(fixture, assignment=corrupted))
    assert all(not f.created for f in fixture.factories)
