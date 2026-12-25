"""Tests for the frozen three-seed structural-feature aggregation contract."""

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    ExecutionParameter,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.results import (
    DockingPoseResult,
    DockingResultIdentity,
    DockingScore,
    DockingScoreTerm,
    ScoreDirection,
)
from pyedel.features.foundation_projection import FeatureProjectionError
from pyedel.features.representations import FeatureSourceKind
from pyedel.features.seed_aggregation import (
    VINA_AFFINITY_SEED_MEDIAN_V1,
    SeedObservation,
    StructuralMeasurementStatus,
    aggregate_seed_scores,
)
from pyedel.receptors.execution import ReceptorClearance
from pyedel.receptors.leakage import (
    EvaluationContext,
    ReceptorEligibilityDecision,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from tools.testing import approx


SEEDS = (20261110, 20261117, 20261124)


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="fixture ligand",
    )


def _target() -> TargetIdentity:
    return TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(
            taxonomy_id=9606,
            scientific_name="Homo sapiens",
        ),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt",
            value="P24941",
        ),
    )


def _receptor_state() -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=(
                StructureChainReference(
                    label_asym_id="A",
                    auth_asym_id="A",
                ),
            ),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _score(name: str, value: float) -> DockingScore:
    return DockingScore(
        term=DockingScoreTerm(
            name=name,
            unit="kcal/mol",
            direction=ScoreDirection.LOWER_IS_BETTER,
        ),
        value=value,
    )


def _execution(
    *,
    execution_id: str,
    score: float,
    compound: CompoundIdentity | None = None,
) -> DockingExecutionSuccess:
    compound = compound or _compound()
    receptor = _receptor_state()
    pose_result = DockingPoseResult(
        pose=PoseIdentity(
            pose_id="POSE_000001",
            compound=compound,
            receptor_state=receptor,
            geometry=PoseGeometry(
                coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000001"),
                atoms=(
                    PoseAtomCoordinate(
                        local_atom_index=1,
                        atomic_number=6,
                        x=0.0,
                        y=0.0,
                        z=0.0,
                    ),
                ),
            ),
        ),
        scores=(
            _score("vina_affinity", score),
            _score("vina_inter_plus_intra", score - 0.1),
        ),
        metrics=(),
        rank=1,
    )
    result = DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=compound,
        receptor_state=receptor,
        pose_results=(pose_result,),
    )
    return DockingExecutionSuccess(
        execution_id=execution_id,
        compound=compound,
        receptor_state=receptor,
        provenance=DockingExecutionProvenance(
            engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.7"),
            parameters=(ExecutionParameter(name="scoring", value="vina"),),
        ),
        result=result,
    )


def _observation(seed: int, execution_id: str, score: float) -> SeedObservation:
    return SeedObservation.from_execution(
        seed=seed,
        execution=_execution(execution_id=execution_id, score=score),
    )


def _clearance(
    *,
    receptor_value: str = "1HCK",
    outer_fold_id: str = "fold_01",
) -> tuple[ReceptorClearance, EvaluationContext]:
    context = EvaluationContext(outer_fold_id=outer_fold_id)
    decision = ReceptorEligibilityDecision(
        policy_id="fixture_policy",
        context=context,
        held_out_components=("group_a",),
        excluded_origin_keys=(),
        excluded_derivative_keys=(),
        eligible_origin_keys=(f"PDB:{receptor_value}",),
    )
    return (
        ReceptorClearance(
            decision=decision,
            receptor=ExternalIdentifier(namespace="PDB", value=receptor_value),
        ),
        context,
    )


def test_three_seed_median_range_and_stability() -> None:
    observations = (
        _observation(20261110, "DEXEC_000001", -8.0),
        _observation(20261117, "DEXEC_000002", -8.4),
        _observation(20261124, "DEXEC_000003", -8.2),
    )
    aggregate = aggregate_seed_scores(
        compound=_compound(),
        receptor_state=_receptor_state(),
        observations=observations,
        expected_seeds=SEEDS,
    )

    assert aggregate.status is StructuralMeasurementStatus.AVAILABLE
    assert aggregate.schema is VINA_AFFINITY_SEED_MEDIAN_V1
    assert aggregate.feature is not None
    assert aggregate.feature.values == approx((-8.2,))
    assert aggregate.stability is not None
    assert aggregate.stability.score_range == approx(0.4)
    assert aggregate.stability.sample_stdev == approx(0.2)
    assert aggregate.stability.stability_class == "STABLE"
    assert aggregate.admissible_for_evaluation is False
    assert aggregate.t8_status == "UNSCOPED_CALIBRATION"
    assert aggregate.feature.provenance.source_kind is FeatureSourceKind.COMPUTED
    assert len(aggregate.observations) == 3


def test_variable_l16_scores_stay_visible_and_variable() -> None:
    observations = (
        _observation(20261110, "DEXEC_000001", -5.923),
        _observation(20261117, "DEXEC_000002", -7.901),
        _observation(20261124, "DEXEC_000003", -5.526),
    )
    aggregate = aggregate_seed_scores(
        compound=_compound(),
        receptor_state=_receptor_state(),
        observations=observations,
        expected_seeds=SEEDS,
    )
    assert aggregate.stability is not None
    assert aggregate.stability.score_range == approx(2.375)
    assert aggregate.stability.stability_class == "VARIABLE"
    assert aggregate.status is StructuralMeasurementStatus.AVAILABLE


def test_missingness_priority_and_no_imputation() -> None:
    observations = (
        _observation(20261110, "DEXEC_000001", -8.0),
        SeedObservation.receptor_excluded(seed=20261117),
        SeedObservation.not_executed(seed=20261124),
    )
    aggregate = aggregate_seed_scores(
        compound=_compound(),
        receptor_state=_receptor_state(),
        observations=observations,
        expected_seeds=SEEDS,
    )
    assert aggregate.status is StructuralMeasurementStatus.RECEPTOR_EXCLUDED
    assert aggregate.feature is None
    assert aggregate.stability is None
    assert len(aggregate.reasons) == 2


def test_feature_invalid_priority() -> None:
    observations = (
        SeedObservation.invalid(seed=20261110, detail="projection failed"),
        SeedObservation.not_executed(seed=20261117),
        SeedObservation.receptor_excluded(seed=20261124),
    )
    aggregate = aggregate_seed_scores(
        compound=_compound(),
        receptor_state=_receptor_state(),
        observations=observations,
        expected_seeds=SEEDS,
    )
    assert aggregate.status is StructuralMeasurementStatus.RECEPTOR_EXCLUDED


def test_duplicate_or_missing_seed_sets_rejected() -> None:
    observations = (
        _observation(20261110, "DEXEC_000001", -8.0),
        _observation(20261110, "DEXEC_000002", -8.1),
        _observation(20261124, "DEXEC_000003", -8.2),
    )
    with pytest.raises(FeatureProjectionError, match="expected seeds"):
        aggregate_seed_scores(
            compound=_compound(),
            receptor_state=_receptor_state(),
            observations=observations,
            expected_seeds=SEEDS,
        )

    with pytest.raises(ValueError, match="distinct"):
        aggregate_seed_scores(
            compound=_compound(),
            receptor_state=_receptor_state(),
            observations=(
                _observation(20261110, "DEXEC_000001", -8.0),
                _observation(20261117, "DEXEC_000002", -8.1),
                _observation(20261124, "DEXEC_000003", -8.2),
            ),
            expected_seeds=(20261110, 20261117, 20261117),
        )


def test_cross_compound_observations_rejected() -> None:
    other = CompoundIdentity(compound_id="CMPD_000002", preferred_name="other")
    observations = (
        SeedObservation.from_execution(
            seed=20261110,
            execution=_execution(
                execution_id="DEXEC_000001",
                score=-8.0,
                compound=other,
            ),
        ),
        _observation(20261117, "DEXEC_000002", -8.1),
        _observation(20261124, "DEXEC_000003", -8.2),
    )
    with pytest.raises(FeatureProjectionError, match="share the aggregate"):
        aggregate_seed_scores(
            compound=_compound(),
            receptor_state=_receptor_state(),
            observations=observations,
            expected_seeds=SEEDS,
        )


def test_clearance_match_makes_feature_evaluable() -> None:
    clearance, context = _clearance()
    aggregate = aggregate_seed_scores(
        compound=_compound(),
        receptor_state=_receptor_state(),
        observations=(
            _observation(20261110, "DEXEC_000001", -8.0),
            _observation(20261117, "DEXEC_000002", -8.1),
            _observation(20261124, "DEXEC_000003", -8.2),
        ),
        expected_seeds=SEEDS,
        clearance=clearance,
        context=context,
    )
    assert aggregate.t8_status == "CLEARED"
    assert aggregate.admissible_for_evaluation is True
    assert aggregate.context_id == "fold_01"


def test_clearance_context_and_receptor_mismatch_fail_closed() -> None:
    clearance, _context = _clearance()
    observations = (
        _observation(20261110, "DEXEC_000001", -8.0),
        _observation(20261117, "DEXEC_000002", -8.1),
        _observation(20261124, "DEXEC_000003", -8.2),
    )
    with pytest.raises(FeatureProjectionError, match="different evaluation context"):
        aggregate_seed_scores(
            compound=_compound(),
            receptor_state=_receptor_state(),
            observations=observations,
            expected_seeds=SEEDS,
            clearance=clearance,
            context=EvaluationContext(outer_fold_id="fold_02"),
        )

    wrong, wrong_context = _clearance(receptor_value="2XYZ")
    with pytest.raises(FeatureProjectionError, match="does not match"):
        aggregate_seed_scores(
            compound=_compound(),
            receptor_state=_receptor_state(),
            observations=observations,
            expected_seeds=SEEDS,
            clearance=wrong,
            context=wrong_context,
        )


def test_aggregate_digest_is_deterministic_and_order_independent() -> None:
    observations = (
        _observation(20261110, "DEXEC_000001", -8.0),
        _observation(20261117, "DEXEC_000002", -8.1),
        _observation(20261124, "DEXEC_000003", -8.2),
    )
    first = aggregate_seed_scores(
        compound=_compound(),
        receptor_state=_receptor_state(),
        observations=observations,
        expected_seeds=SEEDS,
    )
    second = aggregate_seed_scores(
        compound=_compound(),
        receptor_state=_receptor_state(),
        observations=tuple(reversed(observations)),
        expected_seeds=SEEDS,
    )
    assert first.feature is not None and second.feature is not None
    assert (
        first.feature.provenance.source_reference
        == second.feature.provenance.source_reference
    )
    assert first.feature.values == second.feature.values
