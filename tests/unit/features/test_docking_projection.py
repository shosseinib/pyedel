"""Unit tests for structural feature projection from docking executions."""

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
    PoseMetric,
    PoseMetricTerm,
    ScoreDirection,
)
from pyedel.features.docking_projection import (
    VINA_AFFINITY_V1,
    project_autodock4_foundation4,
    project_vina_affinity,
)
from pyedel.features.foundation_projection import (
    AUTODOCK4_FOUNDATION4_V1,
    FeatureProjectionError,
)
from pyedel.features.representations import FeatureSourceKind
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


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


def _pose(serial: int) -> PoseIdentity:
    return PoseIdentity(
        pose_id=f"POSE_{serial:06d}",
        compound=_compound(),
        receptor_state=_receptor_state(),
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(
                frame_id="CFRAME_000001",
                description="fixture frame",
            ),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=float(serial),
                    y=0.0,
                    z=0.0,
                ),
            ),
        ),
    )


def _score(
    name: str,
    value: float,
    *,
    lower_is_better: bool = False,
) -> DockingScore:
    return DockingScore(
        term=DockingScoreTerm(
            name=name,
            unit="kcal/mol",
            direction=(
                ScoreDirection.LOWER_IS_BETTER
                if lower_is_better
                else ScoreDirection.UNKNOWN
            ),
        ),
        value=value,
    )


def _autodock4_scores() -> tuple[DockingScore, ...]:
    return (
        _score("autodock4_estimated_free_energy_of_binding", -9.3),
        _score("autodock4_vdw_hbond_desolv_energy", -7.0),
        _score("autodock4_electrostatic_energy", -1.2),
        _score("autodock4_final_total_internal_energy", -0.4),
        _score("autodock4_torsional_free_energy", 0.6),
    )


def _vina_scores(*, include_affinity: bool = True) -> tuple[DockingScore, ...]:
    scores = (
        _score("vina_inter_plus_intra", -8.7),
        _score("vina_inter", -8.6),
        _score("vina_intra", -0.1),
        _score("vina_conf_independent", 0.2),
        _score("vina_unbound", -0.05),
    )
    if not include_affinity:
        return scores
    return (
        _score("vina_affinity", -8.2, lower_is_better=True),
        *scores,
    )


def _pose_result(
    serial: int,
    *,
    rank: int,
    scores: tuple[DockingScore, ...],
    include_vina_metrics: bool = False,
) -> DockingPoseResult:
    metrics = ()
    if include_vina_metrics:
        metrics = (
            PoseMetric(
                term=PoseMetricTerm(
                    name="vina_rmsd_lower_bound_from_best_mode",
                    unit="angstrom",
                ),
                value=0.0,
            ),
            PoseMetric(
                term=PoseMetricTerm(
                    name="vina_rmsd_upper_bound_from_best_mode",
                    unit="angstrom",
                ),
                value=0.0,
            ),
        )
    return DockingPoseResult(
        pose=_pose(serial),
        scores=scores,
        metrics=metrics,
        rank=rank,
    )


def _execution(
    *,
    engine_name: str,
    pose_results: tuple[DockingPoseResult, ...],
    scoring: str | None = None,
) -> DockingExecutionSuccess:
    compound = _compound()
    receptor = _receptor_state()
    result = DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=compound,
        receptor_state=receptor,
        pose_results=pose_results,
    )
    return DockingExecutionSuccess(
        execution_id="DEXEC_000001",
        compound=compound,
        receptor_state=receptor,
        provenance=DockingExecutionProvenance(
            engine=DockingEngineIdentity(
                name=engine_name,
                version="fixture",
            ),
            parameters=(
                (
                    ExecutionParameter(
                        name="scoring",
                        value="vina" if scoring is None else scoring,
                    ),
                )
                if engine_name.casefold() == "autodock vina"
                else ()
            ),
        ),
        result=result,
    )


def test_autodock4_projection_uses_paper_order_and_excludes_binding_energy() -> None:
    execution = _execution(
        engine_name="AutoDock4",
        pose_results=(
            _pose_result(2, rank=2, scores=_autodock4_scores()),
            _pose_result(1, rank=1, scores=_autodock4_scores()),
        ),
    )

    vector = project_autodock4_foundation4(execution)

    assert vector.schema is AUTODOCK4_FOUNDATION4_V1
    assert vector.values == (-7.0, -1.2, 0.6, -0.4)
    assert len(vector.values) == 4
    assert vector.provenance.source_kind is FeatureSourceKind.DOCKING_RESULT
    assert vector.provenance.pose_selection_policy == "best_ranked_pose"


def test_autodock4_projection_requires_every_foundation_score() -> None:
    execution = _execution(
        engine_name="AutoDock4",
        pose_results=(
            _pose_result(
                1,
                rank=1,
                scores=tuple(
                    score
                    for score in _autodock4_scores()
                    if score.term.name != "autodock4_torsional_free_energy"
                ),
            ),
        ),
    )

    with pytest.raises(FeatureProjectionError, match="torsional"):
        project_autodock4_foundation4(execution)


def test_autodock4_projection_rejects_wrong_engine() -> None:
    execution = _execution(
        engine_name="AutoDock Vina",
        pose_results=(_pose_result(1, rank=1, scores=_autodock4_scores()),),
    )

    with pytest.raises(FeatureProjectionError, match="Expected engine"):
        project_autodock4_foundation4(execution)


def test_projection_requires_exactly_one_rank_one_pose() -> None:
    no_best = _execution(
        engine_name="AutoDock4",
        pose_results=(_pose_result(1, rank=2, scores=_autodock4_scores()),),
    )
    two_best = _execution(
        engine_name="AutoDock4",
        pose_results=(
            _pose_result(1, rank=1, scores=_autodock4_scores()),
            _pose_result(2, rank=1, scores=_autodock4_scores()),
        ),
    )

    with pytest.raises(FeatureProjectionError, match="exactly one"):
        project_autodock4_foundation4(no_best)
    with pytest.raises(FeatureProjectionError, match="exactly one"):
        project_autodock4_foundation4(two_best)


def test_vina_projection_uses_only_required_affinity() -> None:
    execution = _execution(
        engine_name="AutoDock Vina",
        pose_results=(
            _pose_result(
                1,
                rank=1,
                scores=_vina_scores(),
                include_vina_metrics=True,
            ),
        ),
    )

    vector = project_vina_affinity(execution)

    assert vector.schema is VINA_AFFINITY_V1
    assert vector.values == (-8.2,)
    assert tuple(term.feature_id for term in vector.schema.terms) == ("vina_affinity",)
    assert vector.provenance.method_id == "vina_affinity_projection_v1"


def test_vina_projection_does_not_promote_rmsd_metrics_to_features() -> None:
    execution = _execution(
        engine_name="AutoDock Vina",
        pose_results=(
            _pose_result(
                1,
                rank=1,
                scores=_vina_scores(),
                include_vina_metrics=True,
            ),
        ),
    )

    vector = project_vina_affinity(execution)

    assert all("rmsd" not in term.feature_id for term in vector.schema.terms)


def test_vina_projection_requires_affinity() -> None:
    execution = _execution(
        engine_name="AutoDock Vina",
        pose_results=(
            _pose_result(
                1,
                rank=1,
                scores=_vina_scores(include_affinity=False),
            ),
        ),
    )

    with pytest.raises(FeatureProjectionError, match="vina_affinity"):
        project_vina_affinity(execution)


def test_vina_projection_rejects_vinardo_scoring() -> None:
    execution = _execution(
        engine_name="AutoDock Vina",
        scoring="vinardo",
        pose_results=(
            _pose_result(
                1,
                rank=1,
                scores=(
                    _score(
                        "vinardo_affinity",
                        -8.2,
                        lower_is_better=True,
                    ),
                ),
            ),
        ),
    )

    with pytest.raises(FeatureProjectionError, match="scoring='vina'"):
        project_vina_affinity(execution)


def test_vina_projection_requires_explicit_scoring_provenance() -> None:
    execution = _execution(
        engine_name="AutoDock4",
        pose_results=(_pose_result(1, rank=1, scores=_vina_scores()),),
    )
    execution = DockingExecutionSuccess(
        execution_id=execution.execution_id,
        compound=execution.compound,
        receptor_state=execution.receptor_state,
        provenance=DockingExecutionProvenance(
            engine=DockingEngineIdentity(
                name="AutoDock Vina",
                version="fixture",
            ),
        ),
        result=execution.result,
    )

    with pytest.raises(FeatureProjectionError, match="exactly one 'scoring'"):
        project_vina_affinity(execution)


def test_vina_projection_rejects_autodock4_execution() -> None:
    execution = _execution(
        engine_name="AutoDock4",
        pose_results=(_pose_result(1, rank=1, scores=_vina_scores()),),
    )

    with pytest.raises(FeatureProjectionError, match="Expected engine"):
        project_vina_affinity(execution)
