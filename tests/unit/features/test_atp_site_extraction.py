"""Tests for 48-value matrix assembly, coverage and missingness accounting."""

from dataclasses import replace

import numpy as np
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
from pyedel.features.atp_site_extraction import (
    AtpSiteFeatureMatrix,
    ReceptorBlockPlan,
    extract_atp_site_matrix,
    group_executions_by_receptor,
)
from pyedel.features.atp_site_geometry import ReceptorSiteGeometry
from pyedel.features.seed_aggregation import StructuralMeasurementStatus
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


SEEDS = (20261110, 20261117, 20261124)
RECEPTORS = ("1AAAA", "2BBBB")


def _compound(compound_id: str) -> CompoundIdentity:
    return CompoundIdentity(compound_id=compound_id, preferred_name=compound_id)


def _receptor_state(receptor_id: str) -> ReceptorStateIdentity:
    target = TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt", value="P24941"
        ),
    )
    return ReceptorStateIdentity(
        receptor_state_id=f"RSTATE_{200001 + (0 if receptor_id == '1AAAA' else 1):06d}",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=target,
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB", value=receptor_id[:4]
            ),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _geometry(receptor_id: str, offset: float) -> ReceptorSiteGeometry:
    return ReceptorSiteGeometry(
        receptor_id=receptor_id,
        source_sha256=f"{receptor_id}0".ljust(64, "0")[:64],
        chain_ids=("A",),
        site_atom_count=1,
        hinge_atom_count=1,
        site_coordinates=np.array([[offset, 0.0, 0.0]], dtype=np.float64),
        hinge_coordinates=np.array([[offset, 3.0, 0.0]], dtype=np.float64),
    )


def _score(value: float) -> DockingScore:
    return DockingScore(
        term=DockingScoreTerm(
            name="vina_affinity",
            unit="kcal/mol",
            direction=ScoreDirection.LOWER_IS_BETTER,
        ),
        value=value,
    )


def _execution(
    *,
    serial: int,
    compound_id: str,
    receptor_id: str,
    seed: int,
    affinity: float,
    pose_x: float,
    exhaustiveness: int = 8,
    scoring: str = "vina",
) -> DockingExecutionSuccess:
    compound = _compound(compound_id)
    receptor = _receptor_state(receptor_id)
    pose_result = DockingPoseResult(
        pose=PoseIdentity(
            pose_id=f"POSE_{900000 + serial:06d}",
            compound=compound,
            receptor_state=receptor,
            geometry=PoseGeometry(
                coordinate_frame=CoordinateFrameIdentity(
                    frame_id=f"CFRAME_{900001 + (0 if receptor_id == '1AAAA' else 1):06d}"
                ),
                atoms=(
                    PoseAtomCoordinate(
                        local_atom_index=1,
                        atomic_number=6,
                        x=pose_x,
                        y=0.0,
                        z=0.0,
                    ),
                ),
            ),
        ),
        scores=(_score(affinity),),
        metrics=(),
        rank=1,
    )
    return DockingExecutionSuccess(
        execution_id=f"DEXEC_{serial:06d}",
        compound=compound,
        receptor_state=receptor,
        provenance=DockingExecutionProvenance(
            engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.7"),
            parameters=(
                ExecutionParameter(name="scoring", value=scoring),
                ExecutionParameter(name="exhaustiveness", value=exhaustiveness),
                ExecutionParameter(name="seed", value=seed),
            ),
        ),
        result=DockingResultIdentity(
            result_id=f"DRESULT_{serial:06d}",
            compound=compound,
            receptor_state=receptor,
            pose_results=(pose_result,),
        ),
    )


def _population(
    *,
    compounds: tuple[str, ...] = ("CMPD_000001", "CMPD_000002"),
    receptors: tuple[str, ...] = RECEPTORS,
) -> tuple[ReceptorBlockPlan, ...]:
    blocks: list[ReceptorBlockPlan] = []
    for offset, receptor_id in enumerate(receptors):
        executions: list[DockingExecutionSuccess] = []
        for compound_index, compound_id in enumerate(compounds):
            for seed_index, seed in enumerate(SEEDS):
                executions.append(
                    _execution(
                        serial=1 + compound_index * 100 + offset * 10 + seed_index,
                        compound_id=compound_id,
                        receptor_id=receptor_id,
                        seed=seed,
                        affinity=-6.0 - seed_index,
                        pose_x=float(offset) + 1.0,
                    )
                )
        blocks.append(
            ReceptorBlockPlan(
                receptor_id=receptor_id,
                geometry=_geometry(receptor_id, offset=float(offset)),
                executions=tuple(executions),
            )
        )
    return tuple(blocks)


def test_matrix_has_six_values_per_receptor_in_two_receptor_fixture() -> None:
    matrix = extract_atp_site_matrix(
        blocks=_population(),
        expected_seeds=SEEDS,
    )
    assert matrix.feature_count == 2 * 6
    assert matrix.receptor_ids == RECEPTORS
    assert len(matrix.compounds) == 2
    assert len(matrix.records) == 4
    rows = matrix.rows()
    assert len(rows) == 2
    assert all(len(row) == 12 for row in rows)
    assert all(value is not None for row in rows for value in row)
    labels = matrix.column_labels()
    assert labels[0] == "1AAAA::vina_affinity_seed_median"
    assert labels[-1] == "2BBBB::hinge_contact_pairs_seed_median"


def test_matrix_orders_compounds_and_receptors_deterministically() -> None:
    matrix = extract_atp_site_matrix(blocks=_population(), expected_seeds=SEEDS)
    assert tuple(item.compound_id for item in matrix.compounds) == (
        "CMPD_000001",
        "CMPD_000002",
    )
    reversed_blocks = tuple(reversed(_population()))
    other = extract_atp_site_matrix(blocks=reversed_blocks, expected_seeds=SEEDS)
    assert other.rows() == matrix.rows()
    assert other.column_labels() == matrix.column_labels()


def test_coverage_ledger_reports_available_blocks() -> None:
    matrix = extract_atp_site_matrix(blocks=_population(), expected_seeds=SEEDS)
    coverage = matrix.coverage()
    assert coverage["blocks_total"] == 4
    assert coverage["blocks_available"] == 4
    assert coverage["values_expected"] == 24
    assert coverage["values_available"] == 24
    assert coverage["compounds_complete"] == 2
    assert coverage["status_counts"] == {"available": 4}


def test_failed_execution_keeps_an_explicit_missing_block() -> None:
    blocks = list(_population())
    receptor_id = RECEPTORS[0]
    geometry = blocks[0].geometry
    executions = list(blocks[0].executions)
    blocks[0] = ReceptorBlockPlan(
        receptor_id=receptor_id,
        geometry=geometry,
        executions=tuple(executions[1:]),
    )
    matrix = extract_atp_site_matrix(blocks=tuple(blocks), expected_seeds=SEEDS)
    coverage = matrix.coverage()
    assert coverage["blocks_available"] == 3
    assert coverage["status_counts"] == {"available": 3, "not_executed": 1}
    record = matrix.record("CMPD_000001", receptor_id)
    assert record.status is StructuralMeasurementStatus.NOT_EXECUTED
    row = matrix.rows()[0]
    assert all(value is None for value in row[:6])


def test_duplicate_execution_is_rejected() -> None:
    blocks = list(_population())
    duplicated = blocks[0].executions + (blocks[0].executions[0],)
    blocks[0] = ReceptorBlockPlan(
        receptor_id=blocks[0].receptor_id,
        geometry=blocks[0].geometry,
        executions=duplicated,
    )
    with pytest.raises(ValueError, match="duplicate execution"):
        extract_atp_site_matrix(blocks=tuple(blocks), expected_seeds=SEEDS)


def test_non_reference_conditions_are_rejected() -> None:
    blocks = list(_population())
    executions = list(blocks[0].executions)
    executions[0] = _execution(
        serial=1,
        compound_id="CMPD_000001",
        receptor_id=blocks[0].receptor_id,
        seed=SEEDS[0],
        affinity=-6.0,
        pose_x=1.0,
        exhaustiveness=1,
    )
    blocks[0] = ReceptorBlockPlan(
        receptor_id=blocks[0].receptor_id,
        geometry=blocks[0].geometry,
        executions=tuple(executions),
    )
    with pytest.raises(ValueError, match="exhaustiveness=8"):
        extract_atp_site_matrix(
            blocks=tuple(blocks),
            expected_seeds=SEEDS,
            required_parameters=(
                ExecutionParameter(name="scoring", value="vina"),
                ExecutionParameter(name="exhaustiveness", value=8),
            ),
        )


def test_nondefault_exhaustiveness_is_valid_when_study_declares_it() -> None:
    blocks = _population()
    changed = tuple(
        ReceptorBlockPlan(
            receptor_id=block.receptor_id,
            geometry=block.geometry,
            executions=tuple(
                replace(
                    execution,
                    provenance=replace(
                        execution.provenance,
                        parameters=tuple(
                            ExecutionParameter(name="exhaustiveness", value=16)
                            if item.name == "exhaustiveness"
                            else item
                            for item in execution.provenance.parameters
                        ),
                    ),
                )
                for execution in block.executions
            ),
        )
        for block in blocks
    )
    matrix = extract_atp_site_matrix(
        blocks=changed,
        expected_seeds=SEEDS,
        required_parameters=(
            ExecutionParameter(name="scoring", value="vina"),
            ExecutionParameter(name="exhaustiveness", value=16),
        ),
    )
    assert matrix.coverage()["blocks_available"] == 4


def test_missing_entire_compound_fails_declared_universe() -> None:
    blocks = _population(compounds=("CMPD_000001",))
    with pytest.raises(ValueError, match="declared compound universe"):
        extract_atp_site_matrix(
            blocks=blocks,
            expected_seeds=SEEDS,
            expected_compound_ids=("CMPD_000001", "CMPD_000002"),
        )


def test_unknown_seed_fails_instead_of_disappearing() -> None:
    blocks = list(_population())
    first = blocks[0]
    new_execution = _execution(
        serial=900,
        compound_id="CMPD_000001",
        receptor_id=first.receptor_id,
        seed=123,
        affinity=-7.0,
        pose_x=1.0,
    )
    blocks[0] = replace(first, executions=first.executions + (new_execution,))
    with pytest.raises(ValueError, match="not in expected_seeds"):
        extract_atp_site_matrix(blocks=tuple(blocks), expected_seeds=SEEDS)


def test_conflicting_compound_identity_is_not_silently_reused() -> None:
    blocks = list(_population())
    first = blocks[0]
    execution = first.executions[0]
    assert isinstance(execution, DockingExecutionSuccess)
    changed_compound = CompoundIdentity(
        compound_id=execution.compound.compound_id,
        preferred_name="different identity with same id",
    )
    original_pose_result = execution.result.pose_results[0]
    changed_pose_result = replace(
        original_pose_result,
        pose=replace(original_pose_result.pose, compound=changed_compound),
    )
    changed_result = replace(
        execution.result,
        compound=changed_compound,
        pose_results=(changed_pose_result,),
    )
    changed_execution = replace(
        execution,
        compound=changed_compound,
        result=changed_result,
    )
    blocks[0] = replace(
        first,
        executions=(changed_execution, *first.executions[1:]),
    )
    with pytest.raises(ValueError, match="conflicting CompoundIdentity"):
        extract_atp_site_matrix(blocks=tuple(blocks), expected_seeds=SEEDS)


def test_receptor_blocks_must_not_repeat() -> None:
    with pytest.raises(ValueError, match="repeat a receptor_id"):
        extract_atp_site_matrix(
            blocks=(_population()[0], _population()[0]),
            expected_seeds=SEEDS,
        )


def test_grouping_requires_declared_receptors() -> None:
    executions = _population()[0].executions
    mapping = {execution.execution_id: RECEPTORS[0] for execution in executions}
    geometries = {RECEPTORS[0]: _geometry(RECEPTORS[0], offset=0.0)}
    grouped = group_executions_by_receptor(
        executions=executions,
        receptor_by_execution_id=mapping,
        geometries=geometries,
    )
    assert len(grouped) == 1
    assert grouped[0].receptor_id == RECEPTORS[0]
    with pytest.raises(ValueError, match="no declared receptor"):
        group_executions_by_receptor(
            executions=executions,
            receptor_by_execution_id={},
            geometries=geometries,
        )


def test_matrix_rejects_an_incomplete_record_population() -> None:
    matrix = extract_atp_site_matrix(blocks=_population(), expected_seeds=SEEDS)
    with pytest.raises(ValueError, match="cover every compound-receptor block"):
        AtpSiteFeatureMatrix(
            schema=matrix.schema,
            receptor_ids=matrix.receptor_ids,
            compounds=matrix.compounds,
            records=matrix.records[:-1],
        )


def test_matrix_rejects_duplicate_grid_record_even_if_count_is_right() -> None:
    matrix = extract_atp_site_matrix(blocks=_population(), expected_seeds=SEEDS)
    with pytest.raises(ValueError, match="exact compound-major grid coverage"):
        replace(matrix, records=(*matrix.records[:-1], matrix.records[0]))
