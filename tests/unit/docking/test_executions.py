"""Unit tests for docking execution provenance contracts."""

from datetime import UTC, datetime, timedelta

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
    AssociatedArtifactDigest,
    DockingEngineIdentity,
    DockingExecutionProvenance,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
    DockingLoadedResult,
    ExecutionParameter,
    InputArtifactDigest,
    OutputArtifactDigest,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.results import DockingPoseResult, DockingResultIdentity
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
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


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="example ligand",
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


def _result() -> DockingResultIdentity:
    compound = _compound()
    receptor_state = _receptor_state()
    pose = PoseIdentity(
        pose_id="POSE_000001",
        compound=compound,
        receptor_state=receptor_state,
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(
                frame_id="CFRAME_000001",
            ),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=1.0,
                    y=2.0,
                    z=3.0,
                ),
            ),
        ),
    )
    return DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=compound,
        receptor_state=receptor_state,
        pose_results=(DockingPoseResult(pose=pose, rank=1),),
    )


def test_loaded_result_preserves_result_and_associated_artifacts() -> None:
    artifact = AssociatedArtifactDigest(
        role="vina_result_context",
        sha256="a" * 64,
    )

    loaded = DockingLoadedResult(
        result=_result(),
        associated_artifacts=(artifact,),
    )

    assert loaded.result.result_id == "DRESULT_000001"
    assert loaded.associated_artifacts == (artifact,)


def test_loaded_result_rejects_non_tuple_associated_artifacts() -> None:
    with pytest.raises(ValueError, match="associated_artifacts must be a tuple"):
        DockingLoadedResult(
            result=_result(),
            associated_artifacts=[],  # type: ignore[arg-type]
        )


def test_loaded_result_rejects_invalid_associated_artifact_members() -> None:
    with pytest.raises(ValueError, match="AssociatedArtifactDigest"):
        DockingLoadedResult(
            result=_result(),
            associated_artifacts=(object(),),  # type: ignore[arg-type]
        )


def test_loaded_result_rejects_duplicate_associated_artifacts() -> None:
    artifact = AssociatedArtifactDigest(
        role="vina_result_context",
        sha256="a" * 64,
    )

    with pytest.raises(ValueError, match="must not contain exact duplicates"):
        DockingLoadedResult(
            result=_result(),
            associated_artifacts=(artifact, artifact),
        )


def test_output_artifact_digest_validates_role_and_sha256() -> None:
    artifact = OutputArtifactDigest(
        role="docking_log",
        sha256="b" * 64,
    )

    assert artifact.role == "docking_log"
    assert artifact.sha256 == "b" * 64

    with pytest.raises(
        ValueError, match="role must not contain surrounding whitespace"
    ):
        OutputArtifactDigest(role=" docking_log ", sha256="b" * 64)

    with pytest.raises(ValueError, match="exactly 64 hexadecimal characters"):
        OutputArtifactDigest(role="docking_log", sha256="b" * 63)

    with pytest.raises(ValueError, match="exactly 64 hexadecimal characters"):
        OutputArtifactDigest(role="docking_log", sha256="g" * 64)


def test_provenance_preserves_engine_output_artifacts() -> None:
    artifact = OutputArtifactDigest(
        role="docking_log",
        sha256="b" * 64,
    )

    provenance = DockingExecutionProvenance(
        engine=DockingEngineIdentity(name="AutoDock4", version="4.2.6"),
        output_artifacts=(artifact,),
    )

    assert provenance.output_artifacts == (artifact,)


def test_provenance_rejects_non_tuple_output_artifacts() -> None:
    with pytest.raises(ValueError, match="output_artifacts must be a tuple"):
        DockingExecutionProvenance(
            engine=DockingEngineIdentity(name="AutoDock4", version="4.2.6"),
            output_artifacts=[],  # type: ignore[arg-type]
        )


def test_provenance_rejects_duplicate_output_artifacts() -> None:
    artifact = OutputArtifactDigest(
        role="docking_log",
        sha256="b" * 64,
    )

    with pytest.raises(
        ValueError,
        match="output_artifacts must not contain exact duplicates",
    ):
        DockingExecutionProvenance(
            engine=DockingEngineIdentity(name="AutoDock4", version="4.2.6"),
            output_artifacts=(artifact, artifact),
        )


def test_provenance_rejects_cross_classification_of_same_artifact() -> None:
    with pytest.raises(ValueError, match="more than one execution-artifact category"):
        DockingExecutionProvenance(
            engine=DockingEngineIdentity(name="AutoDock4", version="4.2.6"),
            input_artifacts=(InputArtifactDigest(role="shared", sha256="c" * 64),),
            output_artifacts=(OutputArtifactDigest(role="shared", sha256="c" * 64),),
        )


def test_provenance_rejects_invalid_parameters_timestamps_exit_and_retry() -> None:
    engine = DockingEngineIdentity(name="AutoDock4", version="4.2.6")
    started_at = datetime(2026, 9, 27, 12, 0, tzinfo=UTC)

    with pytest.raises(ValueError, match="duplicate names"):
        DockingExecutionProvenance(
            engine=engine,
            parameters=(
                ExecutionParameter(name="seed", value=1),
                ExecutionParameter(name="Seed", value=2),
            ),
        )

    with pytest.raises(ValueError, match="started_at must be timezone-aware"):
        DockingExecutionProvenance(
            engine=engine,
            started_at=datetime(2026, 9, 27, 12, 0),
        )

    with pytest.raises(ValueError, match="must not precede"):
        DockingExecutionProvenance(
            engine=engine,
            started_at=started_at,
            finished_at=started_at - timedelta(seconds=1),
        )

    with pytest.raises(ValueError, match="exit_code must be an integer"):
        DockingExecutionProvenance(engine=engine, exit_code=True)

    with pytest.raises(ValueError, match="retry_of_execution_id"):
        DockingExecutionProvenance(
            engine=engine,
            retry_of_execution_id="not_an_execution_id",
        )


def test_docking_failure_rejects_invalid_typed_failure_context() -> None:
    with pytest.raises(ValueError, match="stage must be a DockingFailureStage"):
        DockingFailure(
            stage="engine_execution",  # type: ignore[arg-type]
            category=DockingFailureCategory.ENGINE_ERROR,
        )

    with pytest.raises(ValueError, match="category must be a DockingFailureCategory"):
        DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category="engine_error",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="diagnostics must be a tuple"):
        DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=DockingFailureCategory.ENGINE_ERROR,
            diagnostics=["engine failed"],  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="Every diagnostic"):
        DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=DockingFailureCategory.ENGINE_ERROR,
            diagnostics=(" engine failed ",),
        )
