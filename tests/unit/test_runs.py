"""Unit tests for run identity, execution context, and manifest contracts."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import cast

import pytest

from pyedel.config import RuntimeConfig, RuntimePaths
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
    DockingExecutionFailure,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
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
from pyedel.runs import ExecutionContext, RunIdentity, RunManifest


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="example ligand",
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
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=construct,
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


def _provenance(
    *,
    retry_of_execution_id: str | None = None,
) -> DockingExecutionProvenance:
    return DockingExecutionProvenance(
        engine=DockingEngineIdentity(
            name="AutoDock Vina",
            version="1.2.7",
        ),
        retry_of_execution_id=retry_of_execution_id,
    )


def _failure(
    *,
    execution_id: str = "DEXEC_000001",
    retry_of_execution_id: str | None = None,
) -> DockingExecutionFailure:
    return DockingExecutionFailure(
        execution_id=execution_id,
        compound=_compound(),
        receptor_state=_receptor_state(),
        provenance=_provenance(
            retry_of_execution_id=retry_of_execution_id,
        ),
        failure=DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=DockingFailureCategory.ENGINE_ERROR,
            message="Engine execution failed.",
        ),
    )


def _success(
    *,
    execution_id: str = "DEXEC_000002",
    retry_of_execution_id: str | None = None,
) -> DockingExecutionSuccess:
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
                    x=0.0,
                    y=0.0,
                    z=0.0,
                ),
            ),
        ),
    )
    result = DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=compound,
        receptor_state=receptor_state,
        pose_results=(DockingPoseResult(pose=pose),),
    )
    return DockingExecutionSuccess(
        execution_id=execution_id,
        compound=compound,
        receptor_state=receptor_state,
        provenance=_provenance(
            retry_of_execution_id=retry_of_execution_id,
        ),
        result=result,
    )


def _runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
            cache_root=tmp_path / "cache",
        )
    )


def test_run_identity_preserves_stable_identifier() -> None:
    run = RunIdentity(run_id="RUN_000001")

    assert run.run_id == "RUN_000001"


@pytest.mark.parametrize(
    "run_id",
    [
        "",
        "RUN_000000",
        "RUN_1",
        "RUN_000001 ",
        " RUN_000001",
        "run_000001",
        "DEXEC_000001",
    ],
)
def test_run_identity_rejects_invalid_identifiers(run_id: str) -> None:
    with pytest.raises(ValueError):
        RunIdentity(run_id=run_id)


def test_run_identity_rejects_non_string_identifier() -> None:
    with pytest.raises(ValueError):
        RunIdentity(run_id=cast(str, 1))


def test_run_identity_is_immutable() -> None:
    run = RunIdentity(run_id="RUN_000001")

    with pytest.raises(FrozenInstanceError):
        run.run_id = "RUN_000002"  # type: ignore[misc]


def test_execution_context_preserves_run_and_runtime(tmp_path: Path) -> None:
    run = RunIdentity(run_id="RUN_000001")
    runtime = _runtime(tmp_path)

    context = ExecutionContext(run=run, runtime=runtime)

    assert context.run is run
    assert context.runtime is runtime


def test_execution_context_does_not_probe_or_create_paths(
    tmp_path: Path,
) -> None:
    runtime = _runtime(tmp_path)

    ExecutionContext(
        run=RunIdentity(run_id="RUN_000001"),
        runtime=runtime,
    )

    assert not runtime.paths.work_root.exists()
    assert not runtime.paths.output_root.exists()
    assert runtime.paths.cache_root is not None
    assert not runtime.paths.cache_root.exists()


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("run", object()),
        ("runtime", object()),
    ],
)
def test_execution_context_rejects_wrong_contract_types(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    values: dict[str, object] = {
        "run": RunIdentity(run_id="RUN_000001"),
        "runtime": _runtime(tmp_path),
    }
    values[field_name] = value

    with pytest.raises(ValueError):
        ExecutionContext(
            run=cast(RunIdentity, values["run"]),
            runtime=cast(RuntimeConfig, values["runtime"]),
        )


def test_execution_context_is_immutable(tmp_path: Path) -> None:
    context = ExecutionContext(
        run=RunIdentity(run_id="RUN_000001"),
        runtime=_runtime(tmp_path),
    )

    with pytest.raises(FrozenInstanceError):
        context.run = RunIdentity(run_id="RUN_000002")  # type: ignore[misc]


def test_run_manifest_allows_initialized_run_without_executions() -> None:
    run = RunIdentity(run_id="RUN_000001")

    manifest = RunManifest(run=run)

    assert manifest.run is run
    assert manifest.parent_run is None
    assert manifest.executions == ()


def test_run_manifest_preserves_parent_lineage() -> None:
    run = RunIdentity(run_id="RUN_000002")
    parent = RunIdentity(run_id="RUN_000001")

    manifest = RunManifest(run=run, parent_run=parent)

    assert manifest.parent_run is parent


def test_run_manifest_rejects_self_parent_lineage() -> None:
    run = RunIdentity(run_id="RUN_000001")

    with pytest.raises(ValueError):
        RunManifest(run=run, parent_run=run)


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("run", object()),
        ("parent_run", object()),
    ],
)
def test_run_manifest_rejects_wrong_identity_types(
    field_name: str,
    value: object,
) -> None:
    values: dict[str, object | None] = {
        "run": RunIdentity(run_id="RUN_000002"),
        "parent_run": RunIdentity(run_id="RUN_000001"),
    }
    values[field_name] = value

    with pytest.raises(ValueError):
        RunManifest(
            run=cast(RunIdentity, values["run"]),
            parent_run=cast(RunIdentity | None, values["parent_run"]),
        )


def test_run_manifest_accepts_success_and_failure_outcomes() -> None:
    success = _success()
    failure = _failure()

    manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
        executions=(success, failure),
    )

    assert manifest.executions == (success, failure)


def test_run_manifest_requires_execution_tuple() -> None:
    with pytest.raises(ValueError):
        RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=cast(
                tuple[DockingExecutionSuccess | DockingExecutionFailure, ...],
                [_failure()],
            ),
        )


def test_run_manifest_rejects_invalid_execution_member() -> None:
    with pytest.raises(ValueError):
        RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=cast(
                tuple[DockingExecutionSuccess | DockingExecutionFailure, ...],
                (object(),),
            ),
        )


def test_run_manifest_rejects_duplicate_execution_ids() -> None:
    first = _failure(execution_id="DEXEC_000001")
    second = _failure(execution_id="DEXEC_000001")

    with pytest.raises(ValueError):
        RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=(first, second),
        )


def test_run_manifest_allows_distinct_execution_ids() -> None:
    first = _failure(execution_id="DEXEC_000001")
    second = _failure(execution_id="DEXEC_000002")

    manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
        executions=(first, second),
    )

    assert tuple(map(lambda outcome: outcome.execution_id, manifest.executions)) == (
        "DEXEC_000001",
        "DEXEC_000002",
    )


def test_run_manifest_is_immutable() -> None:
    manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
    )

    with pytest.raises(FrozenInstanceError):
        manifest.executions = (_failure(),)  # type: ignore[misc]


def test_run_manifest_accepts_ordered_retry_after_failed_source() -> None:
    source = _failure(execution_id="DEXEC_000001")
    retry = _failure(
        execution_id="DEXEC_000002",
        retry_of_execution_id=source.execution_id,
    )

    manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
        executions=(source, retry),
    )

    assert manifest.executions == (source, retry)


def test_run_manifest_rejects_retry_source_that_does_not_precede() -> None:
    retry = _failure(
        execution_id="DEXEC_000002",
        retry_of_execution_id="DEXEC_000001",
    )

    with pytest.raises(ValueError, match="must precede"):
        RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=(retry,),
        )


def test_run_manifest_rejects_retry_of_success() -> None:
    source = _success(execution_id="DEXEC_000001")
    retry = _failure(
        execution_id="DEXEC_000002",
        retry_of_execution_id=source.execution_id,
    )

    with pytest.raises(ValueError, match="must be a failed execution"):
        RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=(source, retry),
        )


def test_run_manifest_rejects_retry_with_changed_compound() -> None:
    source = _failure(execution_id="DEXEC_000001")
    retry = DockingExecutionFailure(
        execution_id="DEXEC_000002",
        compound=CompoundIdentity(
            compound_id="CMPD_000002",
            preferred_name="other ligand",
        ),
        receptor_state=source.receptor_state,
        provenance=_provenance(retry_of_execution_id=source.execution_id),
        failure=source.failure,
    )

    with pytest.raises(ValueError, match="compound identity"):
        RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=(source, retry),
        )


def test_run_manifest_allows_retry_chain_in_history_order() -> None:
    first = _failure(execution_id="DEXEC_000001")
    second = _failure(
        execution_id="DEXEC_000002",
        retry_of_execution_id=first.execution_id,
    )
    third = _failure(
        execution_id="DEXEC_000003",
        retry_of_execution_id=second.execution_id,
    )

    manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
        executions=(first, second, third),
    )

    assert tuple(outcome.execution_id for outcome in manifest.executions) == (
        "DEXEC_000001",
        "DEXEC_000002",
        "DEXEC_000003",
    )
