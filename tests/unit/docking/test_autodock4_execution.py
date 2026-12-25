"""Unit tests for AutoDock4 effectful execution and provenance."""

import hashlib
import subprocess
from pathlib import Path

import pytest

from pyedel.config import ExecutionPolicy, ResourceBudget, RuntimeConfig, RuntimePaths
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.autodock4 import AutoDock4Parameters
from pyedel.docking.autodock4_execution import AutoDock4Adapter
from pyedel.docking.autodock4_results import AutoDock4ResultContextError
from pyedel.docking.base import (
    DockingAdapter,
    DockingExecutionRequest,
    DockingInputArtifact,
)
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingExecutionFailure,
    DockingExecutionSuccess,
    DockingFailureCategory,
    DockingFailureStage,
    DockingLoadedResult,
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
            structure_identifier=ExternalIdentifier(namespace="PDB", value="1HCK"),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(max_workers=1),
        execution=ExecutionPolicy(timeout_seconds=30.0),
    )


def _parameters(**overrides: object) -> AutoDock4Parameters:
    values: dict[str, object] = {
        "ligand_types": ("C", "OA"),
        "about": (15.19, 53.903, 16.917),
        "seeds": (12345, 67890),
    }
    values.update(overrides)
    return AutoDock4Parameters(**values)  # type: ignore[arg-type]


def _request(
    tmp_path: Path,
    *,
    reverse_maps: bool = False,
    include_receptor: bool = False,
    omit_oa_map: bool = False,
) -> DockingExecutionRequest:
    maps = [
        DockingInputArtifact(role="affinity_map:C", path=tmp_path / "receptor.C.map"),
    ]
    if not omit_oa_map:
        maps.append(
            DockingInputArtifact(
                role="affinity_map:OA",
                path=tmp_path / "receptor.OA.map",
            )
        )
    if reverse_maps:
        maps.reverse()

    inputs = [
        DockingInputArtifact(role="ligand", path=tmp_path / "ligand.pdbqt"),
        DockingInputArtifact(role="grid_field", path=tmp_path / "receptor.maps.fld"),
        *maps,
        DockingInputArtifact(
            role="electrostatic_map",
            path=tmp_path / "receptor.e.map",
        ),
        DockingInputArtifact(role="desolvation_map", path=tmp_path / "receptor.d.map"),
    ]
    if include_receptor:
        inputs.append(
            DockingInputArtifact(role="receptor", path=tmp_path / "receptor.pdbqt")
        )

    return DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=tuple(inputs),
    )


def _materialize_engine_inputs(request: DockingExecutionRequest) -> None:
    for artifact in request.inputs:
        artifact.path.write_text(f"{artifact.role}\n", encoding="utf-8")


def _materialize_executable(path: Path) -> None:
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)


def _loaded_result(
    *,
    execution_id: str,
    output_path: Path,
    request: DockingExecutionRequest,
    input_artifacts: object,
) -> DockingLoadedResult:
    del execution_id, output_path, input_artifacts
    pose = PoseIdentity(
        pose_id="POSE_000001",
        compound=request.compound,
        receptor_state=request.receptor_state,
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
    return DockingLoadedResult(
        result=DockingResultIdentity(
            result_id="DRESULT_000001",
            compound=request.compound,
            receptor_state=request.receptor_state,
            pose_results=(DockingPoseResult(pose=pose, rank=1),),
        ),
        associated_artifacts=(
            AssociatedArtifactDigest(
                role="autodock4_result_context",
                sha256="d" * 64,
            ),
        ),
    )


def _adapter(tmp_path: Path, *, version: str | None = "4.2.6") -> AutoDock4Adapter:
    return AutoDock4Adapter(
        executable=tmp_path / "autodock4",
        version=version,
        result_loader=_loaded_result,
    )


def _successful_subprocess(
    calls: list[tuple[tuple[str, ...], dict[str, object]]],
):
    def run(
        argv: tuple[str, ...],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        calls.append((argv, kwargs))
        if argv[1:] == ("-version",):
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout="AutoDock 4.2.6\ncompilation options:\n",
                stderr="",
            )

        dlg_path = Path(argv[argv.index("-l") + 1])
        dlg_path.write_text(
            " AutoDock 4.2 Release 4.2.6\n"
            " AutoDock comes with ABSOLUTELY NO WARRANTY.\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="",
            stderr="",
        )

    return run


def test_adapter_satisfies_docking_adapter_protocol(tmp_path: Path) -> None:
    assert isinstance(_adapter(tmp_path), DockingAdapter)


def test_execute_materializes_exact_dpf_and_preserves_io_provenance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path, reverse_maps=True)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []
    monkeypatch.setattr(
        "pyedel.docking.autodock4_execution.subprocess.run",
        _successful_subprocess(calls),
    )
    adapter = _adapter(tmp_path)
    runtime = _runtime(tmp_path)
    parameters = _parameters()
    expected_plan = adapter.plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=runtime,
    )

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=runtime,
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert outcome.provenance.engine.version == "4.2.6"
    assert expected_plan.dpf_path.read_text(encoding="utf-8") == expected_plan.dpf_text
    assert tuple(item.role for item in outcome.provenance.input_artifacts) == (
        "ligand",
        "grid_field",
        "affinity_map:C",
        "affinity_map:OA",
        "electrostatic_map",
        "desolvation_map",
        "docking_parameter_file",
    )
    assert outcome.provenance.output_artifacts[0].role == "docking_log"
    assert (
        outcome.provenance.output_artifacts[0].sha256
        == hashlib.sha256(expected_plan.dlg_path.read_bytes()).hexdigest()
    )
    assert outcome.provenance.associated_artifacts[0].role == (
        "autodock4_result_context"
    )
    assert calls[0][0] == (str(tmp_path / "autodock4"), "-version")
    assert calls[1][0] == expected_plan.argv
    assert calls[1][1]["shell"] is False


def test_execute_dry_run_has_no_effects(tmp_path: Path) -> None:
    runtime = RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(max_workers=1),
        execution=ExecutionPolicy(timeout_seconds=30.0, dry_run=True),
    )

    with pytest.raises(ValueError, match=r"use plan\(\)"):
        _adapter(tmp_path).execute(
            execution_id="DEXEC_000001",
            request=_request(tmp_path),
            parameters=_parameters(),
            runtime=runtime,
        )

    assert not runtime.paths.work_root.exists()
    assert not runtime.paths.output_root.exists()


def test_execute_rejects_missing_executable_before_side_effects(tmp_path: Path) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)

    outcome = _adapter(tmp_path).execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.INPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.INVALID_INPUT
    assert not (tmp_path / "work").exists()


def test_execute_rejects_version_mismatch_before_dpf_materialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")
    calls: list[tuple[str, ...]] = []

    def run(argv: tuple[str, ...], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="AutoDock 4.2.5\n",
            stderr="",
        )

    monkeypatch.setattr("pyedel.docking.autodock4_execution.subprocess.run", run)
    outcome = _adapter(tmp_path, version="4.2.6").execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.INPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.INVALID_INPUT
    assert outcome.provenance.engine.version == "4.2.5"
    assert calls == [(str(tmp_path / "autodock4"), "-version")]
    assert not (tmp_path / "work" / "DEXEC_000001_autodock4.dpf").exists()


def test_execute_rejects_unparseable_version_probe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")

    def run_unknown(
        argv: tuple[str, ...], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="unknown executable\n",
            stderr="",
        )

    monkeypatch.setattr(
        "pyedel.docking.autodock4_execution.subprocess.run",
        run_unknown,
    )
    outcome = _adapter(tmp_path).execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.INPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.INVALID_INPUT


def test_execute_rejects_existing_dpf_without_overwrite(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")
    runtime = _runtime(tmp_path)
    runtime.paths.work_root.mkdir(parents=True)
    dpf_path = runtime.paths.work_root / "DEXEC_000001_autodock4.dpf"
    dpf_path.write_text("existing\n", encoding="utf-8")

    outcome = _adapter(tmp_path).execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=runtime,
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.INPUT_VALIDATION
    assert dpf_path.read_text(encoding="utf-8") == "existing\n"


def test_execute_classifies_nonzero_docking_exit_as_engine_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")

    def run(argv: tuple[str, ...], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ("-version",):
            return subprocess.CompletedProcess(argv, 0, "AutoDock 4.2.6\n", "")
        return subprocess.CompletedProcess(argv, 2, "", "fatal docking error")

    monkeypatch.setattr("pyedel.docking.autodock4_execution.subprocess.run", run)
    outcome = _adapter(tmp_path).execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.ENGINE_EXECUTION
    assert outcome.failure.category is DockingFailureCategory.ENGINE_ERROR
    assert outcome.provenance.exit_code == 2
    assert outcome.provenance.input_artifacts[-1].role == "docking_parameter_file"


def test_execute_classifies_docking_timeout(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")

    def run(argv: tuple[str, ...], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ("-version",):
            return subprocess.CompletedProcess(argv, 0, "AutoDock 4.2.6\n", "")
        raise subprocess.TimeoutExpired(argv, 30.0, output="partial", stderr="slow")

    monkeypatch.setattr("pyedel.docking.autodock4_execution.subprocess.run", run)
    outcome = _adapter(tmp_path).execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.ENGINE_EXECUTION
    assert outcome.failure.category is DockingFailureCategory.TIMEOUT


def test_execute_requires_dlg_after_zero_exit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")

    def run(argv: tuple[str, ...], **_: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            argv,
            0,
            "AutoDock 4.2.6\n" if argv[1:] == ("-version",) else "",
            "",
        )

    monkeypatch.setattr("pyedel.docking.autodock4_execution.subprocess.run", run)
    outcome = _adapter(tmp_path).execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.MISSING_OUTPUT


def test_execute_rejects_dlg_without_matching_release_banner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")

    def run(argv: tuple[str, ...], **_: object) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ("-version",):
            return subprocess.CompletedProcess(argv, 0, "AutoDock 4.2.6\n", "")
        Path(argv[argv.index("-l") + 1]).write_text(
            "not an AutoDock DLG banner\n",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr("pyedel.docking.autodock4_execution.subprocess.run", run)
    outcome = _adapter(tmp_path).execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.INVALID_OUTPUT


def test_execute_preserves_output_digest_when_loader_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []
    monkeypatch.setattr(
        "pyedel.docking.autodock4_execution.subprocess.run",
        _successful_subprocess(calls),
    )

    def failing_loader(**_: object) -> DockingLoadedResult:
        raise ValueError("parser unavailable")

    adapter = AutoDock4Adapter(
        executable=tmp_path / "autodock4",
        version="4.2.6",
        result_loader=failing_loader,
    )
    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.OUTPUT_PARSING
    assert outcome.failure.category is DockingFailureCategory.PARSING_ERROR
    assert outcome.provenance.output_artifacts[0].role == "docking_log"


def test_execute_classifies_result_context_failure_as_invalid_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_engine_inputs(request)
    _materialize_executable(tmp_path / "autodock4")
    calls: list[tuple[tuple[str, ...], dict[str, object]]] = []
    monkeypatch.setattr(
        "pyedel.docking.autodock4_execution.subprocess.run",
        _successful_subprocess(calls),
    )

    def failing_loader(**_: object) -> DockingLoadedResult:
        raise AutoDock4ResultContextError("missing atom identity context")

    adapter = AutoDock4Adapter(
        executable=tmp_path / "autodock4",
        version="4.2.6",
        result_loader=failing_loader,
    )
    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.INVALID_OUTPUT
    assert outcome.provenance.output_artifacts[0].role == "docking_log"
