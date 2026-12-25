"""Tests for the independent resumable production runner shell."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import pytest

from pyedel.config import ExecutionPolicy, ResourceBudget, RuntimeConfig, RuntimePaths
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
)
from pyedel.docking.orchestration import DockingStudyItem, DockingStudyPlan
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.preflight import (
    DockingPreflightResult,
)
from pyedel.docking.production_runner import (
    ProductionRunStatus,
    ProductionRunnerConfig,
    ProgressEvent,
    run_production_study,
)
from pyedel.docking.results import DockingPoseResult, DockingResultIdentity
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.runs import RunIdentity, RunManifest


@dataclass(frozen=True, slots=True)
class _P:
    seed: int = 1


def _compound(n: int) -> CompoundIdentity:
    return CompoundIdentity(compound_id=f"CMPD_{n:06d}", preferred_name=f"ligand {n}")


def _state(n: int) -> ReceptorStateIdentity:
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
        receptor_state_id=f"RSTATE_{n:06d}",
        construct=ConstructIdentity(
            construct_id=f"CONSTRUCT_{n:06d}",
            target=target,
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(namespace="PDB", value=f"{n:04d}"),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _request(tmp_path: Path, n: int) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=_compound(n),
        receptor_state=_state(n),
        inputs=(
            DockingInputArtifact(role="receptor", path=tmp_path / f"r{n}.pdbqt"),
            DockingInputArtifact(role="ligand", path=tmp_path / f"l{n}.pdbqt"),
        ),
    )


def _item(tmp_path: Path, n: int) -> DockingStudyItem[_P]:
    return DockingStudyItem(
        execution_id=f"DEXEC_{n:06d}",
        request=_request(tmp_path, n),
        parameters=_P(seed=n),
    )


def _plan(tmp_path: Path, count: int = 2) -> DockingStudyPlan[_P]:
    return DockingStudyPlan(
        run=RunIdentity(run_id="RUN_000123"),
        engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.7"),
        items=tuple(_item(tmp_path, n) for n in range(1, count + 1)),
    )


def _runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(work_root=tmp_path / "work", output_root=tmp_path / "out"),
        resources=ResourceBudget(max_workers=2, max_external_processes=2),
        execution=ExecutionPolicy(),
    )


def _prov(engine: DockingEngineIdentity) -> DockingExecutionProvenance:
    return DockingExecutionProvenance(engine=engine)


def _success(
    execution_id: str, request: DockingExecutionRequest, engine: DockingEngineIdentity
) -> DockingExecutionSuccess:
    pose = PoseIdentity(
        pose_id=f"POSE_{int(execution_id[-6:]):06d}",
        compound=request.compound,
        receptor_state=request.receptor_state,
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000001"),
            atoms=(
                PoseAtomCoordinate(local_atom_index=1, atomic_number=6, x=0, y=0, z=0),
            ),
        ),
    )
    result = DockingResultIdentity(
        result_id=f"DRESULT_{int(execution_id[-6:]):06d}",
        compound=request.compound,
        receptor_state=request.receptor_state,
        pose_results=(DockingPoseResult(pose=pose),),
    )
    return DockingExecutionSuccess(
        execution_id=execution_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        provenance=_prov(engine),
        result=result,
    )


def _failure(
    execution_id: str, request: DockingExecutionRequest, engine: DockingEngineIdentity
) -> DockingExecutionFailure:
    return DockingExecutionFailure(
        execution_id=execution_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        provenance=_prov(engine),
        failure=DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=DockingFailureCategory.ENGINE_ERROR,
            message="synthetic",
        ),
    )


class _Validator:
    def __call__(
        self,
        *,
        request: DockingExecutionRequest,
        associated_artifacts: tuple[AssociatedArtifactDigest, ...],
    ) -> DockingPreflightResult:
        return DockingPreflightResult(accepted=True)


def _never(_id: str) -> bool:
    return False


class _Adapter:
    def __init__(
        self,
        *,
        fail: Callable[[str], bool] | None = None,
        interrupt: Callable[[str], bool] | None = None,
    ) -> None:
        self.engine = DockingEngineIdentity(name="AutoDock Vina", version="1.2.7")
        self.calls: list[str] = []
        self._fail: Callable[[str], bool] = fail or _never
        self._interrupt: Callable[[str], bool] = interrupt or _never

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _P,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        self.calls.append(execution_id)
        if self._interrupt(execution_id):
            raise KeyboardInterrupt
        if self._fail(execution_id):
            return _failure(execution_id, request, self.engine)
        return _success(execution_id, request, self.engine)


def _config(
    tmp_path: Path, workers: int = 2, pause: Path | None = None
) -> ProductionRunnerConfig:
    return ProductionRunnerConfig(
        manifest_path=tmp_path / "manifest.json",
        input_manifest_path=tmp_path / "inputs.json",
        max_workers=workers,
        pause_file=pause,
    )


def test_runner_completes_and_is_idempotent(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    adapter = _Adapter()
    events: list[ProgressEvent] = []
    first = run_production_study(
        plan=plan,
        config=_config(tmp_path),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
        progress=events.append,
    )
    assert first.status is ProductionRunStatus.COMPLETED
    assert len(first.manifest.executions) == 2
    assert len(events) == 1
    calls = tuple(adapter.calls)
    second = run_production_study(
        plan=plan,
        config=_config(tmp_path),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )
    assert second.status is ProductionRunStatus.COMPLETED
    assert tuple(adapter.calls) == calls


def test_runner_resumes_pending_only(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    adapter = _Adapter()
    first = run_production_study(
        plan=plan,
        config=_config(tmp_path, workers=1),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )
    assert first.status is ProductionRunStatus.COMPLETED
    # Remove the second outcome by starting a fresh manifest with only the first success.
    from pyedel.run_manifest_io import write_run_manifest

    manifest = RunManifest(run=plan.run, executions=(first.manifest.executions[0],))
    write_run_manifest(tmp_path / "manifest.json", manifest)
    adapter2 = _Adapter()
    second = run_production_study(
        plan=plan,
        config=_config(tmp_path),
        validator=_Validator(),
        adapter=adapter2,
        runtime=_runtime(tmp_path),
    )
    assert second.status is ProductionRunStatus.COMPLETED
    assert adapter2.calls == ["DEXEC_000002"]


def test_pause_file_stops_before_engine(tmp_path: Path) -> None:
    pause = tmp_path / "PAUSE"
    pause.write_text("pause\n")
    adapter = _Adapter()
    result = run_production_study(
        plan=_plan(tmp_path),
        config=_config(tmp_path, pause=pause),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )
    assert result.status is ProductionRunStatus.PAUSED
    assert adapter.calls == []
    assert result.pending_execution_ids == ("DEXEC_000001", "DEXEC_000002")


def test_failure_is_preserved_and_not_retried(tmp_path: Path) -> None:
    adapter = _Adapter(fail=lambda execution_id: execution_id == "DEXEC_000001")
    first = run_production_study(
        plan=_plan(tmp_path),
        config=_config(tmp_path),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )
    assert first.status is ProductionRunStatus.BLOCKED
    assert first.failed_execution_ids == ("DEXEC_000001",)
    assert len(first.manifest.executions) == 2
    calls = tuple(adapter.calls)
    second = run_production_study(
        plan=_plan(tmp_path),
        config=_config(tmp_path),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )
    assert second.status is ProductionRunStatus.BLOCKED
    assert tuple(adapter.calls) == calls


def test_worker_ceiling_is_enforced(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="between 1 and 7"):
        _config(tmp_path, workers=8)


def test_input_manifest_refuses_silent_overwrite(tmp_path: Path) -> None:
    path = tmp_path / "inputs.json"
    path.write_text("different\n")
    with pytest.raises(FileExistsError, match="different content"):
        run_production_study(
            plan=_plan(tmp_path),
            config=ProductionRunnerConfig(
                manifest_path=tmp_path / "manifest.json",
                input_manifest_path=path,
                max_workers=1,
            ),
            validator=_Validator(),
            adapter=_Adapter(),
            runtime=_runtime(tmp_path),
        )


def test_interrupted_run_persists_completed_prefix_and_recovers(tmp_path: Path) -> None:
    adapter = _Adapter(interrupt=lambda execution_id: execution_id == "DEXEC_000002")
    first = run_production_study(
        plan=_plan(tmp_path),
        config=_config(tmp_path, workers=1),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )
    assert first.status is ProductionRunStatus.PAUSED
    assert first.processed_execution_ids == ("DEXEC_000001",)
    assert first.pending_execution_ids == ("DEXEC_000002",)
    adapter2 = _Adapter()
    second = run_production_study(
        plan=_plan(tmp_path),
        config=_config(tmp_path, workers=1),
        validator=_Validator(),
        adapter=adapter2,
        runtime=_runtime(tmp_path),
    )
    assert second.status is ProductionRunStatus.COMPLETED
    assert adapter2.calls == ["DEXEC_000002"]


def test_runner_calls_adapter_recovery_hook_for_pending_items(tmp_path: Path) -> None:
    class _RecoveringAdapter(_Adapter):
        def __init__(self) -> None:
            super().__init__(
                interrupt=lambda execution_id: execution_id == "DEXEC_000002"
            )
            self.recovered: list[str] = []

        def recover_interrupted(
            self, *, execution_id: str, runtime: RuntimeConfig
        ) -> None:
            self.recovered.append(execution_id)

    adapter = _RecoveringAdapter()
    result = run_production_study(
        plan=_plan(tmp_path),
        config=_config(tmp_path, workers=1),
        validator=_Validator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )
    assert result.status is ProductionRunStatus.PAUSED
    assert adapter.recovered == ["DEXEC_000001", "DEXEC_000002"]
