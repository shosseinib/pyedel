"""Unit tests for bounded preflight-aware docking-study execution."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from threading import Barrier, Lock
from time import sleep
from typing import Callable, cast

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
from pyedel.docking.orchestration import (
    DockingStudyItem,
    DockingStudyPlan,
    DockingStudyResumeState,
    classify_study_resume_state,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.preflight import (
    DockingPreflightFailure,
    DockingPreflightGateOutcome,
    DockingPreflightResult,
)
from pyedel.docking.results import DockingPoseResult, DockingResultIdentity
from pyedel.docking.study_execution import (
    DockingStudyExecutionRecord,
    DockingStudyExecutionResult,
    accumulate_study_manifest,
    execute_docking_study,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.runs import RunIdentity, RunManifest


@dataclass(frozen=True, slots=True)
class _FakeParameters:
    seed: int = 1


def _compound(serial: int = 1) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand {serial}",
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


def _receptor_state(serial: int = 1) -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id=f"RSTATE_{serial:06d}",
        construct=ConstructIdentity(
            construct_id=f"CONSTRUCT_{serial:06d}",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value=f"{serial:04d}",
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


def _request(tmp_path: Path, serial: int = 1) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=_compound(serial),
        receptor_state=_receptor_state(serial),
        inputs=(
            DockingInputArtifact(
                role="receptor",
                path=tmp_path / f"receptor-{serial}.pdbqt",
            ),
            DockingInputArtifact(
                role="ligand",
                path=tmp_path / f"ligand-{serial}.pdbqt",
            ),
        ),
    )


def _engine(
    *,
    name: str = "AutoDock Vina",
    version: str | None = "1.2.7",
) -> DockingEngineIdentity:
    return DockingEngineIdentity(name=name, version=version)


def _item(
    tmp_path: Path,
    serial: int = 1,
    *,
    request: DockingExecutionRequest | None = None,
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = (),
    retry_of_execution_id: str | None = None,
    retry_context_changed: bool = False,
) -> DockingStudyItem[_FakeParameters]:
    return DockingStudyItem(
        execution_id=f"DEXEC_{serial:06d}",
        request=request or _request(tmp_path, serial),
        parameters=_FakeParameters(seed=serial),
        associated_artifacts=associated_artifacts,
        retry_of_execution_id=retry_of_execution_id,
        retry_context_changed=retry_context_changed,
    )


def _plan(
    tmp_path: Path,
    *,
    items: tuple[DockingStudyItem[_FakeParameters], ...] | None = None,
    engine: DockingEngineIdentity | None = None,
    run: RunIdentity | None = None,
) -> DockingStudyPlan[_FakeParameters]:
    return DockingStudyPlan(
        run=run or RunIdentity(run_id="RUN_000001"),
        engine=engine or _engine(),
        items=items or (_item(tmp_path),),
    )


def _runtime(
    tmp_path: Path,
    *,
    max_workers: int = 8,
    max_external_processes: int = 2,
    dry_run: bool = False,
) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(
            max_workers=max_workers,
            max_external_processes=max_external_processes,
        ),
        execution=ExecutionPolicy(dry_run=dry_run),
    )


def _provenance(
    engine: DockingEngineIdentity,
    *,
    retry_of_execution_id: str | None = None,
) -> DockingExecutionProvenance:
    return DockingExecutionProvenance(
        engine=engine,
        retry_of_execution_id=retry_of_execution_id,
    )


def _failure(
    *,
    execution_id: str,
    request: DockingExecutionRequest,
    engine: DockingEngineIdentity,
    category: DockingFailureCategory = DockingFailureCategory.ENGINE_ERROR,
    retry_of_execution_id: str | None = None,
) -> DockingExecutionFailure:
    return DockingExecutionFailure(
        execution_id=execution_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        provenance=_provenance(
            engine,
            retry_of_execution_id=retry_of_execution_id,
        ),
        failure=DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=category,
            message="Synthetic engine failure.",
        ),
    )


def _success(
    *,
    execution_id: str,
    request: DockingExecutionRequest,
    engine: DockingEngineIdentity,
) -> DockingExecutionSuccess:
    pose = PoseIdentity(
        pose_id=f"POSE_{int(execution_id[-6:]):06d}",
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
                    x=0.0,
                    y=0.0,
                    z=0.0,
                ),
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
        provenance=_provenance(engine),
        result=result,
    )


def _accepted() -> DockingPreflightResult:
    return DockingPreflightResult(accepted=True)


def _rejected() -> DockingPreflightResult:
    return DockingPreflightResult(
        accepted=False,
        failures=(
            DockingPreflightFailure(
                category="synthetic",
                message="Synthetic preflight rejection.",
                subject="input",
            ),
        ),
    )


class _RecordingValidator:
    def __init__(
        self,
        *,
        rejected_compound_ids: frozenset[str] = frozenset(),
        error: Exception | None = None,
        result: object | None = None,
    ) -> None:
        self.rejected_compound_ids = rejected_compound_ids
        self.error = error
        self.result = result
        self.calls: list[
            tuple[
                DockingExecutionRequest,
                tuple[AssociatedArtifactDigest, ...],
            ]
        ] = []
        self._lock = Lock()

    def __call__(
        self,
        *,
        request: DockingExecutionRequest,
        associated_artifacts: tuple[AssociatedArtifactDigest, ...],
    ) -> DockingPreflightResult:
        with self._lock:
            self.calls.append((request, associated_artifacts))

        if self.error is not None:
            raise self.error

        if self.result is not None:
            return cast(DockingPreflightResult, self.result)

        if request.compound.compound_id in self.rejected_compound_ids:
            return _rejected()

        return _accepted()


class _RecordingAdapter:
    def __init__(
        self,
        *,
        engine: DockingEngineIdentity | object | None = None,
        outcome_factory: Callable[
            [str, DockingExecutionRequest, DockingEngineIdentity],
            DockingExecutionOutcome,
        ]
        | None = None,
        delays: dict[str, float] | None = None,
        barrier: Barrier | None = None,
        error: Exception | None = None,
    ) -> None:
        self._engine = engine if engine is not None else _engine()
        self._outcome_factory = outcome_factory
        self._delays = delays or {}
        self._barrier = barrier
        self._error = error
        self.calls: list[
            tuple[
                str,
                DockingExecutionRequest,
                _FakeParameters,
                RuntimeConfig,
            ]
        ] = []
        self.active = 0
        self.peak_active = 0
        self._lock = Lock()

    @property
    def engine(self) -> DockingEngineIdentity:
        return cast(DockingEngineIdentity, self._engine)

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _FakeParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        with self._lock:
            self.calls.append((execution_id, request, parameters, runtime))
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)

        try:
            if self._barrier is not None:
                self._barrier.wait(timeout=5)
            delay = self._delays.get(execution_id, 0.0)
            if delay:
                sleep(delay)
            if self._error is not None:
                raise self._error

            engine = self.engine
            if self._outcome_factory is not None:
                return self._outcome_factory(execution_id, request, engine)

            return _failure(
                execution_id=execution_id,
                request=request,
                engine=engine,
            )
        finally:
            with self._lock:
                self.active -= 1


def _manifest(
    *,
    run: RunIdentity | None = None,
    executions: tuple[DockingExecutionOutcome, ...] = (),
) -> RunManifest:
    return RunManifest(
        run=run or RunIdentity(run_id="RUN_000001"),
        executions=executions,
    )


def test_execution_record_preserves_item_and_gate_outcome(tmp_path: Path) -> None:
    item = _item(tmp_path)
    gate = DockingPreflightGateOutcome(
        preflight=_rejected(),
        execution=None,
    )

    record = DockingStudyExecutionRecord(item=item, gate_outcome=gate)

    assert record.item is item
    assert record.gate_outcome is gate


def test_execution_record_rejects_invalid_contracts(tmp_path: Path) -> None:
    item = _item(tmp_path)
    gate = DockingPreflightGateOutcome(
        preflight=_rejected(),
        execution=None,
    )

    with pytest.raises(ValueError, match="DockingStudyItem"):
        DockingStudyExecutionRecord(
            item=cast(DockingStudyItem[_FakeParameters], object()),
            gate_outcome=gate,
        )

    with pytest.raises(ValueError, match="DockingPreflightGateOutcome"):
        DockingStudyExecutionRecord(
            item=item,
            gate_outcome=cast(DockingPreflightGateOutcome, object()),
        )


def test_execution_record_is_immutable(tmp_path: Path) -> None:
    record = DockingStudyExecutionRecord(
        item=_item(tmp_path),
        gate_outcome=DockingPreflightGateOutcome(
            preflight=_rejected(),
            execution=None,
        ),
    )

    with pytest.raises(FrozenInstanceError):
        record.item = _item(tmp_path, 2)  # type: ignore[misc]


def test_execution_result_requires_exact_pending_records(tmp_path: Path) -> None:
    first = _item(tmp_path, 1)
    second = _item(tmp_path, 2)
    plan = _plan(tmp_path, items=(first, second))
    resume = classify_study_resume_state(plan=plan, manifest=_manifest())
    first_record = DockingStudyExecutionRecord(
        item=first,
        gate_outcome=DockingPreflightGateOutcome(
            preflight=_rejected(),
            execution=None,
        ),
    )

    with pytest.raises(ValueError, match="exactly, and in order"):
        DockingStudyExecutionResult(
            resume_state=resume,
            records=(first_record,),
        )


def test_execution_result_rejects_invalid_container_contracts(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))
    resume = classify_study_resume_state(plan=plan, manifest=_manifest())

    with pytest.raises(ValueError, match="DockingStudyResumeState"):
        DockingStudyExecutionResult(
            resume_state=cast(
                DockingStudyResumeState[_FakeParameters],
                object(),
            ),
            records=(),
        )

    with pytest.raises(ValueError, match="records must be a tuple"):
        DockingStudyExecutionResult(
            resume_state=resume,
            records=cast(tuple[DockingStudyExecutionRecord[_FakeParameters], ...], []),
        )


def test_execution_result_is_immutable(tmp_path: Path) -> None:
    plan = _plan(tmp_path)
    result = execute_docking_study(
        plan=plan,
        manifest=_manifest(),
        validator=_RecordingValidator(),
        adapter=_RecordingAdapter(),
        runtime=_runtime(tmp_path),
    )

    with pytest.raises(FrozenInstanceError):
        result.records = ()  # type: ignore[misc]


@pytest.mark.parametrize("bad_plan", (None, object(), "study"))
def test_execute_rejects_invalid_plan(tmp_path: Path, bad_plan: object) -> None:
    with pytest.raises(ValueError, match="DockingStudyPlan"):
        execute_docking_study(
            plan=cast(DockingStudyPlan[_FakeParameters], bad_plan),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(),
            runtime=_runtime(tmp_path),
        )


def test_execute_rejects_invalid_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="RunManifest"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=cast(RunManifest, object()),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(),
            runtime=_runtime(tmp_path),
        )


def test_execute_rejects_noncallable_validator(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="validator must be callable"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=cast(_RecordingValidator, object()),
            adapter=_RecordingAdapter(),
            runtime=_runtime(tmp_path),
        )


def test_execute_rejects_invalid_runtime(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="RuntimeConfig"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(),
            runtime=cast(RuntimeConfig, object()),
        )


def test_execute_rejects_dry_run_before_validation_or_execution(
    tmp_path: Path,
) -> None:
    validator = _RecordingValidator()
    adapter = _RecordingAdapter()

    with pytest.raises(ValueError, match="does not support dry_run"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=validator,
            adapter=adapter,
            runtime=_runtime(tmp_path, dry_run=True),
        )

    assert validator.calls == []
    assert adapter.calls == []


def test_execute_rejects_invalid_adapter_engine_contract(tmp_path: Path) -> None:
    adapter = _RecordingAdapter(engine=object())

    with pytest.raises(ValueError, match="DockingEngineIdentity"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )

    assert adapter.calls == []


def test_execute_rejects_adapter_engine_name_mismatch_before_work(
    tmp_path: Path,
) -> None:
    validator = _RecordingValidator()
    adapter = _RecordingAdapter(engine=_engine(name="AutoDock4"))

    with pytest.raises(ValueError, match="compatible"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=validator,
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )

    assert validator.calls == []
    assert adapter.calls == []


def test_execute_rejects_pinned_adapter_version_mismatch_before_work(
    tmp_path: Path,
) -> None:
    adapter = _RecordingAdapter(engine=_engine(version="1.2.6"))

    with pytest.raises(ValueError, match="compatible"):
        execute_docking_study(
            plan=_plan(tmp_path, engine=_engine(version="1.2.7")),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )

    assert adapter.calls == []


def test_execute_accepts_concrete_adapter_version_when_study_version_is_open(
    tmp_path: Path,
) -> None:
    adapter = _RecordingAdapter(engine=_engine(version="1.2.7"))

    result = execute_docking_study(
        plan=_plan(tmp_path, engine=_engine(version=None)),
        manifest=_manifest(),
        validator=_RecordingValidator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )

    assert len(result.records) == 1


def test_execute_returns_without_executor_when_nothing_is_pending(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))
    manifest = _manifest(
        executions=(
            _success(
                execution_id=item.execution_id,
                request=item.request,
                engine=plan.engine,
            ),
        )
    )
    validator = _RecordingValidator()
    adapter = _RecordingAdapter()

    class _ForbiddenExecutor:
        def __init__(self, *args: object, **kwargs: object) -> None:
            raise AssertionError("executor must not be created")

    monkeypatch.setattr(
        "pyedel.docking.study_execution.ThreadPoolExecutor",
        _ForbiddenExecutor,
    )

    result = execute_docking_study(
        plan=plan,
        manifest=manifest,
        validator=validator,
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )

    assert result.records == ()
    assert result.resume_state.succeeded == (item,)
    assert validator.calls == []
    assert adapter.calls == []


def test_execute_processes_only_pending_items_and_does_not_retry_failures(
    tmp_path: Path,
) -> None:
    succeeded = _item(tmp_path, 1)
    failed = _item(tmp_path, 2)
    pending = _item(tmp_path, 3)
    plan = _plan(tmp_path, items=(succeeded, failed, pending))
    manifest = _manifest(
        executions=(
            _success(
                execution_id=succeeded.execution_id,
                request=succeeded.request,
                engine=plan.engine,
            ),
            _failure(
                execution_id=failed.execution_id,
                request=failed.request,
                engine=plan.engine,
            ),
        )
    )
    validator = _RecordingValidator()
    adapter = _RecordingAdapter()

    result = execute_docking_study(
        plan=plan,
        manifest=manifest,
        validator=validator,
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )

    assert result.resume_state.succeeded == (succeeded,)
    assert result.resume_state.failed == (failed,)
    assert result.resume_state.pending == (pending,)
    assert [call[0] for call in adapter.calls] == [pending.execution_id]
    assert tuple(record.item for record in result.records) == (pending,)


def test_execute_forwards_associated_artifacts_to_preflight(tmp_path: Path) -> None:
    artifacts = (
        AssociatedArtifactDigest(role="context", sha256="a" * 64),
        AssociatedArtifactDigest(role="mapping", sha256="b" * 64),
    )
    item = _item(tmp_path, associated_artifacts=artifacts)
    validator = _RecordingValidator()

    execute_docking_study(
        plan=_plan(tmp_path, items=(item,)),
        manifest=_manifest(),
        validator=validator,
        adapter=_RecordingAdapter(),
        runtime=_runtime(tmp_path),
    )

    assert validator.calls == [(item.request, artifacts)]


def test_execute_forwards_item_and_runtime_contracts_to_adapter(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path, 7)
    runtime = _runtime(tmp_path)
    adapter = _RecordingAdapter()

    execute_docking_study(
        plan=_plan(tmp_path, items=(item,)),
        manifest=_manifest(),
        validator=_RecordingValidator(),
        adapter=adapter,
        runtime=runtime,
    )

    assert adapter.calls == [
        (item.execution_id, item.request, item.parameters, runtime)
    ]


def test_preflight_rejection_suppresses_adapter_execution(tmp_path: Path) -> None:
    first = _item(tmp_path, 1)
    second = _item(tmp_path, 2)
    validator = _RecordingValidator(
        rejected_compound_ids=frozenset({second.request.compound.compound_id})
    )
    adapter = _RecordingAdapter()

    result = execute_docking_study(
        plan=_plan(tmp_path, items=(first, second)),
        manifest=_manifest(),
        validator=validator,
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )

    assert {call[0] for call in adapter.calls} == {first.execution_id}
    rejected_record = result.records[1]
    assert rejected_record.item is second
    assert not rejected_record.gate_outcome.preflight.accepted
    assert rejected_record.gate_outcome.execution is None


def test_results_preserve_study_order_despite_reverse_completion(
    tmp_path: Path,
) -> None:
    items = tuple(_item(tmp_path, serial) for serial in (1, 2, 3))
    adapter = _RecordingAdapter(
        delays={
            "DEXEC_000001": 0.06,
            "DEXEC_000002": 0.03,
            "DEXEC_000003": 0.0,
        }
    )

    result = execute_docking_study(
        plan=_plan(tmp_path, items=items),
        manifest=_manifest(),
        validator=_RecordingValidator(),
        adapter=adapter,
        runtime=_runtime(tmp_path, max_external_processes=3),
    )

    assert tuple(record.item.execution_id for record in result.records) == tuple(
        item.execution_id for item in items
    )


def test_external_process_budget_bounds_peak_concurrency_and_ignores_max_workers(
    tmp_path: Path,
) -> None:
    items = tuple(_item(tmp_path, serial) for serial in (1, 2, 3, 4))
    adapter = _RecordingAdapter(barrier=Barrier(2))

    execute_docking_study(
        plan=_plan(tmp_path, items=items),
        manifest=_manifest(),
        validator=_RecordingValidator(),
        adapter=adapter,
        runtime=_runtime(
            tmp_path,
            max_workers=16,
            max_external_processes=2,
        ),
    )

    assert adapter.peak_active == 2


@pytest.mark.parametrize(
    ("pending_count", "process_budget", "expected_workers"),
    ((1, 8, 1), (2, 8, 2), (4, 3, 3)),
)
def test_executor_size_is_minimum_of_pending_and_external_process_budget(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pending_count: int,
    process_budget: int,
    expected_workers: int,
) -> None:
    observed_workers: list[int] = []

    class _CapturingExecutor(ThreadPoolExecutor):
        def __init__(self, *, max_workers: int, thread_name_prefix: str) -> None:
            observed_workers.append(max_workers)
            super().__init__(
                max_workers=max_workers,
                thread_name_prefix=thread_name_prefix,
            )

    monkeypatch.setattr(
        "pyedel.docking.study_execution.ThreadPoolExecutor",
        _CapturingExecutor,
    )
    items = tuple(_item(tmp_path, serial) for serial in range(1, pending_count + 1))

    execute_docking_study(
        plan=_plan(tmp_path, items=items),
        manifest=_manifest(),
        validator=_RecordingValidator(),
        adapter=_RecordingAdapter(),
        runtime=_runtime(
            tmp_path,
            max_external_processes=process_budget,
        ),
    )

    assert observed_workers == [expected_workers]


def test_validator_exception_propagates(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="validator exploded"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(error=RuntimeError("validator exploded")),
            adapter=_RecordingAdapter(),
            runtime=_runtime(tmp_path),
        )


def test_invalid_validator_return_propagates_contract_failure(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DockingPreflightResult"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(result=object()),
            adapter=_RecordingAdapter(),
            runtime=_runtime(tmp_path),
        )


def test_adapter_exception_propagates(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="adapter exploded"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(error=RuntimeError("adapter exploded")),
            runtime=_runtime(tmp_path),
        )


def test_execution_id_mismatch_is_rejected(tmp_path: Path) -> None:
    def wrong_id(
        execution_id: str,
        request: DockingExecutionRequest,
        engine: DockingEngineIdentity,
    ) -> DockingExecutionOutcome:
        return _failure(
            execution_id="DEXEC_999999",
            request=request,
            engine=engine,
        )

    with pytest.raises(ValueError, match="execution_id"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(outcome_factory=wrong_id),
            runtime=_runtime(tmp_path),
        )


def test_execution_compound_mismatch_is_rejected(tmp_path: Path) -> None:
    def wrong_compound(
        execution_id: str,
        request: DockingExecutionRequest,
        engine: DockingEngineIdentity,
    ) -> DockingExecutionOutcome:
        other = DockingExecutionRequest(
            compound=_compound(99),
            receptor_state=request.receptor_state,
            inputs=request.inputs,
        )
        return _failure(
            execution_id=execution_id,
            request=other,
            engine=engine,
        )

    with pytest.raises(ValueError, match="compound"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(outcome_factory=wrong_compound),
            runtime=_runtime(tmp_path),
        )


def test_execution_receptor_state_mismatch_is_rejected(tmp_path: Path) -> None:
    def wrong_receptor(
        execution_id: str,
        request: DockingExecutionRequest,
        engine: DockingEngineIdentity,
    ) -> DockingExecutionOutcome:
        other = DockingExecutionRequest(
            compound=request.compound,
            receptor_state=_receptor_state(99),
            inputs=request.inputs,
        )
        return _failure(
            execution_id=execution_id,
            request=other,
            engine=engine,
        )

    with pytest.raises(ValueError, match="receptor state"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(outcome_factory=wrong_receptor),
            runtime=_runtime(tmp_path),
        )


def test_execution_engine_mismatch_with_adapter_is_rejected(tmp_path: Path) -> None:
    def wrong_engine(
        execution_id: str,
        request: DockingExecutionRequest,
        engine: DockingEngineIdentity,
    ) -> DockingExecutionOutcome:
        return _failure(
            execution_id=execution_id,
            request=request,
            engine=_engine(version="9.9.9"),
        )

    with pytest.raises(ValueError, match="executing adapter"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=_RecordingAdapter(outcome_factory=wrong_engine),
            runtime=_runtime(tmp_path),
        )


def test_exact_adapter_execution_identity_is_accepted(tmp_path: Path) -> None:
    adapter = _RecordingAdapter(engine=_engine(version="1.2.7"))

    result = execute_docking_study(
        plan=_plan(tmp_path, engine=_engine(version=None)),
        manifest=_manifest(),
        validator=_RecordingValidator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )

    execution = result.records[0].gate_outcome.execution
    assert execution is not None
    assert execution.provenance.engine == adapter.engine


def test_manifest_run_mismatch_is_rejected_without_preflight_or_execution(
    tmp_path: Path,
) -> None:
    validator = _RecordingValidator()
    adapter = _RecordingAdapter()

    with pytest.raises(ValueError, match="study plan run identity"):
        execute_docking_study(
            plan=_plan(tmp_path),
            manifest=_manifest(run=RunIdentity(run_id="RUN_000002")),
            validator=validator,
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )

    assert validator.calls == []
    assert adapter.calls == []


def test_execute_runs_explicit_retry_without_reexecuting_failed_source(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    source_failure = _failure(
        execution_id=source.execution_id,
        request=source.request,
        engine=_engine(),
        category=DockingFailureCategory.TIMEOUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )
    adapter = _RecordingAdapter()

    result = execute_docking_study(
        plan=_plan(tmp_path, items=(source, retry)),
        manifest=_manifest(executions=(source_failure,)),
        validator=_RecordingValidator(),
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )

    assert result.resume_state.failed == (source,)
    assert result.resume_state.pending == (retry,)
    assert tuple(call[0] for call in adapter.calls) == (retry.execution_id,)
    execution = result.records[0].gate_outcome.execution
    assert execution is not None
    assert execution.provenance.retry_of_execution_id == source.execution_id


def test_execute_retry_preflight_rejection_does_not_fabricate_execution(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    source_failure = _failure(
        execution_id=source.execution_id,
        request=source.request,
        engine=_engine(),
        category=DockingFailureCategory.TIMEOUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )
    validator = _RecordingValidator(
        rejected_compound_ids=frozenset({source.request.compound.compound_id})
    )
    adapter = _RecordingAdapter()

    result = execute_docking_study(
        plan=_plan(tmp_path, items=(source, retry)),
        manifest=_manifest(executions=(source_failure,)),
        validator=validator,
        adapter=adapter,
        runtime=_runtime(tmp_path),
    )

    assert result.records[0].gate_outcome.execution is None
    assert adapter.calls == []


def test_execute_blocks_nonretryable_failure_before_adapter_execution(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    source_failure = _failure(
        execution_id=source.execution_id,
        request=source.request,
        engine=_engine(),
        category=DockingFailureCategory.ENGINE_ERROR,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
        retry_context_changed=True,
    )
    adapter = _RecordingAdapter()

    with pytest.raises(ValueError, match="not retry-eligible"):
        execute_docking_study(
            plan=_plan(tmp_path, items=(source, retry)),
            manifest=_manifest(executions=(source_failure,)),
            validator=_RecordingValidator(),
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )

    assert adapter.calls == []


def test_execute_requires_context_change_acknowledgement_when_needed(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    source_failure = _failure(
        execution_id=source.execution_id,
        request=source.request,
        engine=_engine(),
        category=DockingFailureCategory.RESOURCE_EXHAUSTED,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )
    adapter = _RecordingAdapter()

    with pytest.raises(ValueError, match="explicit context/input change"):
        execute_docking_study(
            plan=_plan(tmp_path, items=(source, retry)),
            manifest=_manifest(executions=(source_failure,)),
            validator=_RecordingValidator(),
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )

    assert adapter.calls == []


def test_execute_rejects_adapter_retry_lineage_for_nonretry_item(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path, 1)
    adapter = _RecordingAdapter(
        outcome_factory=lambda execution_id, request, engine: _failure(
            execution_id=execution_id,
            request=request,
            engine=engine,
            retry_of_execution_id="DEXEC_000099",
        )
    )

    with pytest.raises(ValueError, match="non-retry study item"):
        execute_docking_study(
            plan=_plan(tmp_path, items=(item,)),
            manifest=_manifest(),
            validator=_RecordingValidator(),
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )


def test_execute_rejects_conflicting_adapter_retry_lineage(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    source_failure = _failure(
        execution_id=source.execution_id,
        request=source.request,
        engine=_engine(),
        category=DockingFailureCategory.TIMEOUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )
    adapter = _RecordingAdapter(
        outcome_factory=lambda execution_id, request, engine: _failure(
            execution_id=execution_id,
            request=request,
            engine=engine,
            retry_of_execution_id="DEXEC_000099",
        )
    )

    with pytest.raises(ValueError, match="conflicts with the study retry source"):
        execute_docking_study(
            plan=_plan(tmp_path, items=(source, retry)),
            manifest=_manifest(executions=(source_failure,)),
            validator=_RecordingValidator(),
            adapter=adapter,
            runtime=_runtime(tmp_path),
        )


def test_accumulate_manifest_appends_retry_without_rewriting_failure(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    source_failure = _failure(
        execution_id=source.execution_id,
        request=source.request,
        engine=_engine(),
        category=DockingFailureCategory.TIMEOUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )
    plan = _plan(tmp_path, items=(source, retry))
    manifest = _manifest(executions=(source_failure,))
    result = execute_docking_study(
        plan=plan,
        manifest=manifest,
        validator=_RecordingValidator(),
        adapter=_RecordingAdapter(
            outcome_factory=lambda execution_id, request, engine: _success(
                execution_id=execution_id,
                request=request,
                engine=engine,
            )
        ),
        runtime=_runtime(tmp_path),
    )

    accumulated = accumulate_study_manifest(
        plan=plan,
        manifest=manifest,
        result=result,
    )

    assert manifest.executions == (source_failure,)
    assert len(accumulated.executions) == 2
    assert accumulated.executions[0] is source_failure
    assert accumulated.executions[1].execution_id == retry.execution_id
    assert (
        accumulated.executions[1].provenance.retry_of_execution_id
        == source.execution_id
    )


def test_accumulate_manifest_skips_preflight_rejection(tmp_path: Path) -> None:
    item = _item(tmp_path, 1)
    plan = _plan(tmp_path, items=(item,))
    manifest = _manifest()
    result = execute_docking_study(
        plan=plan,
        manifest=manifest,
        validator=_RecordingValidator(
            rejected_compound_ids=frozenset({item.request.compound.compound_id})
        ),
        adapter=_RecordingAdapter(),
        runtime=_runtime(tmp_path),
    )

    accumulated = accumulate_study_manifest(
        plan=plan,
        manifest=manifest,
        result=result,
    )

    assert accumulated.executions == ()
    assert result.records[0].gate_outcome.execution is None


def test_accumulate_manifest_rejects_stale_execution_result(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path, 1)
    plan = _plan(tmp_path, items=(item,))
    manifest = _manifest()
    result = execute_docking_study(
        plan=plan,
        manifest=manifest,
        validator=_RecordingValidator(),
        adapter=_RecordingAdapter(),
        runtime=_runtime(tmp_path),
    )
    first_accumulation = accumulate_study_manifest(
        plan=plan,
        manifest=manifest,
        result=result,
    )

    with pytest.raises(ValueError, match="stale or inconsistent"):
        accumulate_study_manifest(
            plan=plan,
            manifest=first_accumulation,
            result=result,
        )


def test_accumulate_manifest_preserves_parent_run(tmp_path: Path) -> None:
    item = _item(tmp_path, 1)
    plan = _plan(tmp_path, items=(item,))
    manifest = RunManifest(
        run=plan.run,
        parent_run=RunIdentity(run_id="RUN_000099"),
    )
    result = execute_docking_study(
        plan=plan,
        manifest=manifest,
        validator=_RecordingValidator(),
        adapter=_RecordingAdapter(),
        runtime=_runtime(tmp_path),
    )

    accumulated = accumulate_study_manifest(
        plan=plan,
        manifest=manifest,
        result=result,
    )

    assert accumulated.parent_run == manifest.parent_run
