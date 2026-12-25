"""Independent, resumable shell for production docking studies.

The scientific execution contracts remain in :mod:`pyedel.docking.orchestration`,
:mod:`pyedel.docking.study_execution` and the engine adapters. This module adds
the filesystem shell needed for an unattended production run: a persisted input
manifest, deterministic chunk scheduling, atomic manifest commits, pause/resume,
interrupted-run recovery, progress reporting and a hard concurrency ceiling.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import Callable, Generic, TypeVar

from pyedel.config import RuntimeConfig
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingAdapter
from pyedel.docking.orchestration import (
    DockingStudyItem as DockingStudyItem,
    DockingStudyPlan,
    DockingStudyResumeState as DockingStudyResumeState,
    classify_study_resume_state,
)
from pyedel.docking.preflight import DockingPreflightValidator
from pyedel.docking.study_execution import (
    accumulate_study_manifest,
    execute_docking_study,
)
from pyedel.runs import RunManifest


__all__ = [
    "MAX_PRODUCTION_WORKERS",
    "ProductionRunResult",
    "ProductionRunStatus",
    "ProductionRunnerConfig",
    "ProgressEvent",
    "run_production_study",
]


MAX_PRODUCTION_WORKERS = 7
_EngineParametersT = TypeVar("_EngineParametersT")


class ProductionRunStatus(StrEnum):
    """Terminal state of one production-run invocation."""

    COMPLETED = "completed"
    PAUSED = "paused"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True, kw_only=True)
class ProductionRunnerConfig:
    """Filesystem and concurrency controls for one production invocation."""

    manifest_path: Path
    input_manifest_path: Path
    max_workers: int = 1
    pause_file: Path | None = None

    def __post_init__(self) -> None:
        """Validate paths and the hard 7-worker ceiling."""
        if (
            not has_runtime_type(self.manifest_path, Path)
            or not self.manifest_path.is_absolute()
        ):
            raise ValueError("manifest_path must be an absolute Path.")
        if (
            not has_runtime_type(self.input_manifest_path, Path)
            or not self.input_manifest_path.is_absolute()
        ):
            raise ValueError("input_manifest_path must be an absolute Path.")
        if isinstance(self.max_workers, bool) or not has_runtime_type(
            self.max_workers, int
        ):
            raise ValueError("max_workers must be an integer.")
        if not 1 <= self.max_workers <= MAX_PRODUCTION_WORKERS:
            raise ValueError(
                f"max_workers must be between 1 and {MAX_PRODUCTION_WORKERS}."
            )
        if self.pause_file is not None:
            if (
                not has_runtime_type(self.pause_file, Path)
                or not self.pause_file.is_absolute()
            ):
                raise ValueError("pause_file must be an absolute Path or None.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ProgressEvent:
    """One explicit progress observation after an atomic manifest commit."""

    completed: int
    total: int
    pending: int
    failed: int
    last_execution_id: str | None

    def __post_init__(self) -> None:
        """Validate progress counters."""
        for name in ("completed", "total", "pending", "failed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer.")
        if self.completed > self.total:
            raise ValueError("completed must not exceed total.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ProductionRunResult(Generic[_EngineParametersT]):
    """Result of one runner invocation; the manifest is always the durable state."""

    status: ProductionRunStatus
    manifest: RunManifest
    plan: DockingStudyPlan[_EngineParametersT]
    processed_execution_ids: tuple[str, ...]
    pending_execution_ids: tuple[str, ...]
    failed_execution_ids: tuple[str, ...]
    progress: tuple[ProgressEvent, ...]
    input_manifest_path: Path

    def __post_init__(self) -> None:
        """Validate result membership and status consistency."""
        if not has_runtime_type(self.status, ProductionRunStatus):
            raise ValueError("status must be a ProductionRunStatus.")
        if not has_runtime_type(self.manifest, RunManifest):
            raise ValueError("manifest must be a RunManifest.")
        if not has_runtime_type(self.plan, DockingStudyPlan):
            raise ValueError("plan must be a DockingStudyPlan.")


def _atomic_write_text(path: Path, text: str) -> None:
    """Durably replace one text file without truncating prior state."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, path)
    except BaseException:
        temporary_path.unlink(missing_ok=True)
        raise


def _input_manifest(plan: DockingStudyPlan[_EngineParametersT]) -> dict[str, object]:
    """Return the explicit, deterministic input manifest for one plan."""
    return {
        "run_id": plan.run.run_id,
        "engine": {"name": plan.engine.name, "version": plan.engine.version},
        "items": [
            {
                "execution_id": item.execution_id,
                "compound_id": item.request.compound.compound_id,
                "receptor_state_id": item.request.receptor_state.receptor_state_id,
                "inputs": [
                    {"role": artifact.role, "path": str(artifact.path)}
                    for artifact in item.request.inputs
                ],
                "associated_artifacts": [
                    {"role": artifact.role, "sha256": artifact.sha256}
                    for artifact in item.associated_artifacts
                ],
                "retry_of_execution_id": item.retry_of_execution_id,
            }
            for item in plan.items
        ],
    }


def _write_input_manifest(
    path: Path, plan: DockingStudyPlan[_EngineParametersT]
) -> None:
    """Write the explicit input manifest, refusing a silent incompatible overwrite."""
    payload = json.dumps(_input_manifest(plan), indent=2, sort_keys=True) + "\n"
    if path.exists():
        existing = path.read_text(encoding="utf-8")
        if existing != payload:
            raise FileExistsError(
                f"input manifest already exists with different content: {path}"
            )
        return
    _atomic_write_text(path, payload)


def _effective_runtime(runtime: RuntimeConfig, workers: int) -> RuntimeConfig:
    """Return runtime with the runner's hard process ceiling applied."""
    effective = min(workers, runtime.resources.max_external_processes)
    return replace(
        runtime,
        resources=replace(runtime.resources, max_external_processes=effective),
    )


def run_production_study(
    *,
    plan: DockingStudyPlan[_EngineParametersT],
    config: ProductionRunnerConfig,
    validator: DockingPreflightValidator,
    adapter: DockingAdapter[_EngineParametersT],
    runtime: RuntimeConfig,
    progress: Callable[[ProgressEvent], None] | None = None,
) -> ProductionRunResult[_EngineParametersT]:
    """Execute pending study items with atomic manifest checkpoints.

    The runner never starts an engine when the manifest is already complete, and
    never retries failed outcomes implicitly. A pause file or KeyboardInterrupt
    stops between deterministic chunks; the manifest remains the resume state.
    """
    if not has_runtime_type(plan, DockingStudyPlan):
        raise ValueError("plan must be a DockingStudyPlan.")
    if not has_runtime_type(config, ProductionRunnerConfig):
        raise ValueError("config must be a ProductionRunnerConfig.")
    if not callable(validator):
        raise ValueError("validator must be callable.")
    if not has_runtime_type(runtime, RuntimeConfig):
        raise ValueError("runtime must be a RuntimeConfig.")
    if progress is not None and not callable(progress):
        raise ValueError("progress must be callable or None.")

    from pyedel.run_manifest_io import load_run_manifest, write_run_manifest

    manifest_path = config.manifest_path
    _write_input_manifest(config.input_manifest_path, plan)
    if manifest_path.exists():
        manifest = load_run_manifest(manifest_path)
        if manifest.run != plan.run:
            raise ValueError("persisted manifest run does not match the study plan.")
    else:
        manifest = RunManifest(run=plan.run)
        write_run_manifest(manifest_path, manifest)

    effective_runtime = _effective_runtime(runtime, config.max_workers)
    processed: list[str] = []
    events: list[ProgressEvent] = []
    paused = False
    try:
        while True:
            if config.pause_file is not None and config.pause_file.exists():
                paused = True
                break
            resume = classify_study_resume_state(plan=plan, manifest=manifest)
            if not resume.pending:
                break
            chunk = resume.pending[: config.max_workers]
            recovery = getattr(adapter, "recover_interrupted", None)
            if callable(recovery):
                for item in chunk:
                    recovery(execution_id=item.execution_id, runtime=effective_runtime)
            chunk_plan = replace(plan, items=chunk)
            chunk_result = execute_docking_study(
                plan=chunk_plan,
                manifest=manifest,
                validator=validator,
                adapter=adapter,
                runtime=effective_runtime,
            )
            new_ids = tuple(
                record.gate_outcome.execution.execution_id
                for record in chunk_result.records
                if record.gate_outcome.execution is not None
            )
            if not new_ids:
                # A rejected preflight leaves the item pending; fail closed.
                break
            manifest = accumulate_study_manifest(
                plan=chunk_plan, manifest=manifest, result=chunk_result
            )
            write_run_manifest(manifest_path, manifest)
            processed.extend(new_ids)
            resume_after = classify_study_resume_state(plan=plan, manifest=manifest)
            event = ProgressEvent(
                completed=len(resume_after.succeeded) + len(resume_after.failed),
                total=len(plan.items),
                pending=len(resume_after.pending),
                failed=len(resume_after.failed),
                last_execution_id=new_ids[-1],
            )
            events.append(event)
            if progress is not None:
                progress(event)
    except KeyboardInterrupt:
        paused = True

    resume = classify_study_resume_state(plan=plan, manifest=manifest)
    if resume.pending and not paused:
        status = ProductionRunStatus.BLOCKED
    elif resume.failed:
        status = ProductionRunStatus.BLOCKED
    elif resume.pending:
        status = ProductionRunStatus.PAUSED
    else:
        status = ProductionRunStatus.COMPLETED
    return ProductionRunResult(
        status=status,
        manifest=manifest,
        plan=plan,
        processed_execution_ids=tuple(processed),
        pending_execution_ids=tuple(item.execution_id for item in resume.pending),
        failed_execution_ids=tuple(item.execution_id for item in resume.failed),
        progress=tuple(events),
        input_manifest_path=config.input_manifest_path,
    )
