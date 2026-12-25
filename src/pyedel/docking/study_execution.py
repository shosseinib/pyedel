"""Bounded preflight-aware execution for typed docking studies."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from typing import Generic, TypeVar

from pyedel.config import RuntimeConfig
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingAdapter
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionOutcome,
)
from pyedel.docking.orchestration import (
    DockingStudyItem,
    DockingStudyPlan,
    DockingStudyResumeState,
    classify_study_resume_state,
)
from pyedel.docking.recovery import validate_study_retry_requests
from pyedel.docking.preflight import (
    DockingPreflightGateOutcome,
    DockingPreflightValidator,
    execute_with_preflight,
)
from pyedel.runs import RunManifest


__all__ = [
    "DockingStudyExecutionRecord",
    "DockingStudyExecutionResult",
    "accumulate_study_manifest",
    "execute_docking_study",
]


_EngineParametersT = TypeVar("_EngineParametersT")


def _engine_matches_study(
    *,
    planned: DockingEngineIdentity,
    observed: DockingEngineIdentity,
) -> bool:
    """Match engine identity while allowing an unpinned study version."""
    if observed.name != planned.name:
        return False

    if planned.version is None:
        return True

    if observed.version is None:
        return False

    return observed.version == planned.version


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingStudyExecutionRecord(Generic[_EngineParametersT]):
    """One planned study item paired with its preflight-gate outcome."""

    item: DockingStudyItem[_EngineParametersT]
    gate_outcome: DockingPreflightGateOutcome

    def __post_init__(self) -> None:
        """Validate immutable record membership without reinterpreting outcomes."""
        if not has_runtime_type(self.item, DockingStudyItem):
            raise ValueError("item must be a DockingStudyItem.")

        if not has_runtime_type(self.gate_outcome, DockingPreflightGateOutcome):
            raise ValueError("gate_outcome must be a DockingPreflightGateOutcome.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingStudyExecutionResult(Generic[_EngineParametersT]):
    """Resume classification plus ordered records for newly processed items."""

    resume_state: DockingStudyResumeState[_EngineParametersT]
    records: tuple[DockingStudyExecutionRecord[_EngineParametersT], ...] = ()

    def __post_init__(self) -> None:
        """Require records to correspond exactly to the original pending items."""
        if not has_runtime_type(self.resume_state, DockingStudyResumeState):
            raise ValueError("resume_state must be a DockingStudyResumeState.")

        if not has_runtime_type(self.records, tuple):
            raise ValueError("records must be a tuple.")

        if not all(
            map(
                lambda record: has_runtime_type(record, DockingStudyExecutionRecord),
                self.records,
            )
        ):
            raise ValueError(
                "Every records member must be a DockingStudyExecutionRecord."
            )

        record_items = tuple(map(lambda record: record.item, self.records))
        if record_items != self.resume_state.pending:
            raise ValueError(
                "records must correspond exactly, and in order, to the pending "
                "study items."
            )


def _validate_adapter_engine(
    *,
    plan: DockingStudyPlan[_EngineParametersT],
    adapter: DockingAdapter[_EngineParametersT],
) -> DockingEngineIdentity:
    """Validate adapter identity before any study execution begins."""
    observed = adapter.engine
    if not has_runtime_type(observed, DockingEngineIdentity):
        raise ValueError("adapter.engine must be a DockingEngineIdentity.")

    if not _engine_matches_study(planned=plan.engine, observed=observed):
        raise ValueError(
            "adapter.engine must be compatible with the docking study engine."
        )

    return observed


def _attach_retry_lineage(
    record: DockingStudyExecutionRecord[_EngineParametersT],
) -> DockingStudyExecutionRecord[_EngineParametersT]:
    """Attach explicit study retry intent to one immutable execution outcome."""
    execution = record.gate_outcome.execution
    expected_source = record.item.retry_of_execution_id

    if execution is None:
        return record

    observed_source = execution.provenance.retry_of_execution_id
    if expected_source is None:
        if observed_source is not None:
            raise ValueError(
                "A non-retry study item received retry provenance from the adapter."
            )
        return record

    if observed_source not in (None, expected_source):
        raise ValueError(
            "Adapter retry provenance conflicts with the study retry source."
        )

    provenance = replace(
        execution.provenance,
        retry_of_execution_id=expected_source,
    )
    execution_with_lineage = replace(
        execution,
        provenance=provenance,
    )
    gate_with_lineage = replace(
        record.gate_outcome,
        execution=execution_with_lineage,
    )
    return replace(record, gate_outcome=gate_with_lineage)


def _validate_execution_identity(
    *,
    record: DockingStudyExecutionRecord[_EngineParametersT],
    adapter_engine: DockingEngineIdentity,
) -> None:
    """Reject accepted outcomes that do not belong to their planned study item."""
    execution = record.gate_outcome.execution
    if execution is None:
        return

    if execution.execution_id != record.item.execution_id:
        raise ValueError(
            "Docking execution outcome execution_id does not match its study item."
        )

    if execution.compound != record.item.request.compound:
        raise ValueError(
            "Docking execution outcome compound does not match its study item."
        )

    if execution.receptor_state != record.item.request.receptor_state:
        raise ValueError(
            "Docking execution outcome receptor state does not match its study item."
        )

    if execution.provenance.engine != adapter_engine:
        raise ValueError(
            "Docking execution outcome engine does not match the executing "
            "adapter identity."
        )


def _execute_study_item(
    item: DockingStudyItem[_EngineParametersT],
    *,
    validator: DockingPreflightValidator,
    adapter: DockingAdapter[_EngineParametersT],
    runtime: RuntimeConfig,
    adapter_engine: DockingEngineIdentity,
) -> DockingStudyExecutionRecord[_EngineParametersT]:
    """Process one pending item through the existing preflight execution gate."""
    gate_outcome = execute_with_preflight(
        validator=validator,
        adapter=adapter,
        execution_id=item.execution_id,
        request=item.request,
        parameters=item.parameters,
        runtime=runtime,
        associated_artifacts=item.associated_artifacts,
    )
    record = DockingStudyExecutionRecord(
        item=item,
        gate_outcome=gate_outcome,
    )
    record = _attach_retry_lineage(record)
    _validate_execution_identity(
        record=record,
        adapter_engine=adapter_engine,
    )
    return record


def execute_docking_study(
    *,
    plan: DockingStudyPlan[_EngineParametersT],
    manifest: RunManifest,
    validator: DockingPreflightValidator,
    adapter: DockingAdapter[_EngineParametersT],
    runtime: RuntimeConfig,
) -> DockingStudyExecutionResult[_EngineParametersT]:
    """Execute only pending study items with bounded external-process concurrency."""
    if not has_runtime_type(plan, DockingStudyPlan):
        raise ValueError("plan must be a DockingStudyPlan.")

    if not has_runtime_type(manifest, RunManifest):
        raise ValueError("manifest must be a RunManifest.")

    if not callable(validator):
        raise ValueError("validator must be callable.")

    if not has_runtime_type(runtime, RuntimeConfig):
        raise ValueError("runtime must be a RuntimeConfig.")

    if runtime.execution.dry_run:
        raise ValueError(
            "execute_docking_study does not support dry_run; use pure planning "
            "contracts for inspection."
        )

    resume_state = classify_study_resume_state(
        plan=plan,
        manifest=manifest,
    )
    validate_study_retry_requests(
        plan=plan,
        manifest=manifest,
    )
    adapter_engine = _validate_adapter_engine(
        plan=plan,
        adapter=adapter,
    )

    if not resume_state.pending:
        return DockingStudyExecutionResult(
            resume_state=resume_state,
            records=(),
        )

    worker_count = min(
        len(resume_state.pending),
        runtime.resources.max_external_processes,
    )
    runner = partial(
        _execute_study_item,
        validator=validator,
        adapter=adapter,
        runtime=runtime,
        adapter_engine=adapter_engine,
    )

    with ThreadPoolExecutor(
        max_workers=worker_count,
        thread_name_prefix="pyedel-docking-study",
    ) as executor:
        records = tuple(executor.map(runner, resume_state.pending))

    return DockingStudyExecutionResult(
        resume_state=resume_state,
        records=records,
    )


def _executions_from_records(
    records: tuple[DockingStudyExecutionRecord[_EngineParametersT], ...],
) -> tuple[DockingExecutionOutcome, ...]:
    """Collect only real engine outcomes; preflight rejections are not executions."""
    return tuple(
        record.gate_outcome.execution
        for record in records
        if record.gate_outcome.execution is not None
    )


def _validate_record_retry_lineage(
    record: DockingStudyExecutionRecord[_EngineParametersT],
) -> None:
    """Require persisted execution lineage to match explicit planning intent."""
    execution = record.gate_outcome.execution
    if execution is None:
        return

    if execution.provenance.retry_of_execution_id != record.item.retry_of_execution_id:
        raise ValueError(
            "Execution retry provenance must match the study item retry source."
        )


def accumulate_study_manifest(
    *,
    plan: DockingStudyPlan[_EngineParametersT],
    manifest: RunManifest,
    result: DockingStudyExecutionResult[_EngineParametersT],
) -> RunManifest:
    """Append newly observed execution outcomes to a fresh immutable manifest."""
    if not has_runtime_type(plan, DockingStudyPlan):
        raise ValueError("plan must be a DockingStudyPlan.")

    if not has_runtime_type(manifest, RunManifest):
        raise ValueError("manifest must be a RunManifest.")

    if not has_runtime_type(result, DockingStudyExecutionResult):
        raise ValueError("result must be a DockingStudyExecutionResult.")

    expected_resume_state = classify_study_resume_state(
        plan=plan,
        manifest=manifest,
    )
    if result.resume_state != expected_resume_state:
        raise ValueError(
            "result.resume_state is stale or inconsistent with the supplied manifest."
        )

    tuple(map(_validate_record_retry_lineage, result.records))
    new_executions = _executions_from_records(result.records)

    accumulated = RunManifest(
        run=manifest.run,
        parent_run=manifest.parent_run,
        executions=manifest.executions + new_executions,
    )

    classify_study_resume_state(
        plan=plan,
        manifest=accumulated,
    )
    return accumulated
