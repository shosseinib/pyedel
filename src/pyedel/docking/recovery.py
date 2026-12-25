"""Pure retry/recovery policy and planning contracts for docking studies."""

from __future__ import annotations

from enum import StrEnum
from typing import TypeVar

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingExecutionFailure,
    DockingFailureCategory,
    DockingFailureStage,
)
from pyedel.docking.orchestration import DockingStudyItem, DockingStudyPlan
from pyedel.runs import RunManifest


__all__ = [
    "DockingRetryDisposition",
    "classify_retry_disposition",
    "create_retry_study_item",
    "validate_study_retry_requests",
]


_EngineParametersT = TypeVar("_EngineParametersT")


class DockingRetryDisposition(StrEnum):
    """Policy disposition for an observed docking execution failure."""

    RETRY_ELIGIBLE = "retry_eligible"
    CONTEXT_CHANGE_REQUIRED = "context_change_required"
    RETRY_BLOCKED = "retry_blocked"


def classify_retry_disposition(
    failure: DockingExecutionFailure,
) -> DockingRetryDisposition:
    """Classify whether one failed execution may be retried explicitly."""
    if not has_runtime_type(failure, DockingExecutionFailure):
        raise ValueError("failure must be a DockingExecutionFailure.")

    category = failure.failure.category
    stage = failure.failure.stage

    if stage is DockingFailureStage.ENGINE_EXECUTION and category in {
        DockingFailureCategory.TIMEOUT,
        DockingFailureCategory.CANCELLED,
    }:
        return DockingRetryDisposition.RETRY_ELIGIBLE

    if category in {
        DockingFailureCategory.INVALID_INPUT,
        DockingFailureCategory.RESOURCE_EXHAUSTED,
        DockingFailureCategory.MISSING_OUTPUT,
        DockingFailureCategory.PARSING_ERROR,
        DockingFailureCategory.INVALID_OUTPUT,
    }:
        return DockingRetryDisposition.CONTEXT_CHANGE_REQUIRED

    return DockingRetryDisposition.RETRY_BLOCKED


def _validate_source_membership(
    *,
    source_item: DockingStudyItem[_EngineParametersT],
    source_failure: DockingExecutionFailure,
) -> None:
    """Validate that the observed failure belongs to the planned source item."""
    if source_failure.execution_id != source_item.execution_id:
        raise ValueError(
            "source_failure execution_id must match source_item execution_id."
        )

    if source_failure.compound != source_item.request.compound:
        raise ValueError("source_failure compound must match source_item compound.")

    if source_failure.receptor_state != source_item.request.receptor_state:
        raise ValueError(
            "source_failure receptor state must match source_item receptor state."
        )


def create_retry_study_item(
    *,
    source_item: DockingStudyItem[_EngineParametersT],
    source_failure: DockingExecutionFailure,
    execution_id: str,
    request: DockingExecutionRequest,
    parameters: _EngineParametersT,
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = (),
    context_changed: bool = False,
) -> DockingStudyItem[_EngineParametersT]:
    """Create one explicit retry attempt without rewriting its failed source."""
    if not has_runtime_type(source_item, DockingStudyItem):
        raise ValueError("source_item must be a DockingStudyItem.")

    if not has_runtime_type(source_failure, DockingExecutionFailure):
        raise ValueError("source_failure must be a DockingExecutionFailure.")

    if not has_runtime_type(request, DockingExecutionRequest):
        raise ValueError("request must be a DockingExecutionRequest.")

    if not has_runtime_type(context_changed, bool):
        raise ValueError("context_changed must be a bool.")

    _validate_source_membership(
        source_item=source_item,
        source_failure=source_failure,
    )

    if request.compound != source_failure.compound:
        raise ValueError(
            "A retry must preserve the failed execution compound identity."
        )

    if request.receptor_state != source_failure.receptor_state:
        raise ValueError(
            "A retry must preserve the failed execution receptor-state identity."
        )

    disposition = classify_retry_disposition(source_failure)
    if disposition is DockingRetryDisposition.RETRY_BLOCKED:
        raise ValueError(
            "The failed execution is not retry-eligible under the current policy."
        )

    if (
        disposition is DockingRetryDisposition.CONTEXT_CHANGE_REQUIRED
        and not context_changed
    ):
        raise ValueError(
            "The failed execution requires an explicit context/input change "
            "before retry."
        )

    return DockingStudyItem(
        execution_id=execution_id,
        request=request,
        parameters=parameters,
        associated_artifacts=associated_artifacts,
        retry_of_execution_id=source_failure.execution_id,
        retry_context_changed=context_changed,
    )


def _plan_items_by_execution_id(
    plan: DockingStudyPlan[_EngineParametersT],
) -> dict[str, DockingStudyItem[_EngineParametersT]]:
    """Index one already validated study plan by execution identity."""
    return {item.execution_id: item for item in plan.items}


def _manifest_failures_by_execution_id(
    manifest: RunManifest,
) -> dict[str, DockingExecutionFailure]:
    """Index only failed execution outcomes from an immutable manifest."""
    return {
        outcome.execution_id: outcome
        for outcome in manifest.executions
        if isinstance(outcome, DockingExecutionFailure)
    }


def validate_study_retry_requests(
    *,
    plan: DockingStudyPlan[_EngineParametersT],
    manifest: RunManifest,
) -> None:
    """Fail closed when explicit retry items violate retry/recovery policy."""
    if not has_runtime_type(plan, DockingStudyPlan):
        raise ValueError("plan must be a DockingStudyPlan.")

    if not has_runtime_type(manifest, RunManifest):
        raise ValueError("manifest must be a RunManifest.")

    if plan.run != manifest.run:
        raise ValueError("manifest.run must match the study plan run identity.")

    plan_items = _plan_items_by_execution_id(plan)
    failures = _manifest_failures_by_execution_id(manifest)
    item_positions = {item.execution_id: index for index, item in enumerate(plan.items)}

    retry_items = tuple(
        filter(
            lambda item: item.retry_of_execution_id is not None,
            plan.items,
        )
    )

    for retry_item in retry_items:
        source_execution_id = retry_item.retry_of_execution_id
        if source_execution_id is None:
            raise AssertionError("Filtered retry item lost retry source identity.")

        source_item = plan_items.get(source_execution_id)
        if source_item is None:
            raise ValueError(
                "Every retry source must also be represented in the study plan."
            )

        if (
            item_positions[source_execution_id]
            >= item_positions[retry_item.execution_id]
        ):
            raise ValueError(
                "A retry source must precede its retry attempt in study order."
            )

        source_failure = failures.get(source_execution_id)
        if source_failure is None:
            raise ValueError(
                "Every retry source must be a failed execution in the manifest."
            )

        _validate_source_membership(
            source_item=source_item,
            source_failure=source_failure,
        )

        if retry_item.request.compound != source_failure.compound:
            raise ValueError(
                "A retry must preserve the failed execution compound identity."
            )

        if retry_item.request.receptor_state != source_failure.receptor_state:
            raise ValueError(
                "A retry must preserve the failed execution receptor-state identity."
            )

        disposition = classify_retry_disposition(source_failure)
        if disposition is DockingRetryDisposition.RETRY_BLOCKED:
            raise ValueError(
                "The failed execution is not retry-eligible under the current policy."
            )

        if (
            disposition is DockingRetryDisposition.CONTEXT_CHANGE_REQUIRED
            and not retry_item.retry_context_changed
        ):
            raise ValueError(
                "The failed execution requires an explicit context/input change "
                "before retry."
            )
