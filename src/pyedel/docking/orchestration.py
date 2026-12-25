"""Pure docking-study planning and resume-state contracts."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Generic, TypeVar

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionSuccess,
)
from pyedel.runs import RunIdentity, RunManifest


__all__ = [
    "DockingStudyItem",
    "DockingStudyPlan",
    "DockingStudyResumeState",
    "classify_study_resume_state",
]


_EngineParametersT = TypeVar("_EngineParametersT")
_DOCKING_EXECUTION_ID_PATTERN = re.compile(r"DEXEC_[0-9]{6}")


def _validate_execution_id(field_name: str, value: str) -> None:
    """Validate one stable docking-execution identifier without rewriting it."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")

    if _DOCKING_EXECUTION_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field_name} must use the form DEXEC_<six_digit_serial>.")

    if value.endswith("_000000"):
        raise ValueError(f"{field_name} serial must be between 000001 and 999999.")


def _validate_associated_artifacts(
    value: tuple[AssociatedArtifactDigest, ...],
) -> None:
    """Validate immutable associated-artifact transport without preflight policy."""
    if not has_runtime_type(value, tuple):
        raise ValueError("associated_artifacts must be a tuple.")

    if not all(
        map(
            lambda artifact: has_runtime_type(artifact, AssociatedArtifactDigest),
            value,
        )
    ):
        raise ValueError(
            "Every associated_artifacts item must be an AssociatedArtifactDigest."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingStudyItem(Generic[_EngineParametersT]):
    """One immutable planned docking execution within a typed study."""

    execution_id: str
    request: DockingExecutionRequest
    parameters: _EngineParametersT
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = ()
    retry_of_execution_id: str | None = None
    retry_context_changed: bool = False

    def __post_init__(self) -> None:
        """Validate item identity and explicit retry intent without side effects."""
        _validate_execution_id("execution_id", self.execution_id)

        if not has_runtime_type(self.request, DockingExecutionRequest):
            raise ValueError("request must be a DockingExecutionRequest.")

        _validate_associated_artifacts(self.associated_artifacts)

        if self.retry_of_execution_id is not None:
            _validate_execution_id(
                "retry_of_execution_id",
                self.retry_of_execution_id,
            )
            if self.retry_of_execution_id == self.execution_id:
                raise ValueError("A study item must not retry itself.")

        if not has_runtime_type(self.retry_context_changed, bool):
            raise ValueError("retry_context_changed must be a bool.")

        if self.retry_of_execution_id is None and self.retry_context_changed:
            raise ValueError("retry_context_changed requires retry_of_execution_id.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingStudyPlan(Generic[_EngineParametersT]):
    """Immutable single-engine study plan for one identified run."""

    run: RunIdentity
    engine: DockingEngineIdentity
    items: tuple[DockingStudyItem[_EngineParametersT], ...]

    def __post_init__(self) -> None:
        """Validate study identity and unique planned execution identities."""
        if not has_runtime_type(self.run, RunIdentity):
            raise ValueError("run must be a RunIdentity.")

        if not has_runtime_type(self.engine, DockingEngineIdentity):
            raise ValueError("engine must be a DockingEngineIdentity.")

        if not has_runtime_type(self.items, tuple):
            raise ValueError("items must be a tuple.")

        if not self.items:
            raise ValueError("items must not be empty.")

        if not all(
            map(
                lambda item: has_runtime_type(item, DockingStudyItem),
                self.items,
            )
        ):
            raise ValueError("Every items member must be a DockingStudyItem.")

        execution_ids = tuple(map(lambda item: item.execution_id, self.items))
        if len(set(execution_ids)) != len(execution_ids):
            raise ValueError("items must not contain duplicate execution IDs.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingStudyResumeState(Generic[_EngineParametersT]):
    """Pure partition of planned study items by prior execution state."""

    pending: tuple[DockingStudyItem[_EngineParametersT], ...] = ()
    succeeded: tuple[DockingStudyItem[_EngineParametersT], ...] = ()
    failed: tuple[DockingStudyItem[_EngineParametersT], ...] = ()

    def __post_init__(self) -> None:
        """Validate a disjoint immutable partition without inventing outcomes."""
        groups = (self.pending, self.succeeded, self.failed)

        if not all(map(lambda group: has_runtime_type(group, tuple), groups)):
            raise ValueError("pending, succeeded, and failed must all be tuples.")

        members = tuple(item for group in groups for item in group)
        if not all(
            map(
                lambda item: has_runtime_type(item, DockingStudyItem),
                members,
            )
        ):
            raise ValueError("Every resume-state member must be a DockingStudyItem.")

        execution_ids = tuple(map(lambda item: item.execution_id, members))
        if len(set(execution_ids)) != len(execution_ids):
            raise ValueError(
                "A study item must not appear in more than one resume-state group."
            )


def _outcomes_by_execution_id(
    manifest: RunManifest,
) -> dict[str, DockingExecutionOutcome]:
    """Index an already validated immutable manifest by execution identity."""
    return {outcome.execution_id: outcome for outcome in manifest.executions}


def _engine_matches_plan(
    *,
    planned: DockingEngineIdentity,
    observed: DockingEngineIdentity,
) -> bool:
    """Match engine identity while treating an unspecified plan version as open."""
    if observed.name != planned.name:
        return False

    if planned.version is None:
        return True

    if observed.version is None:
        return False

    return observed.version == planned.version


def _validate_matched_outcome(
    *,
    item: DockingStudyItem[_EngineParametersT],
    outcome: DockingExecutionOutcome,
    engine: DockingEngineIdentity,
) -> None:
    """Reject execution-ID collisions with inconsistent scientific provenance."""
    if outcome.compound != item.request.compound:
        raise ValueError(
            f"Execution {item.execution_id} has compound identity inconsistent "
            "with the study plan."
        )

    if outcome.receptor_state != item.request.receptor_state:
        raise ValueError(
            f"Execution {item.execution_id} has receptor-state identity "
            "inconsistent with the study plan."
        )

    if not _engine_matches_plan(
        planned=engine,
        observed=outcome.provenance.engine,
    ):
        raise ValueError(
            f"Execution {item.execution_id} has engine identity inconsistent "
            "with the study plan."
        )


def _validate_optional_match(
    *,
    pair: tuple[
        DockingStudyItem[_EngineParametersT],
        DockingExecutionOutcome | None,
    ],
    engine: DockingEngineIdentity,
) -> None:
    """Validate a matched outcome only when the manifest contains one."""
    item, outcome = pair
    if outcome is None:
        return

    _validate_matched_outcome(
        item=item,
        outcome=outcome,
        engine=engine,
    )


def classify_study_resume_state(
    *,
    plan: DockingStudyPlan[_EngineParametersT],
    manifest: RunManifest,
) -> DockingStudyResumeState[_EngineParametersT]:
    """Classify planned executions as pending, succeeded, or failed, purely."""
    if not has_runtime_type(plan, DockingStudyPlan):
        raise ValueError("plan must be a DockingStudyPlan.")

    if not has_runtime_type(manifest, RunManifest):
        raise ValueError("manifest must be a RunManifest.")

    if manifest.run != plan.run:
        raise ValueError("manifest.run must match the study plan run identity.")

    outcomes = _outcomes_by_execution_id(manifest)

    matched = tuple((item, outcomes.get(item.execution_id)) for item in plan.items)

    tuple(
        map(
            lambda pair: _validate_optional_match(
                pair=pair,
                engine=plan.engine,
            ),
            matched,
        )
    )

    pending = tuple(
        map(
            lambda pair: pair[0],
            filter(lambda pair: pair[1] is None, matched),
        )
    )
    succeeded = tuple(
        map(
            lambda pair: pair[0],
            filter(
                lambda pair: isinstance(pair[1], DockingExecutionSuccess),
                matched,
            ),
        )
    )
    failed = tuple(
        map(
            lambda pair: pair[0],
            filter(
                lambda pair: isinstance(pair[1], DockingExecutionFailure),
                matched,
            ),
        )
    )

    return DockingStudyResumeState(
        pending=pending,
        succeeded=succeeded,
        failed=failed,
    )
