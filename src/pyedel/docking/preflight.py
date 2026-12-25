"""Engine-neutral pre-execution validation and execution-gate contracts.

This module defines immutable preflight decisions and the orchestration boundary
that prevents a docking adapter from starting when preflight validation rejects
the requested execution context. Engine-specific validation remains outside this
module
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, TypeVar

from pyedel.config import RuntimeConfig
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingAdapter, DockingExecutionRequest
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionSuccess,
)


__all__ = [
    "DockingPreflightFailure",
    "DockingPreflightGateOutcome",
    "DockingPreflightResult",
    "DockingPreflightValidator",
    "execute_with_preflight",
]


_EngineParametersT = TypeVar("_EngineParametersT")


def _clean_text(field_name: str, value: str) -> None:
    """Validate required source-faithful text without rewriting it."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value:
        raise ValueError(f"{field_name} must not be empty.")
    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _optional_clean_text(field_name: str, value: str | None) -> None:
    """Validate optional source-faithful text."""
    if value is not None:
        _clean_text(field_name, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingPreflightFailure:
    """One explicit reason why a docking execution cannot start."""

    category: str
    message: str
    subject: str
    expected: str | None = None
    observed: str | None = None

    def __post_init__(self) -> None:
        """Validate inspectable failure semantics."""
        _clean_text("category", self.category)
        _clean_text("message", self.message)
        _clean_text("subject", self.subject)
        _optional_clean_text("expected", self.expected)
        _optional_clean_text("observed", self.observed)


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingPreflightResult:
    """Immutable decision produced before a docking engine may start."""

    accepted: bool
    failures: tuple[DockingPreflightFailure, ...] = ()

    def __post_init__(self) -> None:
        """Validate consistency between acceptance and failure records."""
        if not has_runtime_type(self.accepted, bool):
            raise ValueError("accepted must be a bool.")

        if not has_runtime_type(self.failures, tuple):
            raise ValueError("failures must be a tuple.")

        if not all(
            map(
                lambda failure: has_runtime_type(
                    failure,
                    DockingPreflightFailure,
                ),
                self.failures,
            )
        ):
            raise ValueError(
                "failures must contain only DockingPreflightFailure values."
            )

        if self.accepted and self.failures:
            raise ValueError("accepted preflight results cannot contain failures.")

        if not self.accepted and not self.failures:
            raise ValueError("rejected preflight results must contain failures.")


class DockingPreflightValidator(Protocol):
    """Engine-neutral callable contract for execution eligibility checks."""

    def __call__(
        self,
        *,
        request: DockingExecutionRequest,
        associated_artifacts: tuple[AssociatedArtifactDigest, ...],
    ) -> DockingPreflightResult:
        """Return one explicit pre-execution validation decision."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingPreflightGateOutcome:
    """Preflight decision plus an execution outcome only when execution ran."""

    preflight: DockingPreflightResult
    execution: DockingExecutionOutcome | None = None

    def __post_init__(self) -> None:
        """Keep rejected preflight distinct from an executed engine failure."""
        if not has_runtime_type(self.preflight, DockingPreflightResult):
            raise ValueError("preflight must be a DockingPreflightResult.")

        if self.preflight.accepted:
            if not isinstance(
                self.execution,
                (DockingExecutionSuccess, DockingExecutionFailure),
            ):
                raise ValueError(
                    "accepted preflight must contain a docking execution outcome."
                )
            return

        if self.execution is not None:
            raise ValueError(
                "rejected preflight must not contain a docking execution outcome."
            )


def execute_with_preflight(
    *,
    validator: DockingPreflightValidator,
    adapter: DockingAdapter[_EngineParametersT],
    execution_id: str,
    request: DockingExecutionRequest,
    parameters: _EngineParametersT,
    runtime: RuntimeConfig,
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = (),
) -> DockingPreflightGateOutcome:
    """Run one adapter only after an engine-neutral preflight decision accepts."""
    preflight = validator(
        request=request,
        associated_artifacts=associated_artifacts,
    )

    if not has_runtime_type(preflight, DockingPreflightResult):
        raise ValueError("validator must return a DockingPreflightResult.")

    if not preflight.accepted:
        return DockingPreflightGateOutcome(
            preflight=preflight,
            execution=None,
        )

    execution = adapter.execute(
        execution_id=execution_id,
        request=request,
        parameters=parameters,
        runtime=runtime,
    )

    return DockingPreflightGateOutcome(
        preflight=preflight,
        execution=execution,
    )
