"""Run identity, execution context, and manifest contracts."""

import re
from dataclasses import dataclass

from pyedel._validation import is_of_type
from pyedel.config import RuntimeConfig
from pyedel.docking.executions import (
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionSuccess,
)


__all__ = [
    "ExecutionContext",
    "RunIdentity",
    "RunManifest",
]


_RUN_ID_PATTERN = re.compile(r"RUN_[0-9]{6}")


def _clean_text(field_name: str, value: str) -> None:
    """Validate required text without rewriting stored content."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _validate_run_id(value: str) -> None:
    """Validate a stable internal run identifier."""
    _clean_text("run_id", value)

    if _RUN_ID_PATTERN.fullmatch(value) is None:
        raise ValueError("run_id must use the form RUN_<six_digit_serial>.")

    if value.endswith("_000000"):
        raise ValueError("run_id serial must be between 000001 and 999999.")


@dataclass(frozen=True, slots=True, kw_only=True)
class RunIdentity:
    """Stable internal identity of one computational run."""

    run_id: str

    def __post_init__(self) -> None:
        """Validate the stable run identifier."""
        _validate_run_id(self.run_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionContext:
    """Runtime configuration associated with one identified run."""

    run: RunIdentity
    runtime: RuntimeConfig

    def __post_init__(self) -> None:
        """Validate the run and runtime contracts without performing I/O."""
        if not is_of_type(self.run, RunIdentity):
            raise ValueError("run must be a RunIdentity.")

        if not is_of_type(self.runtime, RuntimeConfig):
            raise ValueError("runtime must be a RuntimeConfig.")


@dataclass(frozen=True, slots=True, kw_only=True)
class RunManifest:
    """Immutable record of execution outcomes belonging to one run."""

    run: RunIdentity
    parent_run: RunIdentity | None = None
    executions: tuple[DockingExecutionOutcome, ...] = ()

    def __post_init__(self) -> None:
        """Validate run lineage and execution membership."""
        if not is_of_type(self.run, RunIdentity):
            raise ValueError("run must be a RunIdentity.")

        if self.parent_run is not None:
            if not is_of_type(self.parent_run, RunIdentity):
                raise ValueError("parent_run must be a RunIdentity or None.")

            if self.parent_run == self.run:
                raise ValueError("A run must not be its own parent.")

        if not is_of_type(self.executions, tuple):
            raise ValueError("executions must be a tuple.")

        if not all(
            map(
                lambda outcome: is_of_type(
                    outcome,
                    (DockingExecutionSuccess, DockingExecutionFailure),
                ),
                self.executions,
            )
        ):
            raise ValueError("Every executions item must be a DockingExecutionOutcome.")

        execution_ids = tuple(
            map(
                lambda outcome: outcome.execution_id,
                self.executions,
            )
        )

        if len(set(execution_ids)) != len(execution_ids):
            raise ValueError("executions must not contain duplicate execution IDs.")

        prior_outcomes: dict[str, DockingExecutionOutcome] = {}
        for outcome in self.executions:
            retry_source_id = outcome.provenance.retry_of_execution_id
            if retry_source_id is not None:
                source = prior_outcomes.get(retry_source_id)
                if source is None:
                    raise ValueError(
                        "A retry source must precede its retry execution in the "
                        "manifest."
                    )

                if not isinstance(source, DockingExecutionFailure):
                    raise ValueError("A retry source must be a failed execution.")

                if source.compound != outcome.compound:
                    raise ValueError(
                        "A retry must preserve its source compound identity."
                    )

                if source.receptor_state != outcome.receptor_state:
                    raise ValueError(
                        "A retry must preserve its source receptor-state identity."
                    )

            prior_outcomes[outcome.execution_id] = outcome
