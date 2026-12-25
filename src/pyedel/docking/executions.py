"""Docking execution provenance and outcome contracts."""

import math
import re
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum

from pyedel.data.compounds import CompoundIdentity
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.results import DockingResultIdentity
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "AssociatedArtifactDigest",
    "DockingEngineIdentity",
    "DockingExecutionFailure",
    "DockingExecutionOutcome",
    "DockingExecutionProvenance",
    "DockingLoadedResult",
    "DockingExecutionSuccess",
    "DockingFailure",
    "DockingFailureCategory",
    "DockingFailureStage",
    "ExecutionParameter",
    "ExecutionParameterScalar",
    "ExecutionParameterValue",
    "InputArtifactDigest",
    "OutputArtifactDigest",
]


_DOCKING_EXECUTION_ID_PATTERN = re.compile(r"DEXEC_[0-9]{6}")
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


type ExecutionParameterScalar = str | int | float | bool
type ExecutionParameterValue = (
    ExecutionParameterScalar | tuple[ExecutionParameterScalar, ...]
)


class DockingFailureStage(StrEnum):
    """Workflow stage at which a docking execution failed."""

    INPUT_VALIDATION = "input_validation"
    ENGINE_EXECUTION = "engine_execution"
    OUTPUT_PARSING = "output_parsing"
    OUTPUT_VALIDATION = "output_validation"
    UNKNOWN = "unknown"


class DockingFailureCategory(StrEnum):
    """Failure category for an unsuccessful docking execution."""

    INVALID_INPUT = "invalid_input"
    ENGINE_ERROR = "engine_error"
    TIMEOUT = "timeout"
    RESOURCE_EXHAUSTED = "resource_exhausted"
    MISSING_OUTPUT = "missing_output"
    PARSING_ERROR = "parsing_error"
    INVALID_OUTPUT = "invalid_output"
    CANCELLED = "cancelled"
    UNKNOWN = "unknown"


def _clean_text(field_name: str, value: str) -> None:
    """Validate required text without rewriting stored content."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _optional_clean_text(
    field_name: str,
    value: str | None,
) -> None:
    """Validate optional source-faithful text."""
    if value is not None:
        _clean_text(field_name, value)


def _validate_execution_id(
    field_name: str,
    value: str,
) -> None:
    """Validate a stable internal docking-execution identifier."""
    _clean_text(field_name, value)

    if _DOCKING_EXECUTION_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(f"{field_name} must use the form DEXEC_<six_digit_serial>.")

    if value.endswith("_000000"):
        raise ValueError(f"{field_name} serial must be between 000001 and 999999.")


def _validate_parameter_scalar(
    field_name: str,
    value: ExecutionParameterScalar,
) -> None:
    """Validate one immutable scalar execution-parameter value."""
    if isinstance(value, bool):
        return

    if isinstance(value, int):
        return

    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_name} float values must be finite.")
        return

    if has_runtime_type(value, str):
        return

    raise ValueError(f"{field_name} must contain only str, int, float, or bool values.")


def _validate_parameter_value(
    value: ExecutionParameterValue,
) -> None:
    """Validate a scalar or immutable tuple execution parameter."""
    if isinstance(value, tuple):
        tuple(
            map(
                lambda item: _validate_parameter_scalar(
                    "parameter tuple",
                    item,
                ),
                value,
            )
        )
        return

    _validate_parameter_scalar(
        "parameter value",
        value,
    )


def _validate_aware_datetime(
    field_name: str,
    value: datetime | None,
) -> None:
    """Validate an optional timezone-aware timestamp."""
    if value is None:
        return

    if not has_runtime_type(value, datetime):
        raise ValueError(f"{field_name} must be a datetime or None.")

    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingEngineIdentity:
    """Source-faithful identity of a docking engine installation."""

    name: str
    version: str | None = None

    def __post_init__(self) -> None:
        """Validate engine name and optional version."""
        _clean_text("name", self.name)
        _optional_clean_text("version", self.version)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionParameter:
    """One explicit docking execution parameter and its immutable value."""

    name: str
    value: ExecutionParameterValue

    def __post_init__(self) -> None:
        """Validate parameter name and value."""
        _clean_text("name", self.name)
        _validate_parameter_value(self.value)


def _validate_artifact_digest(
    *,
    role: str,
    sha256: str,
) -> None:
    """Validate one role-qualified SHA-256 artifact identity."""
    _clean_text("role", role)
    _clean_text("sha256", sha256)

    if _SHA256_PATTERN.fullmatch(sha256) is None:
        raise ValueError("sha256 must contain exactly 64 hexadecimal characters.")


@dataclass(frozen=True, slots=True, kw_only=True)
class InputArtifactDigest:
    """SHA-256 identity of one artifact consumed by the docking engine."""

    role: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate engine-input artifact identity."""
        _validate_artifact_digest(
            role=self.role,
            sha256=self.sha256,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputArtifactDigest:
    """SHA-256 identity of one artifact produced directly by the engine."""

    role: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate engine-output artifact identity."""
        _validate_artifact_digest(
            role=self.role,
            sha256=self.sha256,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class AssociatedArtifactDigest:
    """SHA-256 identity of one non-engine artifact associated with a run."""

    role: str
    sha256: str

    def __post_init__(self) -> None:
        """Validate associated-artifact identity."""
        _validate_artifact_digest(
            role=self.role,
            sha256=self.sha256,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingExecutionProvenance:
    """Reproducibility metadata for one docking execution attempt."""

    engine: DockingEngineIdentity
    parameters: tuple[ExecutionParameter, ...] = ()
    input_artifacts: tuple[InputArtifactDigest, ...] = ()
    output_artifacts: tuple[OutputArtifactDigest, ...] = ()
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = ()
    started_at: datetime | None = None
    finished_at: datetime | None = None
    exit_code: int | None = None
    retry_of_execution_id: str | None = None

    def __post_init__(self) -> None:
        """Validate provenance without inferring missing execution facts."""
        if not has_runtime_type(
            self.engine,
            DockingEngineIdentity,
        ):
            raise ValueError("engine must be a DockingEngineIdentity.")

        if not has_runtime_type(self.parameters, tuple):
            raise ValueError("parameters must be a tuple.")

        if not all(
            map(
                lambda parameter: has_runtime_type(
                    parameter,
                    ExecutionParameter,
                ),
                self.parameters,
            )
        ):
            raise ValueError("Every parameters item must be an ExecutionParameter.")

        parameter_names = tuple(
            map(
                lambda parameter: parameter.name.casefold(),
                self.parameters,
            )
        )

        if len(set(parameter_names)) != len(parameter_names):
            raise ValueError("parameters must not contain duplicate names.")

        if not has_runtime_type(self.input_artifacts, tuple):
            raise ValueError("input_artifacts must be a tuple.")

        if not all(
            map(
                lambda artifact: has_runtime_type(
                    artifact,
                    InputArtifactDigest,
                ),
                self.input_artifacts,
            )
        ):
            raise ValueError(
                "Every input_artifacts item must be an InputArtifactDigest."
            )

        artifact_keys = tuple(
            map(
                lambda artifact: (
                    artifact.role.casefold(),
                    artifact.sha256.casefold(),
                ),
                self.input_artifacts,
            )
        )

        if len(set(artifact_keys)) != len(artifact_keys):
            raise ValueError("input_artifacts must not contain exact duplicates.")

        if not has_runtime_type(self.output_artifacts, tuple):
            raise ValueError("output_artifacts must be a tuple.")

        if not all(
            map(
                lambda artifact: has_runtime_type(
                    artifact,
                    OutputArtifactDigest,
                ),
                self.output_artifacts,
            )
        ):
            raise ValueError(
                "Every output_artifacts item must be an OutputArtifactDigest."
            )

        output_artifact_keys = tuple(
            map(
                lambda artifact: (
                    artifact.role.casefold(),
                    artifact.sha256.casefold(),
                ),
                self.output_artifacts,
            )
        )

        if len(set(output_artifact_keys)) != len(output_artifact_keys):
            raise ValueError("output_artifacts must not contain exact duplicates.")

        if not has_runtime_type(self.associated_artifacts, tuple):
            raise ValueError("associated_artifacts must be a tuple.")

        if not all(
            map(
                lambda artifact: has_runtime_type(
                    artifact,
                    AssociatedArtifactDigest,
                ),
                self.associated_artifacts,
            )
        ):
            raise ValueError(
                "Every associated_artifacts item must be an AssociatedArtifactDigest."
            )

        associated_artifact_keys = tuple(
            map(
                lambda artifact: (
                    artifact.role.casefold(),
                    artifact.sha256.casefold(),
                ),
                self.associated_artifacts,
            )
        )

        if len(set(associated_artifact_keys)) != len(associated_artifact_keys):
            raise ValueError("associated_artifacts must not contain exact duplicates.")

        classified_artifact_sets = (
            ("input", set(artifact_keys)),
            ("output", set(output_artifact_keys)),
            ("associated", set(associated_artifact_keys)),
        )
        overlapping_pairs = tuple(
            (left_name, right_name)
            for left_index, (left_name, left_keys) in enumerate(
                classified_artifact_sets
            )
            for right_name, right_keys in classified_artifact_sets[left_index + 1 :]
            if left_keys & right_keys
        )
        if overlapping_pairs:
            raise ValueError(
                "An artifact must not be classified in more than one "
                "execution-artifact category."
            )

        _validate_aware_datetime(
            "started_at",
            self.started_at,
        )
        _validate_aware_datetime(
            "finished_at",
            self.finished_at,
        )

        if (
            self.started_at is not None
            and self.finished_at is not None
            and self.finished_at < self.started_at
        ):
            raise ValueError("finished_at must not precede started_at.")

        if self.exit_code is not None and (
            isinstance(self.exit_code, bool)
            or not has_runtime_type(self.exit_code, int)
        ):
            raise ValueError("exit_code must be an integer or None.")

        if self.retry_of_execution_id is not None:
            _validate_execution_id(
                "retry_of_execution_id",
                self.retry_of_execution_id,
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingFailure:
    """Failure information without fabricated scientific output."""

    stage: DockingFailureStage
    category: DockingFailureCategory
    message: str | None = None
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate failure stage, category, and diagnostic context."""
        if not has_runtime_type(
            self.stage,
            DockingFailureStage,
        ):
            raise ValueError("stage must be a DockingFailureStage.")

        if not has_runtime_type(
            self.category,
            DockingFailureCategory,
        ):
            raise ValueError("category must be a DockingFailureCategory.")

        _optional_clean_text(
            "message",
            self.message,
        )

        if not has_runtime_type(self.diagnostics, tuple):
            raise ValueError("diagnostics must be a tuple.")

        if not all(
            map(
                lambda diagnostic: (
                    has_runtime_type(
                        diagnostic,
                        str,
                    )
                    and bool(diagnostic)
                    and diagnostic == diagnostic.strip()
                ),
                self.diagnostics,
            )
        ):
            raise ValueError(
                "Every diagnostic must be a non-empty string "
                "without surrounding whitespace."
            )

        if len(set(self.diagnostics)) != len(self.diagnostics):
            raise ValueError("diagnostics must not contain exact duplicates.")


def _validate_execution_context(
    execution_id: str,
    compound: CompoundIdentity,
    receptor_state: ReceptorStateIdentity,
    provenance: DockingExecutionProvenance,
) -> None:
    """Validate fields shared by successful and failed executions."""
    _validate_execution_id(
        "execution_id",
        execution_id,
    )

    if not has_runtime_type(
        compound,
        CompoundIdentity,
    ):
        raise ValueError("compound must be a CompoundIdentity.")

    if not has_runtime_type(
        receptor_state,
        ReceptorStateIdentity,
    ):
        raise ValueError("receptor_state must be a ReceptorStateIdentity.")

    if not has_runtime_type(
        provenance,
        DockingExecutionProvenance,
    ):
        raise ValueError("provenance must be a DockingExecutionProvenance.")

    if provenance.retry_of_execution_id == execution_id:
        raise ValueError("An execution must not retry itself.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingLoadedResult:
    """One loaded docking result plus non-engine associated artifacts."""

    result: DockingResultIdentity
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = ()

    def __post_init__(self) -> None:
        """Validate result payload and immutable associated-artifact provenance."""
        if not has_runtime_type(self.result, DockingResultIdentity):
            raise ValueError("result must be a DockingResultIdentity.")

        if not has_runtime_type(self.associated_artifacts, tuple):
            raise ValueError("associated_artifacts must be a tuple.")

        if not all(
            map(
                lambda artifact: has_runtime_type(
                    artifact,
                    AssociatedArtifactDigest,
                ),
                self.associated_artifacts,
            )
        ):
            raise ValueError(
                "Every associated_artifacts item must be an AssociatedArtifactDigest."
            )

        artifact_keys = tuple(
            map(
                lambda artifact: (
                    artifact.role.casefold(),
                    artifact.sha256.casefold(),
                ),
                self.associated_artifacts,
            )
        )
        if len(set(artifact_keys)) != len(artifact_keys):
            raise ValueError("associated_artifacts must not contain exact duplicates.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingExecutionSuccess:
    """One successful docking execution with explicit provenance."""

    execution_id: str
    compound: CompoundIdentity = field(compare=False)
    receptor_state: ReceptorStateIdentity = field(compare=False)
    provenance: DockingExecutionProvenance = field(compare=False)
    result: DockingResultIdentity = field(compare=False)

    def __post_init__(self) -> None:
        """Validate successful execution context and scientific result."""
        _validate_execution_context(
            self.execution_id,
            self.compound,
            self.receptor_state,
            self.provenance,
        )

        if not has_runtime_type(
            self.result,
            DockingResultIdentity,
        ):
            raise ValueError("result must be a DockingResultIdentity.")

        if self.result.compound != self.compound:
            raise ValueError("result must reference the execution compound.")

        if self.result.receptor_state != self.receptor_state:
            raise ValueError("result must reference the execution receptor_state.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingExecutionFailure:
    """One failed docking execution with explicit provenance."""

    execution_id: str
    compound: CompoundIdentity = field(compare=False)
    receptor_state: ReceptorStateIdentity = field(compare=False)
    provenance: DockingExecutionProvenance = field(compare=False)
    failure: DockingFailure = field(compare=False)

    def __post_init__(self) -> None:
        """Validate failed execution context and failure information."""
        _validate_execution_context(
            self.execution_id,
            self.compound,
            self.receptor_state,
            self.provenance,
        )

        if not has_runtime_type(
            self.failure,
            DockingFailure,
        ):
            raise ValueError("failure must be a DockingFailure.")


type DockingExecutionOutcome = DockingExecutionSuccess | DockingExecutionFailure
