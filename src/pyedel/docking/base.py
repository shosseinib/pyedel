"""Docking-engine adapter boundary and execution request contracts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypeVar, runtime_checkable

from pyedel.config import RuntimeConfig
from pyedel.data.compounds import CompoundIdentity
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionOutcome,
)
from pyedel.receptors.states import ReceptorStateIdentity


_EngineParametersT_contra = TypeVar("_EngineParametersT_contra", contravariant=True)


__all__ = [
    "DockingAdapter",
    "DockingExecutionRequest",
    "DockingInputArtifact",
]


def _clean_text(field_name: str, value: str) -> None:
    """Validate required text without rewriting stored content."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _validate_absolute_path(field_name: str, value: Path) -> None:
    """Validate an explicit absolute path without filesystem I/O."""
    if not has_runtime_type(value, Path):
        raise ValueError(f"{field_name} must be a pathlib.Path.")

    if not value.is_absolute():
        raise ValueError(f"{field_name} must be an absolute path.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingInputArtifact:
    """One role-labelled input path supplied to a docking engine."""

    role: str
    path: Path

    def __post_init__(self) -> None:
        """Validate the input role and path without probing the filesystem."""
        _clean_text("role", self.role)
        _validate_absolute_path("path", self.path)


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingExecutionRequest:
    """Scientific context and explicit inputs for one docking execution."""

    compound: CompoundIdentity
    receptor_state: ReceptorStateIdentity
    inputs: tuple[DockingInputArtifact, ...]

    def __post_init__(self) -> None:
        """Validate scientific context and immutable engine inputs."""
        if not has_runtime_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")

        if not has_runtime_type(
            self.receptor_state,
            ReceptorStateIdentity,
        ):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")

        if not has_runtime_type(self.inputs, tuple):
            raise ValueError("inputs must be a tuple.")

        if not self.inputs:
            raise ValueError("inputs must not be empty.")

        if not all(
            map(
                lambda item: has_runtime_type(item, DockingInputArtifact),
                self.inputs,
            )
        ):
            raise ValueError("Every inputs item must be a DockingInputArtifact.")

        input_keys = tuple(
            map(
                lambda item: (item.role.casefold(), item.path),
                self.inputs,
            )
        )

        if len(set(input_keys)) != len(input_keys):
            raise ValueError("inputs must not contain exact role/path duplicates.")


@runtime_checkable
class DockingAdapter(Protocol[_EngineParametersT_contra]):
    """Effect boundary implemented by docking-engine adapters."""

    @property
    def engine(self) -> DockingEngineIdentity:
        """Return the source-faithful identity of the docking engine."""
        ...

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _EngineParametersT_contra,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        """Execute one typed engine request and return an explicit outcome."""
        ...
