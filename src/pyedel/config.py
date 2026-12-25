"""Validated runtime configuration contracts."""

import math
from dataclasses import dataclass, field
from pathlib import Path

from pyedel._validation import is_of_type


__all__ = [
    "ExecutionPolicy",
    "ResourceBudget",
    "RuntimeConfig",
    "RuntimePaths",
]


def _validate_absolute_path(field_name: str, value: Path) -> None:
    """Validate an explicit absolute path without filesystem I/O."""
    if not is_of_type(value, Path):
        raise ValueError(f"{field_name} must be a pathlib.Path.")

    if not value.is_absolute():
        raise ValueError(f"{field_name} must be an absolute path.")


def _validate_positive_int(field_name: str, value: int) -> None:
    """Validate a positive integer while rejecting booleans."""
    if isinstance(value, bool) or not is_of_type(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _validate_nonnegative_int(field_name: str, value: int) -> None:
    """Validate a non-negative integer while rejecting booleans."""
    if isinstance(value, bool) or not is_of_type(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimePaths:
    """Explicit filesystem roots used by runtime orchestration."""

    work_root: Path
    output_root: Path
    cache_root: Path | None = None

    def __post_init__(self) -> None:
        """Validate paths without resolving, creating, or probing them."""
        _validate_absolute_path("work_root", self.work_root)
        _validate_absolute_path("output_root", self.output_root)

        if self.cache_root is not None:
            _validate_absolute_path("cache_root", self.cache_root)


@dataclass(frozen=True, slots=True, kw_only=True)
class ResourceBudget:
    """User-controlled concurrency limits for local runtime execution."""

    max_workers: int = 1
    max_external_processes: int = 1
    gpu_slots: int = 0

    def __post_init__(self) -> None:
        """Validate explicit CPU/process/GPU concurrency budgets."""
        _validate_positive_int("max_workers", self.max_workers)
        _validate_positive_int(
            "max_external_processes",
            self.max_external_processes,
        )
        _validate_nonnegative_int("gpu_slots", self.gpu_slots)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionPolicy:
    """Engine-agnostic policy for one external execution boundary."""

    timeout_seconds: float | None = None
    dry_run: bool = False

    def __post_init__(self) -> None:
        """Validate timeout and dry-run semantics."""
        if self.timeout_seconds is not None:
            if (
                isinstance(self.timeout_seconds, bool)
                or not is_of_type(self.timeout_seconds, (int, float))
                or not math.isfinite(self.timeout_seconds)
                or self.timeout_seconds <= 0
            ):
                raise ValueError(
                    "timeout_seconds must be a positive finite number or None."
                )

        if not is_of_type(self.dry_run, bool):
            raise ValueError("dry_run must be a bool.")


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeConfig:
    """Validated engine-agnostic configuration for runtime orchestration."""

    paths: RuntimePaths
    resources: ResourceBudget = field(default_factory=ResourceBudget)
    execution: ExecutionPolicy = field(default_factory=ExecutionPolicy)

    def __post_init__(self) -> None:
        """Validate composed runtime configuration contracts."""
        if not is_of_type(self.paths, RuntimePaths):
            raise ValueError("paths must be a RuntimePaths.")

        if not is_of_type(self.resources, ResourceBudget):
            raise ValueError("resources must be a ResourceBudget.")

        if not is_of_type(self.execution, ExecutionPolicy):
            raise ValueError("execution must be an ExecutionPolicy.")
