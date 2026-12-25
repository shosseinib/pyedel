"""Unit tests for validated runtime configuration contracts."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import cast

import pytest

from pyedel.config import (
    ExecutionPolicy,
    ResourceBudget,
    RuntimeConfig,
    RuntimePaths,
)


def _paths(tmp_path: Path) -> RuntimePaths:
    return RuntimePaths(
        work_root=tmp_path / "work",
        output_root=tmp_path / "output",
        cache_root=tmp_path / "cache",
    )


def test_runtime_paths_preserve_explicit_absolute_paths(
    tmp_path: Path,
) -> None:
    paths = _paths(tmp_path)

    assert paths.work_root == tmp_path / "work"
    assert paths.output_root == tmp_path / "output"
    assert paths.cache_root == tmp_path / "cache"


def test_runtime_paths_allow_no_cache_root(tmp_path: Path) -> None:
    paths = RuntimePaths(
        work_root=tmp_path / "work",
        output_root=tmp_path / "output",
    )

    assert paths.cache_root is None


def test_runtime_paths_do_not_create_directories(tmp_path: Path) -> None:
    work_root = tmp_path / "not-created-work"
    output_root = tmp_path / "not-created-output"
    cache_root = tmp_path / "not-created-cache"

    RuntimePaths(
        work_root=work_root,
        output_root=output_root,
        cache_root=cache_root,
    )

    assert not work_root.exists()
    assert not output_root.exists()
    assert not cache_root.exists()


@pytest.mark.parametrize(
    "field_name",
    ["work_root", "output_root", "cache_root"],
)
def test_runtime_paths_reject_relative_paths(
    tmp_path: Path,
    field_name: str,
) -> None:
    values: dict[str, Path | None] = {
        "work_root": tmp_path / "work",
        "output_root": tmp_path / "output",
        "cache_root": tmp_path / "cache",
    }
    values[field_name] = Path("relative/path")

    with pytest.raises(ValueError):
        RuntimePaths(
            work_root=cast(Path, values["work_root"]),
            output_root=cast(Path, values["output_root"]),
            cache_root=values["cache_root"],
        )


@pytest.mark.parametrize(
    "field_name",
    ["work_root", "output_root", "cache_root"],
)
def test_runtime_paths_reject_string_paths(
    tmp_path: Path,
    field_name: str,
) -> None:
    values: dict[str, object] = {
        "work_root": tmp_path / "work",
        "output_root": tmp_path / "output",
        "cache_root": tmp_path / "cache",
    }
    values[field_name] = "/tmp/not-a-path-object"

    with pytest.raises(ValueError):
        RuntimePaths(
            work_root=cast(Path, values["work_root"]),
            output_root=cast(Path, values["output_root"]),
            cache_root=cast(Path | None, values["cache_root"]),
        )


def test_resource_budget_defaults_are_conservative() -> None:
    budget = ResourceBudget()

    assert budget.max_workers == 1
    assert budget.max_external_processes == 1
    assert budget.gpu_slots == 0


def test_resource_budget_preserves_explicit_limits() -> None:
    budget = ResourceBudget(
        max_workers=8,
        max_external_processes=4,
        gpu_slots=2,
    )

    assert budget.max_workers == 8
    assert budget.max_external_processes == 4
    assert budget.gpu_slots == 2


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("max_workers", 0),
        ("max_workers", -1),
        ("max_workers", True),
        ("max_external_processes", 0),
        ("max_external_processes", -1),
        ("max_external_processes", False),
        ("gpu_slots", -1),
        ("gpu_slots", True),
    ],
)
def test_resource_budget_rejects_invalid_limits(
    field_name: str,
    value: int,
) -> None:
    values = {
        "max_workers": 2,
        "max_external_processes": 2,
        "gpu_slots": 1,
    }
    values[field_name] = value

    with pytest.raises(ValueError):
        ResourceBudget(**values)


def test_execution_policy_defaults_are_non_effectful() -> None:
    policy = ExecutionPolicy()

    assert policy.timeout_seconds is None
    assert policy.dry_run is False


def test_execution_policy_accepts_positive_timeout_and_dry_run() -> None:
    policy = ExecutionPolicy(
        timeout_seconds=120.5,
        dry_run=True,
    )

    assert policy.timeout_seconds == 120.5
    assert policy.dry_run is True


@pytest.mark.parametrize(
    "timeout_seconds",
    [0, -1, float("nan"), float("inf"), True, "120"],
)
def test_execution_policy_rejects_invalid_timeout(
    timeout_seconds: object,
) -> None:
    with pytest.raises(ValueError):
        ExecutionPolicy(
            timeout_seconds=cast(float, timeout_seconds),
        )


def test_execution_policy_rejects_non_boolean_dry_run() -> None:
    with pytest.raises(ValueError):
        ExecutionPolicy(dry_run=cast(bool, 1))


def test_runtime_config_composes_validated_contracts(
    tmp_path: Path,
) -> None:
    paths = _paths(tmp_path)
    resources = ResourceBudget(
        max_workers=6,
        max_external_processes=3,
        gpu_slots=1,
    )
    execution = ExecutionPolicy(
        timeout_seconds=300,
        dry_run=True,
    )

    config = RuntimeConfig(
        paths=paths,
        resources=resources,
        execution=execution,
    )

    assert config.paths is paths
    assert config.resources is resources
    assert config.execution is execution


def test_runtime_config_supplies_conservative_defaults(
    tmp_path: Path,
) -> None:
    config = RuntimeConfig(paths=_paths(tmp_path))

    assert config.resources == ResourceBudget()
    assert config.execution == ExecutionPolicy()


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    [
        ("paths", object()),
        ("resources", object()),
        ("execution", object()),
    ],
)
def test_runtime_config_rejects_wrong_contract_types(
    tmp_path: Path,
    field_name: str,
    invalid_value: object,
) -> None:
    values: dict[str, object] = {
        "paths": _paths(tmp_path),
        "resources": ResourceBudget(),
        "execution": ExecutionPolicy(),
    }
    values[field_name] = invalid_value

    with pytest.raises(ValueError):
        RuntimeConfig(
            paths=cast(RuntimePaths, values["paths"]),
            resources=cast(ResourceBudget, values["resources"]),
            execution=cast(ExecutionPolicy, values["execution"]),
        )


def test_runtime_configuration_is_immutable(tmp_path: Path) -> None:
    config = RuntimeConfig(paths=_paths(tmp_path))

    with pytest.raises(FrozenInstanceError):
        config.resources = ResourceBudget(max_workers=2)  # type: ignore[misc]
