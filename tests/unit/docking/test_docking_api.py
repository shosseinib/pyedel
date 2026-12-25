"""Unit tests for the intentional docking adapter façade."""

from pathlib import Path

import pytest

from pyedel.config import RuntimeConfig
from pyedel.docking import (
    AutoDock4Adapter,
    DockingAdapterFactory,
    DockingEngineIdentity,
    DockingExecutionRequest,
    VinaAdapter,
    create_autodock4_adapter,
    create_docking_adapter,
    create_vina_adapter,
)
from pyedel.docking.executions import DockingExecutionOutcome


class _FutureAdapter:
    """Minimal future-engine fixture satisfying the extension protocol."""

    @property
    def engine(self) -> DockingEngineIdentity:
        return DockingEngineIdentity(name="FutureDock", version="1.0")

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: object,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        raise NotImplementedError


class _FutureFactory:
    """Fixture showing that the façade does not encode engine-specific inputs."""

    def __call__(self) -> _FutureAdapter:
        return _FutureAdapter()


def test_generic_factory_supports_future_engine_without_facade_changes() -> None:
    factory: DockingAdapterFactory[_FutureAdapter] = _FutureFactory()

    adapter = create_docking_adapter(factory)

    assert isinstance(adapter, _FutureAdapter)
    assert adapter.engine.name == "FutureDock"


def test_generic_factory_rejects_non_adapter_result() -> None:
    with pytest.raises(ValueError, match="DockingAdapter"):
        create_docking_adapter(lambda: object())


def test_vina_factory_builds_fully_wired_adapter_without_filesystem_probe() -> None:
    adapter = create_vina_adapter(
        executable=Path("/not/required/to/exist/vina"),
        context_root=Path("/not/required/to/exist/context"),
        version="1.2.7",
    )

    assert isinstance(adapter, VinaAdapter)
    assert adapter.engine == DockingEngineIdentity(
        name="AutoDock Vina",
        version="1.2.7",
    )


def test_autodock4_factory_builds_adapter_without_filesystem_probe() -> None:
    adapter = create_autodock4_adapter(
        executable=Path("/not/required/to/exist/autodock4"),
        context_root=Path("/not/required/to/exist/context"),
        version="4.2.6",
    )

    assert isinstance(adapter, AutoDock4Adapter)
    assert adapter.engine == DockingEngineIdentity(
        name="AutoDock4",
        version="4.2.6",
    )


def test_current_engine_helpers_require_absolute_paths() -> None:
    with pytest.raises(ValueError, match="absolute"):
        create_vina_adapter(
            executable=Path("vina"),
            context_root=Path("/context"),
        )

    with pytest.raises(ValueError, match="absolute"):
        create_autodock4_adapter(
            executable=Path("/autodock4"),
            context_root=Path("context"),
        )
