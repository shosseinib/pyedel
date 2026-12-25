"""Intentional façade for constructing supported docking adapters."""

from __future__ import annotations

from functools import partial
from pathlib import Path
from typing import Protocol, TypeVar

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.autodock4_context import AutoDock4JsonResultContextResolver
from pyedel.docking.autodock4_execution import AutoDock4Adapter
from pyedel.docking.autodock4_results import AutoDock4DlgResultLoader
from pyedel.docking.base import DockingAdapter
from pyedel.docking.vina import VinaAdapter
from pyedel.docking.vina_context import VinaJsonResultContextResolver
from pyedel.docking.vina_results import VinaPdbqtResultLoader


__all__ = [
    "DockingAdapterFactory",
    "create_autodock4_adapter",
    "create_docking_adapter",
    "create_vina_adapter",
]


_AdapterT = TypeVar("_AdapterT", covariant=True)


class DockingAdapterFactory(Protocol[_AdapterT]):
    """Callable extension point that constructs one fully wired adapter."""

    def __call__(self) -> _AdapterT:
        """Construct one adapter without imposing engine-specific arguments."""
        ...


def create_docking_adapter(
    factory: DockingAdapterFactory[_AdapterT],
) -> _AdapterT:
    """Construct one future- or current-engine adapter through one façade."""
    if not callable(factory):
        raise ValueError("factory must be callable.")

    adapter = factory()
    if not has_runtime_type(adapter, DockingAdapter):
        raise ValueError("factory must return a DockingAdapter implementation.")

    return adapter


def create_vina_adapter(
    *,
    executable: Path,
    context_root: Path,
    version: str | None = None,
) -> VinaAdapter:
    """Create a fully wired Vina adapter without exposing loader internals.

    Parameters
    ----------
    executable : pathlib.Path
        Path to the external Vina executable.
    context_root : pathlib.Path
        Root used by the JSON result-context resolver.
    version : str or None, optional
        Supplied engine version metadata.

    Returns
    -------
    VinaAdapter
        Adapter configured with the Vina result loader and context resolver.

    Notes
    -----
    Construction does not perform docking or establish the validity of the
    engine installation, input chemistry, or subsequent results.
    See the supported-environments documentation for external prerequisites.
    """
    resolver = VinaJsonResultContextResolver(context_root=context_root)
    loader = VinaPdbqtResultLoader(context_resolver=resolver)
    factory = partial(
        VinaAdapter,
        executable=executable,
        version=version,
        result_loader=loader,
    )
    return create_docking_adapter(factory)


def create_autodock4_adapter(
    *,
    executable: Path,
    context_root: Path,
    version: str | None = None,
) -> AutoDock4Adapter:
    """Create a fully wired AutoDock4 adapter without exposing loader internals.

    Parameters
    ----------
    executable : pathlib.Path
        Path to the external AutoDock4 executable.
    context_root : pathlib.Path
        Root used by the JSON result-context resolver.
    version : str or None, optional
        Supplied engine version metadata.

    Returns
    -------
    AutoDock4Adapter
        Adapter configured with the DLG result loader and context resolver.

    Notes
    -----
    Construction does not run docking or AutoGrid. The caller is responsible
    for the external executables, valid prepared inputs and required maps.
    """
    resolver = AutoDock4JsonResultContextResolver(context_root=context_root)
    loader = AutoDock4DlgResultLoader(context_resolver=resolver)
    factory = partial(
        AutoDock4Adapter,
        executable=executable,
        version=version,
        result_loader=loader,
    )
    return create_docking_adapter(factory)
