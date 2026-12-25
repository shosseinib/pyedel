"""Typed test boundaries for documented third-party assertion helpers."""

from __future__ import annotations

from typing import Protocol, cast

import pytest


class _Approx(Protocol):
    """The documented pytest.approx call forms used by this test suite."""

    def __call__(
        self,
        expected: object,
        rel: float | None = None,
        abs: float | None = None,
        nan_ok: bool = False,
    ) -> object: ...


# pytest 8.4 leaves expected and both tolerance parameters unannotated. This
# declaration covers its documented scalar/sequence/mapping assertion API;
# unsupported expected values still receive pytest's own validation errors.
_pytest_approx = cast(_Approx, getattr(pytest, "approx"))


def approx(
    expected: object,
    rel: float | None = None,
    abs: float | None = None,
    nan_ok: bool = False,
) -> object:
    """Delegate to pytest.approx without changing values or tolerances.

    Reference: https://docs.pytest.org/en/stable/reference/reference.html#pytest-approx
    This boundary intentionally exposes only float tolerances. Pytest owns the
    returned comparison object, supported values, defaults and error behavior.
    """
    return _pytest_approx(expected, rel=rel, abs=abs, nan_ok=nan_ok)
