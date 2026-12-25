"""Keep the typed assertion boundary faithful to pytest comparison behavior."""

import math

import pytest

from tools.testing import approx


def test_scalar_default_and_explicit_tolerances() -> None:
    assert 0.1 + 0.2 == approx(0.3)
    assert 1.0 + 1e-8 == approx(1.0)
    assert 1.0 + 1e-8 != approx(1.0, abs=1e-12)
    assert 1.0001 == approx(1.0, rel=1e-3, abs=1e-12)
    assert 2.0 != approx(1.0)


def test_ordered_sequences_and_mappings() -> None:
    assert [0.1 + 0.2, 0.2 + 0.4] == approx([0.3, 0.6])
    assert (0.3, 0.6) == approx((0.1 + 0.2, 0.2 + 0.4))
    assert [0.3, 0.7] != approx([0.3, 0.6])
    assert {"value": 0.1 + 0.2} == approx({"value": 0.3})


def test_nan_option_and_positional_arguments() -> None:
    assert math.nan != approx(math.nan)
    assert math.nan == approx(math.nan, nan_ok=True)
    assert math.nan == approx(math.nan, None, None, True)


def test_unsupported_expected_value_keeps_pytest_error() -> None:
    with pytest.raises(TypeError, match="ordered sequences"):
        approx({1.0, 2.0})
