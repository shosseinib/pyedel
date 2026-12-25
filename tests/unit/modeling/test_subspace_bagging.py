"""Paired random draws, block integrity and deterministic regression."""

import numpy as np
import pytest
from pyedel.modeling.subspace_bagging import (
    SubspaceBaggingRegressor,
    SubspaceLayout,
    SubspaceSpec,
    member_draw,
)

LAYOUT = SubspaceLayout((0, 1), ((2, 3), (4, 5), (6, 7)), 8)
SPEC = SubspaceSpec(2, 10)


def test_paired_draws() -> None:
    for i in range(10):
        a = member_draw(
            layout=LAYOUT, spec=SPEC, mode="receptor", n_rows=20, seed=17, member=i
        )
        b = member_draw(
            layout=LAYOUT, spec=SPEC, mode="column", n_rows=20, seed=17, member=i
        )
        np.testing.assert_array_equal(a.rows, b.rows)
        assert a.tree_seed == b.tree_seed
        assert len(a.columns) == len(b.columns) == 6
        assert len(a.rows) == 16
        assert {0, 1} <= set(a.columns) and {0, 1} <= set(b.columns)
        assert all(
            not set(block).intersection(a.columns) or set(block) <= set(a.columns)
            for block in LAYOUT.blocks
        )
        assert len(set(a.columns)) == len(set(b.columns)) == 6


def test_full_domain_modes_equivalent() -> None:
    spec = SubspaceSpec(3, 5)
    a = member_draw(
        layout=LAYOUT, spec=spec, mode="receptor", n_rows=12, seed=5, member=0
    )
    b = member_draw(
        layout=LAYOUT, spec=spec, mode="column", n_rows=12, seed=5, member=0
    )
    np.testing.assert_array_equal(a.columns, b.columns)


def test_repeatability_and_prediction() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 8))
    y = x[:, 2] + x[:, 0]
    a = SubspaceBaggingRegressor(layout=LAYOUT, spec=SPEC, mode="receptor", seed=19)
    with pytest.raises(ValueError, match="not fitted"):
        a.predict(x)
    a.fit(x, y)
    first = a.predict(x)
    second = a.fit(x, y).predict(x)
    np.testing.assert_array_equal(first, second)
    assert first.shape == (20,) and np.isfinite(first).all()
    with pytest.raises(ValueError, match="prediction matrix"):
        a.predict(x[:, :-1])


def test_invalid_layout_and_sampling() -> None:
    with pytest.raises(ValueError):
        SubspaceLayout((0, 1), ((2, 3), (3, 4)), 5)
    with pytest.raises(ValueError):
        SubspaceLayout((0,), ((1, 2), (3,)), 4)
    with pytest.raises(ValueError):
        SubspaceSpec(0, 10)
    with pytest.raises(ValueError):
        member_draw(
            layout=LAYOUT,
            spec=SubspaceSpec(4, 10),
            mode="receptor",
            n_rows=20,
            seed=1,
            member=0,
        )


def test_full_domain_predictions_identical() -> None:
    x = np.random.default_rng(6).normal(size=(20, 8))
    y = x[:, 0] + x[:, 7]
    spec = SubspaceSpec(3, 10)
    a = SubspaceBaggingRegressor(layout=LAYOUT, spec=spec, mode="receptor", seed=3).fit(
        x, y
    )
    b = SubspaceBaggingRegressor(layout=LAYOUT, spec=spec, mode="column", seed=3).fit(
        x, y
    )
    np.testing.assert_array_equal(a.predict(x), b.predict(x))
