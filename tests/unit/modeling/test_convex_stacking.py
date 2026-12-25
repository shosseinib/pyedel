"""Contract checks for the two regularized MAE stacking procedures."""

import numpy as np
import pytest

from pyedel.data import CompoundIdentity
from pyedel.modeling import (
    EmpiricalMidrankTransform,
    OutOfFoldPredictionMatrix,
    RegressionTarget,
    fit_regularized_mae_stacking,
    fit_scalar_gated_mae_stacking,
)


def test_weight_receipts_and_prediction_axes() -> None:
    parents = tuple(
        CompoundIdentity(compound_id=f"CMPD_{i:06d}", preferred_name=str(i))
        for i in range(1, 5)
    )
    predictions = OutOfFoldPredictionMatrix(
        compounds=parents,
        candidate_ids=("first", "second"),
        values=np.array([[1.0, 3.0], [1.0, 3.0], [2.0, 4.0], [2.0, 4.0]]),
        fold_plan_id="training",
    )
    target = RegressionTarget(
        target_id="test",
        compounds=parents,
        values=(1.0, 1.0, 4.0, 4.0),
        unit="pKi",
        description="Training fixture",
    )
    descriptor = RegressionTarget(
        target_id="gate",
        compounds=parents,
        values=(0.0, 0.0, 1.0, 1.0),
        unit="dimensionless",
        description="Training descriptor",
    )
    static = fit_regularized_mae_stacking(predictions, target, regularization=0.1)
    gated = fit_scalar_gated_mae_stacking(
        predictions, target, descriptor, regularization=0.1
    )
    assert np.allclose(static.solution.weights, [0.5, 0.5], rtol=0, atol=1e-10)
    assert np.allclose(
        gated.weights_at((-1.0, 2.0)).sum(axis=1), 1.0, rtol=0, atol=1e-10
    )
    assert (
        static.predict(predictions).compounds
        == gated.predict(predictions, descriptor).compounds
        == parents
    )
    assert -1e-8 <= static.solution.gap <= 1e-7
    assert -1e-8 <= gated.solution.gap <= 1e-7
    with pytest.raises(ValueError, match="WRITEABLE"):
        gated.solution.weights.setflags(write=True)
    shuffled = OutOfFoldPredictionMatrix(
        compounds=parents[::-1],
        candidate_ids=predictions.candidate_ids,
        values=predictions.values[::-1],
        fold_plan_id="training",
    )
    with pytest.raises(ValueError, match="target compound order"):
        fit_regularized_mae_stacking(shuffled, target, regularization=0.1)
    with pytest.raises(ValueError, match="gate compound order"):
        gated.predict(shuffled, descriptor)


def test_midrank_handles_ties_and_constant_reference() -> None:
    gate = EmpiricalMidrankTransform.fit((2.0, 1.0, 2.0, 3.0))
    assert np.array_equal(gate.transform((0.0, 2.0, 4.0)), [0.0, 0.5, 1.0])
    constant = EmpiricalMidrankTransform.fit((2.0, 2.0))
    assert np.array_equal(constant.transform((0.0, 4.0)), [0.5, 0.5])
