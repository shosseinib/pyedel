"""Unit tests for the initial scikit-learn regressor factory panel."""

from typing import cast

import numpy as np
import pytest

from pyedel.modeling.contracts import ParameterisedRegressor, RegressorFactory
from pyedel.modeling.sklearn_estimators import (
    AdaBoostRegressorFactory,
    BaggingRegressorFactory,
    DecisionTreeRegressorFactory,
    ExtraTreesRegressorFactory,
    GradientBoostingRegressorFactory,
    RandomForestRegressorFactory,
)


_FACTORIES = (
    DecisionTreeRegressorFactory(max_depth=3),
    RandomForestRegressorFactory(n_estimators=8, max_depth=3, n_jobs=1),
    ExtraTreesRegressorFactory(n_estimators=8, max_depth=3, n_jobs=1),
    BaggingRegressorFactory(n_estimators=8, max_samples=4, n_jobs=1),
    AdaBoostRegressorFactory(n_estimators=8, base_max_depth=2),
    GradientBoostingRegressorFactory(n_estimators=8, max_depth=2),
)


@pytest.mark.parametrize("factory", _FACTORIES)
def test_factory_creates_fresh_fit_predict_regressor(
    factory: RegressorFactory,
) -> None:
    x = np.asarray([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    y = np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    first = factory.create(seed=17)
    second = factory.create(seed=17)

    assert first is not second
    assert first.fit(x, y) is first
    prediction = np.asarray(first.predict(x), dtype=np.float64)
    assert prediction.shape == (4,)
    assert np.isfinite(prediction).all()


def test_random_forest_factory_is_deterministic_for_same_seed() -> None:
    x = np.asarray([[0.0], [1.0], [2.0], [3.0], [4.0]], dtype=np.float64)
    y = np.asarray([0.0, 1.0, 4.0, 9.0, 16.0], dtype=np.float64)
    factory = RandomForestRegressorFactory(n_estimators=12, n_jobs=1)
    first = factory.create(seed=123)
    second = factory.create(seed=123)
    first.fit(x, y)
    second.fit(x, y)

    assert np.array_equal(first.predict(x), second.predict(x))


def test_factory_hyperparameters_fail_closed() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        RandomForestRegressorFactory(n_estimators=0)
    with pytest.raises(ValueError, match="max_samples"):
        BaggingRegressorFactory(max_samples=1.5)


def test_bagging_factory_preserves_backend_identity_and_parameters() -> None:
    factory = BaggingRegressorFactory(n_estimators=8, max_samples=4, n_jobs=1)
    estimator = factory.create(seed=19)
    assert type(estimator).__name__ == "BaggingRegressor"
    params = cast(ParameterisedRegressor, estimator).get_params(deep=False)
    assert params["random_state"] == 19
    assert params["max_samples"] == 4
    assert type(params["estimator"]).__name__ == "DecisionTreeRegressor"
