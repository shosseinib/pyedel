"""Tests for the optional XGBoost and LightGBM regressor factories.

Real-backend tests use the installed ``boosting`` extra. The optional-dependency
failure path is exercised with a simulated missing module so it also runs in an
environment without the extra.
"""

import importlib
import subprocess
import sys
from collections.abc import Iterable
from typing import cast

import numpy as np
import pytest

from pyedel.modeling import (
    LightGBMRegressorFactory,
    OptionalDependencyError,
    ParameterisedRegressor,
    Regressor,
    RegressorFactory,
    XGBoostRegressorFactory,
)
from pyedel.modeling.boosting_estimators import BOOSTING_EXTRA
from tools.testing import approx


FACTORY_INSTANCES = (
    XGBoostRegressorFactory(n_estimators=16, max_depth=2, n_jobs=1),
    LightGBMRegressorFactory(
        n_estimators=16, num_leaves=4, min_child_samples=2, n_jobs=1
    ),
)

_MODULE_BY_LEARNER = {"xgboost": "xgboost", "lightgbm": "lightgbm"}


def _params(estimator: Regressor) -> dict[str, object]:
    """Return constructed parameters through the typed inspection protocol."""
    return dict(cast(ParameterisedRegressor, estimator).get_params())


def _require(learner_id: str) -> None:
    """Skip only when the optional backend is genuinely absent."""
    pytest.importorskip(_MODULE_BY_LEARNER[learner_id])


def _synthetic(
    n_rows: int = 24, n_features: int = 6, seed: int = 5
) -> tuple[np.ndarray, np.ndarray]:
    """Return a small deterministic continuous-response regression fixture."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n_rows, n_features))
    y = 2.0 * x[:, 0] - 1.5 * x[:, 1] + 0.25 * rng.normal(size=n_rows)
    return np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)


@pytest.mark.parametrize("factory", FACTORY_INSTANCES)
def test_factory_satisfies_the_regressor_factory_protocol(
    factory: RegressorFactory,
) -> None:
    assert isinstance(factory.learner_id, str)
    assert factory.learner_id in _MODULE_BY_LEARNER


@pytest.mark.parametrize("factory", FACTORY_INSTANCES)
def test_factory_returns_fresh_instances_per_seed(factory: RegressorFactory) -> None:
    _require(factory.learner_id)
    first = factory.create(seed=11)
    second = factory.create(seed=11)
    third = factory.create(seed=12)

    assert first is not second
    assert type(first).__name__ in {"XGBRegressor", "LGBMRegressor"}
    assert _params(first)["random_state"] == 11
    assert _params(third)["random_state"] == 12


def test_xgboost_parameters_are_propagated() -> None:
    _require("xgboost")
    factory = XGBoostRegressorFactory(
        n_estimators=48,
        learning_rate=0.05,
        max_depth=4,
        min_child_weight=2.5,
        subsample=0.8,
        colsample_bytree=0.6,
        reg_lambda=3.0,
        reg_alpha=0.5,
        n_jobs=1,
    )
    params = _params(factory.create(seed=3))
    assert params["n_estimators"] == 48
    assert params["learning_rate"] == approx(0.05)
    assert params["max_depth"] == 4
    assert params["min_child_weight"] == approx(2.5)
    assert params["subsample"] == approx(0.8)
    assert params["colsample_bytree"] == approx(0.6)
    assert params["reg_lambda"] == approx(3.0)
    assert params["reg_alpha"] == approx(0.5)
    assert params["n_jobs"] == 1
    assert params["tree_method"] == "hist"
    assert params["device"] == "cpu"


def test_lightgbm_parameters_are_propagated() -> None:
    _require("lightgbm")
    factory = LightGBMRegressorFactory(
        n_estimators=48,
        learning_rate=0.05,
        num_leaves=8,
        max_depth=4,
        min_child_samples=6,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_lambda=3.0,
        reg_alpha=0.5,
        n_jobs=1,
    )
    params = _params(factory.create(seed=3))
    assert params["n_estimators"] == 48
    assert params["learning_rate"] == approx(0.05)
    assert params["num_leaves"] == 8
    assert params["max_depth"] == 4
    assert params["min_child_samples"] == 6
    assert params["subsample"] == approx(0.8)
    assert params["subsample_freq"] == 1
    assert params["colsample_bytree"] == approx(0.6)
    assert params["reg_lambda"] == approx(3.0)
    assert params["reg_alpha"] == approx(0.5)
    assert params["deterministic"] is True
    assert params["verbosity"] == -1


def test_lightgbm_omits_an_undefined_max_depth() -> None:
    _require("lightgbm")
    params = _params(LightGBMRegressorFactory().create(seed=1))
    assert params.get("max_depth") in (-1, None)


@pytest.mark.parametrize(
    ("factory_type", "kwargs", "message"),
    [
        (XGBoostRegressorFactory, {"n_estimators": 0}, "positive integer"),
        (XGBoostRegressorFactory, {"max_depth": -1}, "positive integer"),
        (XGBoostRegressorFactory, {"learning_rate": 0.0}, "must be positive"),
        (XGBoostRegressorFactory, {"subsample": 0.0}, "must be in \\(0, 1\\]"),
        (XGBoostRegressorFactory, {"colsample_bytree": 1.5}, "must be in \\(0, 1\\]"),
        (XGBoostRegressorFactory, {"reg_lambda": -1.0}, "must be non-negative"),
        (XGBoostRegressorFactory, {"min_child_weight": -0.5}, "must be non-negative"),
        (XGBoostRegressorFactory, {"n_jobs": 0}, "positive integer"),
        (LightGBMRegressorFactory, {"n_estimators": 0}, "positive integer"),
        (LightGBMRegressorFactory, {"num_leaves": 0}, "between 2 and 131072"),
        (LightGBMRegressorFactory, {"num_leaves": 1}, "between 2 and 131072"),
        (LightGBMRegressorFactory, {"num_leaves": 131073}, "between 2 and 131072"),
        (
            LightGBMRegressorFactory,
            {"subsample": 0.5, "subsample_freq": 0},
            "subsample_freq > 0",
        ),
        (LightGBMRegressorFactory, {"min_child_samples": 0}, "positive integer"),
        (LightGBMRegressorFactory, {"max_depth": 0}, "positive integer"),
        (LightGBMRegressorFactory, {"subsample_freq": -1}, "non-negative integer"),
        (LightGBMRegressorFactory, {"learning_rate": 0.0}, "must be positive"),
        (LightGBMRegressorFactory, {"reg_alpha": -2.0}, "must be non-negative"),
    ],
)
def test_invalid_configuration_fails_closed(
    factory_type: type[XGBoostRegressorFactory] | type[LightGBMRegressorFactory],
    kwargs: dict[str, object],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        factory_type(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("factory", FACTORY_INSTANCES)
def test_fit_predict_produces_finite_predictions(factory: RegressorFactory) -> None:
    _require(factory.learner_id)
    x, y = _synthetic()
    estimator = factory.create(seed=21)
    estimator.fit(x, y)
    prediction = np.asarray(estimator.predict(x), dtype=np.float64)

    assert prediction.shape == (x.shape[0],)
    assert np.isfinite(prediction).all()
    assert prediction.std() > 0.0


@pytest.mark.parametrize("factory", FACTORY_INSTANCES)
def test_same_seed_reproduces_identical_predictions(factory: RegressorFactory) -> None:
    _require(factory.learner_id)
    x, y = _synthetic()
    first = factory.create(seed=99)
    second = factory.create(seed=99)
    first.fit(x, y)
    second.fit(x, y)

    assert np.array_equal(
        np.asarray(first.predict(x), dtype=np.float64),
        np.asarray(second.predict(x), dtype=np.float64),
    )


@pytest.mark.parametrize(
    ("n_features", "expectation"),
    [
        (8, "R-L2 control width"),
        (48, "structural block width"),
        (56, "secondary combined width"),
        (2048, "Morgan fingerprint width"),
        (2096, "primary combined width"),
    ],
)
def test_feature_width_is_not_hard_coded(
    n_features: int,
    expectation: str,
) -> None:
    """The factories accept any planned representation width."""
    assert expectation
    for factory in FACTORY_INSTANCES:
        _require(factory.learner_id)
        rng = np.random.default_rng(n_features)
        x = rng.integers(0, 2, size=(16, n_features)).astype(np.float64)
        y = rng.normal(size=16)
        estimator = factory.create(seed=5)
        estimator.fit(x, y)
        prediction = np.asarray(estimator.predict(x), dtype=np.float64)
        assert prediction.shape == (16,)
        assert np.isfinite(prediction).all()


@pytest.mark.parametrize("factory", FACTORY_INSTANCES)
def test_sparse_input_is_supported(factory: RegressorFactory) -> None:
    sparse = pytest.importorskip("scipy.sparse")
    _require(factory.learner_id)
    rng = np.random.default_rng(7)
    dense = rng.integers(0, 2, size=(20, 12)).astype(np.float64)
    y = rng.normal(size=20)
    estimator = factory.create(seed=13)
    estimator.fit(sparse.csr_matrix(dense), y)
    prediction = np.asarray(
        estimator.predict(sparse.csr_matrix(dense)), dtype=np.float64
    )
    assert prediction.shape == (20,)
    assert np.isfinite(prediction).all()


@pytest.mark.parametrize("module_name", ["xgboost", "lightgbm"])
def test_missing_optional_dependency_raises_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
    module_name: str,
) -> None:
    """Simulate an environment without the optional backend."""
    factory: RegressorFactory = (
        XGBoostRegressorFactory(n_estimators=4)
        if module_name == "xgboost"
        else LightGBMRegressorFactory(n_estimators=4)
    )
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == module_name:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, package)

    monkeypatch.setattr(
        "pyedel.modeling.boosting_estimators.import_module", _fake_import
    )

    with pytest.raises(OptionalDependencyError) as error:
        factory.create(seed=1)
    message = str(error.value)
    assert module_name in message
    assert BOOSTING_EXTRA in message
    assert "pyedel[" in message
    assert error.value.__cause__ is not None


def test_optional_dependency_error_is_an_import_error() -> None:
    assert issubclass(OptionalDependencyError, ImportError)


def test_modeling_package_import_does_not_require_the_optional_backends() -> None:
    """The public modeling API imports without xgboost or lightgbm present.

    Run in a fresh interpreter so the parent module registry is never mutated.
    """
    code = (
        "import sys\n"
        "import pyedel.modeling as modeling\n"
        'assert hasattr(modeling, "XGBoostRegressorFactory")\n'
        'assert hasattr(modeling, "LightGBMRegressorFactory")\n'
        'assert "xgboost" not in sys.modules\n'
        'assert "lightgbm" not in sys.modules\n'
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_missing_transitive_dependency_is_not_reported_as_absent_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A broken backend installation keeps its original ModuleNotFoundError."""
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "xgboost":
            raise ModuleNotFoundError(
                "No module named 'scipy.sparse'", name="scipy.sparse"
            )
        return real_import(name, package)

    monkeypatch.setattr(
        "pyedel.modeling.boosting_estimators.import_module", _fake_import
    )

    with pytest.raises(ModuleNotFoundError) as error:
        XGBoostRegressorFactory(n_estimators=4).create(seed=1)
    assert not isinstance(error.value, OptionalDependencyError)
    assert error.value.name == "scipy.sparse"


def test_internal_import_error_is_not_reclassified(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ImportError raised inside an installed backend propagates unchanged."""
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "lightgbm":
            raise ImportError("cannot load lib_lightgbm.so")
        return real_import(name, package)

    monkeypatch.setattr(
        "pyedel.modeling.boosting_estimators.import_module", _fake_import
    )

    with pytest.raises(ImportError) as error:
        LightGBMRegressorFactory(n_estimators=4).create(seed=1)
    assert not isinstance(error.value, OptionalDependencyError)
    assert "lib_lightgbm" in str(error.value)


def test_real_missing_backend_raises_optional_dependency_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A genuinely absent top-level module is classified as an optional dependency."""
    real_import = importlib.import_module

    def _fake_import(name: str, package: str | None = None) -> object:
        if name == "xgboost":
            raise ModuleNotFoundError("No module named 'xgboost'", name="xgboost")
        return real_import(name, package)

    monkeypatch.setattr(
        "pyedel.modeling.boosting_estimators.import_module", _fake_import
    )

    with pytest.raises(OptionalDependencyError) as error:
        XGBoostRegressorFactory(n_estimators=4).create(seed=1)
    assert "xgboost" in str(error.value)
    assert isinstance(error.value.__cause__, ModuleNotFoundError)


def test_existing_sklearn_factories_still_satisfy_the_same_protocol() -> None:
    from pyedel.modeling import DecisionTreeRegressorFactory, BaggingRegressorFactory

    factories: Iterable[RegressorFactory] = (
        DecisionTreeRegressorFactory(max_depth=2),
        BaggingRegressorFactory(n_estimators=4, n_jobs=1),
    )
    x, y = _synthetic(n_rows=12, n_features=4)
    for factory in factories:
        estimator = factory.create(seed=2)
        estimator.fit(x, y)
        assert np.isfinite(np.asarray(estimator.predict(x), dtype=np.float64)).all()


def test_boosted_factories_work_through_the_oof_evaluation_pipeline() -> None:
    """Both families satisfy the evaluation contract, not just the estimator panel."""
    from pyedel.data.compounds import CompoundIdentity
    from pyedel.features.representations import (
        FOUNDATION8_V1,
        FlattenedFeatureVector,
        LigandFeatureCoordinate,
    )
    from pyedel.modeling import LearnerCandidate, build_oof_predictions
    from pyedel.modeling.contracts import Fold, FoldPlan, RegressionTarget
    from pyedel.modeling.matrices import materialize_modeling_matrix

    def compound(serial: int) -> CompoundIdentity:
        return CompoundIdentity(
            compound_id=f"CMPD_{serial:06d}",
            preferred_name=f"ligand-{serial}",
        )

    serials = tuple(range(1, 9))
    coordinates: tuple[LigandFeatureCoordinate, ...] = (
        LigandFeatureCoordinate(
            schema_id=FOUNDATION8_V1.schema_id,
            term=FOUNDATION8_V1.terms[0],
        ),
    )
    matrix = materialize_modeling_matrix(
        tuple(
            FlattenedFeatureVector(
                compound=compound(serial),
                coordinates=coordinates,
                values=(float(serial),),
            )
            for serial in serials
        )
    )
    target = RegressionTarget(
        target_id="fixture_pki",
        compounds=tuple(compound(serial) for serial in serials),
        values=tuple(float(serial) for serial in serials),
        unit="pKi",
        description="Synthetic continuous-response fixture.",
    )
    folds = (
        Fold(
            fold_id="fold_a",
            training_compounds=tuple(compound(s) for s in serials[2:]),
            validation_compounds=tuple(compound(s) for s in serials[:2]),
        ),
        Fold(
            fold_id="fold_b",
            training_compounds=tuple(compound(s) for s in serials[:2] + serials[4:]),
            validation_compounds=tuple(compound(s) for s in serials[2:4]),
        ),
        Fold(
            fold_id="fold_c",
            training_compounds=tuple(compound(s) for s in serials[:4] + serials[6:]),
            validation_compounds=tuple(compound(s) for s in serials[4:6]),
        ),
        Fold(
            fold_id="fold_d",
            training_compounds=tuple(compound(s) for s in serials[:6]),
            validation_compounds=tuple(compound(s) for s in serials[6:]),
        ),
    )
    candidates = (
        LearnerCandidate(
            candidate_id="xgboost_view",
            matrix=matrix,
            factory=XGBoostRegressorFactory(n_estimators=8, max_depth=2, n_jobs=1),
        ),
        LearnerCandidate(
            candidate_id="lightgbm_view",
            matrix=matrix,
            factory=LightGBMRegressorFactory(
                n_estimators=8, num_leaves=4, min_child_samples=2, n_jobs=1
            ),
        ),
    )
    for candidate in candidates:
        _require(candidate.factory.learner_id)

    result = build_oof_predictions(
        candidates,
        target,
        FoldPlan(plan_id="fixture_oof_plan", folds=folds),
        seed=41,
    )
    assert result.candidate_ids == ("xgboost_view", "lightgbm_view")
    assert result.values.shape == (len(serials), 2)
    assert np.isfinite(result.values).all()


def test_lightgbm_leaf_count_boundaries_are_accepted() -> None:
    """The documented LightGBM range is inclusive at both ends."""
    assert LightGBMRegressorFactory(num_leaves=2).parameters()["num_leaves"] == 2
    assert (
        LightGBMRegressorFactory(num_leaves=131072).parameters()["num_leaves"] == 131072
    )


def test_lightgbm_leaf_count_rejects_bool_and_out_of_range() -> None:
    with pytest.raises(ValueError, match="between 2 and 131072"):
        LightGBMRegressorFactory(num_leaves=1)
    with pytest.raises(ValueError, match="between 2 and 131072"):
        LightGBMRegressorFactory(num_leaves=131073)
    with pytest.raises(ValueError, match="between 2 and 131072"):
        LightGBMRegressorFactory(num_leaves=True)  # type: ignore[arg-type]


def test_lightgbm_row_bagging_requires_a_positive_frequency() -> None:
    with pytest.raises(ValueError, match="subsample_freq > 0"):
        LightGBMRegressorFactory(subsample=0.8, subsample_freq=0)
    # full subsampling stays valid with no frequency, and any positive
    # frequency is accepted together with a subsample below one.
    assert (
        LightGBMRegressorFactory(subsample=1.0, subsample_freq=0).parameters()[
            "subsample_freq"
        ]
        == 0
    )
    assert (
        LightGBMRegressorFactory(subsample=0.8, subsample_freq=1).parameters()[
            "subsample"
        ]
        == 0.8
    )


def test_lightgbm_row_bagging_actually_changes_the_fit() -> None:
    """Guard against silently ineffective subsampling in the real backend."""
    _require("lightgbm")
    rng = np.random.default_rng(0)
    x = rng.normal(size=(60, 5))
    y = rng.normal(size=60)
    baseline = LightGBMRegressorFactory(
        n_estimators=40, num_leaves=4, min_child_samples=2, n_jobs=1
    ).create(seed=7)
    reference = LightGBMRegressorFactory(
        n_estimators=40, num_leaves=4, min_child_samples=2, subsample=1.0, n_jobs=1
    ).create(seed=7)
    bagged = LightGBMRegressorFactory(
        n_estimators=40,
        num_leaves=4,
        min_child_samples=2,
        subsample=0.5,
        subsample_freq=1,
        n_jobs=1,
    ).create(seed=7)
    baseline.fit(x, y)
    reference.fit(x, y)
    bagged.fit(x, y)
    assert np.array_equal(baseline.predict(x), reference.predict(x))
    assert not np.array_equal(baseline.predict(x), bagged.predict(x))
