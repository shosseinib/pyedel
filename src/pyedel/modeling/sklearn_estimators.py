"""Typed scikit-learn regressor factories for the initial PyEDEL core panel."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from pyedel.modeling._validation import is_of_type
from pyedel.modeling.contracts import Regressor, RegressorFactory
from pyedel.modeling.preprocessing import BlockFeaturePolicy, FittedBlockFeatures

__all__ = [
    "AdaBoostRegressorFactory",
    "BaggingRegressorFactory",
    "DecisionTreeRegressorFactory",
    "ExtraTreesRegressorFactory",
    "GradientBoostingRegressorFactory",
    "RandomForestRegressorFactory",
]


class _TreeConstructor(Protocol):
    def __call__(
        self,
        *,
        random_state: int,
        max_depth: int | None = None,
        min_samples_leaf: int = 1,
    ) -> Regressor: ...


class _ForestConstructor(Protocol):
    def __call__(
        self,
        *,
        n_estimators: int,
        max_depth: int | None,
        min_samples_leaf: int,
        random_state: int,
        n_jobs: int | None,
    ) -> Regressor: ...


class _BaggingConstructor(Protocol):
    def __call__(
        self,
        *,
        estimator: Regressor,
        n_estimators: int,
        max_samples: int | float,
        max_features: int | float,
        bootstrap: bool,
        random_state: int,
        n_jobs: int | None,
    ) -> Regressor: ...


class _AdaBoostConstructor(Protocol):
    def __call__(
        self,
        *,
        estimator: Regressor,
        n_estimators: int,
        learning_rate: float,
        random_state: int,
    ) -> Regressor: ...


class _GradientBoostingConstructor(Protocol):
    def __call__(
        self,
        *,
        n_estimators: int,
        learning_rate: float,
        max_depth: int,
        random_state: int,
    ) -> Regressor: ...


# scikit-learn does not provide complete type stubs. Bind its documented
# constructor call forms at the adapter boundary. The original classes, not
# wrappers, are returned by the factories, preserving cloning and parameters.
_ensemble = import_module("sklearn.ensemble")
_tree = import_module("sklearn.tree")
DecisionTreeRegressor = cast(_TreeConstructor, getattr(_tree, "DecisionTreeRegressor"))
RandomForestRegressor = cast(
    _ForestConstructor, getattr(_ensemble, "RandomForestRegressor")
)
ExtraTreesRegressor = cast(
    _ForestConstructor, getattr(_ensemble, "ExtraTreesRegressor")
)
BaggingRegressor = cast(_BaggingConstructor, getattr(_ensemble, "BaggingRegressor"))
AdaBoostRegressor = cast(_AdaBoostConstructor, getattr(_ensemble, "AdaBoostRegressor"))
GradientBoostingRegressor = cast(
    _GradientBoostingConstructor, getattr(_ensemble, "GradientBoostingRegressor")
)


def _validate_positive_int(field_name: str, value: int) -> None:
    """Validate a positive non-boolean integer hyperparameter."""
    if isinstance(value, bool) or not is_of_type(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _validate_depth(value: int | None) -> None:
    """Validate an optional positive tree depth."""
    if value is not None:
        _validate_positive_int("max_depth", value)


def _validate_positive_float(field_name: str, value: float) -> None:
    """Validate a strictly positive numeric hyperparameter."""
    if isinstance(value, bool) or not is_of_type(value, (int, float)) or value <= 0:
        raise ValueError(f"{field_name} must be positive.")


def _validate_sample_fraction_or_count(
    field_name: str,
    value: int | float,
) -> None:
    """Validate a positive integer count or a fraction in (0, 1]."""
    if isinstance(value, bool) or not is_of_type(value, (int, float)):
        raise ValueError(f"{field_name} must be an int or float.")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{field_name} integer counts must be positive.")
        return
    if not 0 < value <= 1:
        raise ValueError(f"{field_name} fractions must be in (0, 1].")


@dataclass(frozen=True, slots=True, kw_only=True)
class DecisionTreeRegressorFactory:
    """Fresh deterministic decision-tree regressors for a supplied seed."""

    max_depth: int | None = None
    min_samples_leaf: int = 1

    def __post_init__(self) -> None:
        _validate_depth(self.max_depth)
        _validate_positive_int("min_samples_leaf", self.min_samples_leaf)

    @property
    def learner_id(self) -> str:
        return "decision_tree"

    def create(self, *, seed: int) -> Regressor:
        return DecisionTreeRegressor(
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=seed,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class RandomForestRegressorFactory:
    """Fresh random-forest regressors for a supplied seed."""

    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1
    n_jobs: int | None = None

    def __post_init__(self) -> None:
        _validate_positive_int("n_estimators", self.n_estimators)
        _validate_depth(self.max_depth)
        _validate_positive_int("min_samples_leaf", self.min_samples_leaf)

    @property
    def learner_id(self) -> str:
        return "random_forest"

    def create(self, *, seed: int) -> Regressor:
        return RandomForestRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=seed,
            n_jobs=self.n_jobs,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ExtraTreesRegressorFactory:
    """Fresh extremely-randomized-tree regressors for a supplied seed."""

    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1
    n_jobs: int | None = None

    def __post_init__(self) -> None:
        _validate_positive_int("n_estimators", self.n_estimators)
        _validate_depth(self.max_depth)
        _validate_positive_int("min_samples_leaf", self.min_samples_leaf)

    @property
    def learner_id(self) -> str:
        return "extra_trees"

    def create(self, *, seed: int) -> Regressor:
        return ExtraTreesRegressor(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            random_state=seed,
            n_jobs=self.n_jobs,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class BaggingRegressorFactory:
    """Fresh decision-tree bagging regressors for a supplied seed."""

    n_estimators: int = 50
    max_samples: int | float = 1.0
    max_features: int | float = 1.0
    bootstrap: bool = True
    n_jobs: int | None = None

    def __post_init__(self) -> None:
        _validate_positive_int("n_estimators", self.n_estimators)
        _validate_sample_fraction_or_count("max_samples", self.max_samples)
        _validate_sample_fraction_or_count("max_features", self.max_features)
        if not is_of_type(self.bootstrap, bool):
            raise ValueError("bootstrap must be bool.")

    @property
    def learner_id(self) -> str:
        return "bagging"

    def create(self, *, seed: int) -> Regressor:
        return BaggingRegressor(
            estimator=DecisionTreeRegressor(random_state=seed),
            n_estimators=self.n_estimators,
            max_samples=self.max_samples,
            max_features=self.max_features,
            bootstrap=self.bootstrap,
            random_state=seed,
            n_jobs=self.n_jobs,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class AdaBoostRegressorFactory:
    """Fresh AdaBoost regressors with an explicit tree base learner."""

    n_estimators: int = 50
    learning_rate: float = 1.0
    base_max_depth: int = 3

    def __post_init__(self) -> None:
        _validate_positive_int("n_estimators", self.n_estimators)
        _validate_positive_float("learning_rate", self.learning_rate)
        _validate_positive_int("base_max_depth", self.base_max_depth)

    @property
    def learner_id(self) -> str:
        return "adaboost"

    def create(self, *, seed: int) -> Regressor:
        return AdaBoostRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=self.base_max_depth,
                random_state=seed,
            ),
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            random_state=seed,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class GradientBoostingRegressorFactory:
    """Fresh gradient-boosting regressors for a supplied seed."""

    n_estimators: int = 100
    learning_rate: float = 0.1
    max_depth: int = 3

    def __post_init__(self) -> None:
        _validate_positive_int("n_estimators", self.n_estimators)
        _validate_positive_float("learning_rate", self.learning_rate)
        _validate_positive_int("max_depth", self.max_depth)

    @property
    def learner_id(self) -> str:
        return "gradient_boosting"

    def create(self, *, seed: int) -> Regressor:
        return GradientBoostingRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            random_state=seed,
        )


@dataclass(frozen=True, slots=True)
class BlockRegressorFactory:
    """Apply a training-fitted feature policy to a fresh regressor."""

    base: RegressorFactory
    policy: BlockFeaturePolicy | None
    center_target: bool = False
    allowed_warning: str | None = None

    @property
    def learner_id(self) -> str:
        return self.base.learner_id

    def create(self, *, seed: int) -> "BlockRegressor":
        """Create an independent fitted-state boundary for one fold."""
        return BlockRegressor(
            self.base.create(seed=seed),
            self.policy,
            self.center_target,
            self.allowed_warning,
        )


@dataclass(slots=True)
class BlockRegressor:
    """Regressor with fold-local block scaling and optional target centering."""

    estimator: Regressor
    policy: BlockFeaturePolicy | None
    center_target: bool
    allowed_warning: str | None
    warning_messages: tuple[str, ...] = ()
    _features: FittedBlockFeatures | None = None
    _offset: float = 0.0
    _fitted: bool = False

    def _record(self, caught: list[warnings.WarningMessage]) -> None:
        messages = tuple(str(item.message) for item in caught)
        if any(
            self.allowed_warning is None or self.allowed_warning not in message.lower()
            for message in messages
        ):
            raise ValueError(f"Unexpected estimator warnings: {messages}")
        self.warning_messages += messages

    def fit(
        self, x: NDArray[np.float64], y: NDArray[np.float64], /
    ) -> "BlockRegressor":
        """Fit features and estimator using the supplied training rows only."""
        self._features = self.policy.fit(x) if self.policy else None
        self._offset = float(y.mean()) if self.center_target else 0.0
        self.warning_messages = ()
        transformed = self._features.transform(x) if self._features else x
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.estimator.fit(transformed, y - self._offset)
        self._record(caught)
        self._fitted = True
        return self

    def predict(self, x: NDArray[np.float64], /) -> NDArray[np.float64]:
        """Return finite held-out predictions in input order."""
        if not self._fitted:
            raise ValueError("Regressor has not been fitted.")
        transformed = self._features.transform(x) if self._features else x
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            values = (
                np.asarray(self.estimator.predict(transformed)).reshape(-1)
                + self._offset
            )
        self._record(caught)
        if values.shape != (len(x),) or not np.isfinite(values).all():
            raise ValueError("Invalid prediction vector.")
        return values


class _RidgeConstructor(Protocol):
    def __call__(self, *, alpha: float, solver: str) -> Regressor: ...


class _KernelRidgeConstructor(Protocol):
    def __call__(self, *, alpha: float, kernel: str) -> Regressor: ...


class _SVRConstructor(Protocol):
    def __call__(self, *, C: float, epsilon: float, kernel: str) -> Regressor: ...


class _ElasticNetConstructor(Protocol):
    def __call__(
        self,
        *,
        alpha: float,
        l1_ratio: float,
        max_iter: int,
        tol: float,
        selection: str,
    ) -> Regressor: ...


class _PLSConstructor(Protocol):
    def __call__(
        self, *, n_components: int, scale: bool, max_iter: int, tol: float
    ) -> Regressor: ...


class _KNNConstructor(Protocol):
    def __call__(
        self, *, n_neighbors: int, weights: str, algorithm: str, n_jobs: int
    ) -> Regressor: ...


@dataclass(frozen=True, slots=True)
class RidgeRegressorFactory:
    """Ridge regression with the Cholesky solver."""

    alpha: float
    learner_id = "ridge"

    def create(self, *, seed: int) -> Regressor:
        return cast(_RidgeConstructor, import_module("sklearn.linear_model").Ridge)(
            alpha=self.alpha, solver="cholesky"
        )


@dataclass(frozen=True, slots=True)
class KernelRidgeRegressorFactory:
    """Kernel ridge regression using an explicitly supplied Gram matrix."""

    alpha: float
    learner_id = "kernel_ridge"

    def create(self, *, seed: int) -> Regressor:
        return cast(
            _KernelRidgeConstructor, import_module("sklearn.kernel_ridge").KernelRidge
        )(alpha=self.alpha, kernel="precomputed")


@dataclass(frozen=True, slots=True)
class SupportVectorRegressorFactory:
    """Support vector regression on a precomputed kernel."""

    cost: float
    epsilon: float
    learner_id = "support_vector"

    def create(self, *, seed: int) -> Regressor:
        return cast(_SVRConstructor, import_module("sklearn.svm").SVR)(
            C=self.cost, epsilon=self.epsilon, kernel="precomputed"
        )


@dataclass(frozen=True, slots=True)
class ElasticNetRegressorFactory:
    """Elastic Net with deterministic cyclic coordinate updates."""

    alpha: float
    l1_ratio: float
    learner_id = "elastic_net"

    def create(self, *, seed: int) -> Regressor:
        return cast(
            _ElasticNetConstructor, import_module("sklearn.linear_model").ElasticNet
        )(
            alpha=self.alpha,
            l1_ratio=self.l1_ratio,
            max_iter=200000,
            tol=1e-5,
            selection="cyclic",
        )


@dataclass(frozen=True, slots=True)
class PartialLeastSquaresRegressorFactory:
    """PLS regression with scaling controlled by the caller."""

    n_components: int
    learner_id = "partial_least_squares"

    def create(self, *, seed: int) -> Regressor:
        return cast(
            _PLSConstructor, import_module("sklearn.cross_decomposition").PLSRegression
        )(n_components=self.n_components, scale=False, max_iter=500, tol=1e-6)


@dataclass(frozen=True, slots=True)
class NearestNeighborsRegressorFactory:
    """Brute-force nearest-neighbor regression with one backend worker."""

    n_neighbors: int
    weights: str
    learner_id = "nearest_neighbors"

    def create(self, *, seed: int) -> Regressor:
        return cast(
            _KNNConstructor, import_module("sklearn.neighbors").KNeighborsRegressor
        )(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            algorithm="brute",
            n_jobs=1,
        )
