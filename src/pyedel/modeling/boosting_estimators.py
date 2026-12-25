"""Optional-dependency boosted-tree regressor factories (XGBoost, LightGBM).

The two factories mirror the scikit-learn factory panel in
:mod:`pyedel.modeling.sklearn_estimators`: an immutable, validated configuration
object builds one fresh unfitted estimator per explicit random seed. Neither
external package is imported at module import time, so the base PyEDEL
installation stays usable without the ``boosting`` extra.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType, ModuleType
from typing import cast

from pyedel.modeling._validation import is_of_type
from pyedel.modeling.contracts import ParameterisedRegressor, Regressor as Regressor


__all__ = [
    "LightGBMRegressorFactory",
    "OptionalDependencyError",
    "XGBoostRegressorFactory",
]


#: Extra that installs both optional gradient-boosting backends.
BOOSTING_EXTRA = "boosting"

#: Thread count meaning "let the backend use its own default".
_DEFAULT_THREADS: None = None


class OptionalDependencyError(ImportError):
    """A requested algorithm family is not installed in this environment."""


def _validate_positive_int(field_name: str, value: int) -> None:
    """Validate a positive non-boolean integer hyperparameter."""
    if isinstance(value, bool) or not is_of_type(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _validate_non_negative_float(field_name: str, value: float) -> None:
    """Validate a finite non-negative numeric hyperparameter."""
    if isinstance(value, bool) or not is_of_type(value, (int, float)):
        raise ValueError(f"{field_name} must be a number.")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{field_name} must be finite.")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative.")


def _validate_positive_float(field_name: str, value: float) -> None:
    """Validate a finite strictly positive numeric hyperparameter."""
    if isinstance(value, bool) or not is_of_type(value, (int, float)):
        raise ValueError(f"{field_name} must be a number.")
    if value != value or value in (float("inf"), float("-inf")):
        raise ValueError(f"{field_name} must be finite.")
    if value <= 0:
        raise ValueError(f"{field_name} must be positive.")


def _validate_fraction(field_name: str, value: float, *, allow_zero: bool) -> None:
    """Validate a subsampling fraction inside ``(0, 1]`` or ``[0, 1]``."""
    if isinstance(value, bool) or not is_of_type(value, (int, float)):
        raise ValueError(f"{field_name} must be a number.")
    lower_ok = value >= 0 if allow_zero else value > 0
    if not lower_ok or value > 1:
        bound = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{field_name} must be in {bound}.")


def _validate_num_leaves(value: int) -> None:
    """Validate the documented LightGBM leaf-count range."""
    if (
        isinstance(value, bool)
        or not is_of_type(value, int)
        or not 2 <= value <= 131072
    ):
        raise ValueError("num_leaves must be an integer between 2 and 131072.")


def _validate_non_negative_int(field_name: str, value: int) -> None:
    """Validate a non-negative non-boolean integer hyperparameter."""
    if isinstance(value, bool) or not is_of_type(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")


def _validate_optional_threads(field_name: str, value: int | None) -> None:
    """Validate an optional thread count; ``None`` defers to the backend."""
    if value is None:
        return
    _validate_positive_int(field_name, value)


def _load_backend(module_name: str) -> ModuleType:
    """Import one optional backend without masking internal failures.

    Only a missing top-level module is reported as an absent optional
    dependency. A missing transitive dependency, or any other ImportError
    raised inside an installed backend, propagates unchanged so the real
    fault stays visible.
    """
    try:
        return import_module(module_name)
    except ModuleNotFoundError as error:
        if error.name != module_name:
            raise

        raise OptionalDependencyError(
            f"The optional dependency {module_name!r} is not installed. "
            f"Install it with: poetry install --extras {BOOSTING_EXTRA} "
            f"(or: pip install 'pyedel[{BOOSTING_EXTRA}]')."
        ) from error


def _estimator_constructor(
    module: ModuleType,
    attribute: str,
    module_name: str,
) -> Callable[..., ParameterisedRegressor]:
    """Return the backend estimator class as a typed construction callable."""
    candidate = getattr(module, attribute, None)
    if candidate is None or not callable(candidate):
        raise OptionalDependencyError(
            f"{module_name!r} does not expose a callable {attribute!r}. "
            "A different backend version is required."
        )
    return cast("Callable[..., ParameterisedRegressor]", candidate)


@dataclass(frozen=True, slots=True, kw_only=True)
class XGBoostRegressorFactory:
    """Fresh XGBoost gradient-boosted regressors for a supplied seed.

    Parameters mirror the upstream ``xgboost.XGBRegressor`` constructor. Tree
    complexity (``max_depth``, ``min_child_weight``), regularisation
    (``reg_lambda``, ``reg_alpha``), learning-rate control (``learning_rate``,
    ``n_estimators``) and stochastic subsampling (``subsample``,
    ``colsample_bytree``) are all explicit so a study can predeclare a bounded
    candidate grid without touching library defaults.
    """

    n_estimators: int = 200
    learning_rate: float = 0.1
    max_depth: int = 3
    min_child_weight: float = 1.0
    subsample: float = 1.0
    colsample_bytree: float = 1.0
    reg_lambda: float = 1.0
    reg_alpha: float = 0.0
    n_jobs: int | None = _DEFAULT_THREADS

    def __post_init__(self) -> None:
        _validate_positive_int("n_estimators", self.n_estimators)
        _validate_positive_float("learning_rate", self.learning_rate)
        _validate_positive_int("max_depth", self.max_depth)
        _validate_non_negative_float("min_child_weight", self.min_child_weight)
        _validate_fraction("subsample", self.subsample, allow_zero=False)
        _validate_fraction("colsample_bytree", self.colsample_bytree, allow_zero=False)
        _validate_non_negative_float("reg_lambda", self.reg_lambda)
        _validate_non_negative_float("reg_alpha", self.reg_alpha)
        _validate_optional_threads("n_jobs", self.n_jobs)

    @property
    def learner_id(self) -> str:
        """Return the stable algorithm-family identity."""
        return "xgboost"

    def parameters(self) -> Mapping[str, object]:
        """Return the immutable backend parameter mapping for this factory."""
        return MappingProxyType(
            {
                "n_estimators": self.n_estimators,
                "learning_rate": self.learning_rate,
                "max_depth": self.max_depth,
                "min_child_weight": self.min_child_weight,
                "subsample": self.subsample,
                "colsample_bytree": self.colsample_bytree,
                "reg_lambda": self.reg_lambda,
                "reg_alpha": self.reg_alpha,
            }
        )

    def create(self, *, seed: int) -> ParameterisedRegressor:
        """Create one unfitted CPU regressor isolated to this seed."""
        module = _load_backend("xgboost")
        constructor = _estimator_constructor(module, "XGBRegressor", "xgboost")
        return constructor(
            **dict(self.parameters()),
            random_state=seed,
            n_jobs=self.n_jobs,
            tree_method="hist",
            device="cpu",
            verbosity=0,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class LightGBMRegressorFactory:
    """Fresh LightGBM gradient-boosted regressors for a supplied seed.

    ``num_leaves`` and ``min_child_samples`` drive leaf complexity and are the
    two controls most sensitive to a small training set. ``min_child_samples``
    approximates a minimum number of observations per leaf; it does not remove
    a fixed fraction of the training observations. With 120 compounds the
    upstream default of 20 still permits only shallow trees, so a study must
    declare both values prospectively.

    LightGBM activates row bagging only when ``subsample_freq`` is positive, so
    ``subsample < 1`` together with ``subsample_freq == 0`` would silently have
    no effect; that combination is rejected instead of being silently ignored.
    """

    n_estimators: int = 200
    learning_rate: float = 0.1
    num_leaves: int = 31
    max_depth: int | None = None
    min_child_samples: int = 20
    subsample: float = 1.0
    subsample_freq: int = 0
    colsample_bytree: float = 1.0
    reg_lambda: float = 0.0
    reg_alpha: float = 0.0
    n_jobs: int | None = _DEFAULT_THREADS

    def __post_init__(self) -> None:
        _validate_positive_int("n_estimators", self.n_estimators)
        _validate_positive_float("learning_rate", self.learning_rate)
        _validate_num_leaves(self.num_leaves)
        if self.max_depth is not None:
            _validate_positive_int("max_depth", self.max_depth)
        _validate_positive_int("min_child_samples", self.min_child_samples)
        _validate_fraction("subsample", self.subsample, allow_zero=False)
        _validate_non_negative_int("subsample_freq", self.subsample_freq)
        if self.subsample < 1.0 and self.subsample_freq == 0:
            raise ValueError(
                "subsample < 1 requires subsample_freq > 0 "
                "to activate LightGBM row bagging."
            )
        _validate_fraction("colsample_bytree", self.colsample_bytree, allow_zero=False)
        _validate_non_negative_float("reg_lambda", self.reg_lambda)
        _validate_non_negative_float("reg_alpha", self.reg_alpha)
        _validate_optional_threads("n_jobs", self.n_jobs)

    @property
    def learner_id(self) -> str:
        """Return the stable algorithm-family identity."""
        return "lightgbm"

    def parameters(self) -> Mapping[str, object]:
        """Return the immutable backend parameter mapping for this factory."""
        parameters: dict[str, object] = {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "subsample": self.subsample,
            "subsample_freq": self.subsample_freq,
            "colsample_bytree": self.colsample_bytree,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
        }
        if self.max_depth is not None:
            parameters["max_depth"] = self.max_depth
        return MappingProxyType(parameters)

    def create(self, *, seed: int) -> ParameterisedRegressor:
        """Create one unfitted CPU regressor isolated to this seed."""
        module = _load_backend("lightgbm")
        constructor = _estimator_constructor(module, "LGBMRegressor", "lightgbm")
        return constructor(
            **dict(self.parameters()),
            random_state=seed,
            n_jobs=self.n_jobs,
            deterministic=True,
            force_col_wise=True,
            verbosity=-1,
        )
