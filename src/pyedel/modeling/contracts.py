"""Typed contracts for leakage-resistant regression modeling."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from collections.abc import Mapping
from typing import Protocol, Self

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.modeling._validation import is_of_type


__all__ = [
    "Fold",
    "FoldPlan",
    "ParameterisedRegressor",
    "PredictionVector",
    "RegressionTarget",
    "Regressor",
    "RegressorFactory",
]


_MODEL_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")


def _clean_identifier(field_name: str, value: str) -> str:
    """Validate one stable lowercase modeling identifier."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if _MODEL_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must use lowercase letters, digits, and underscores "
            "and must start with a letter."
        )
    return value


def _validate_compounds(
    field_name: str,
    compounds: tuple[CompoundIdentity, ...],
    *,
    allow_empty: bool = False,
) -> None:
    """Validate an ordered tuple of unique compound identities."""
    if not is_of_type(compounds, tuple):
        raise ValueError(f"{field_name} must be a tuple.")
    if not compounds and not allow_empty:
        raise ValueError(f"{field_name} must not be empty.")
    if not all(map(lambda compound: is_of_type(compound, CompoundIdentity), compounds)):
        raise ValueError(f"Every {field_name} item must be a CompoundIdentity.")

    compound_ids = tuple(map(lambda compound: compound.compound_id, compounds))
    if len(set(compound_ids)) != len(compound_ids):
        raise ValueError(f"{field_name} must not contain duplicate compounds.")


def _validate_numeric_values(field_name: str, values: tuple[float, ...]) -> None:
    """Validate a finite tuple of regression values."""
    if not is_of_type(values, tuple):
        raise ValueError(f"{field_name} must be a tuple.")
    if not values:
        raise ValueError(f"{field_name} must not be empty.")
    if not all(
        map(
            lambda value: (
                is_of_type(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(float(value))
            ),
            values,
        )
    ):
        raise ValueError(f"Every {field_name} item must be a finite number.")


@dataclass(frozen=True, slots=True, kw_only=True)
class RegressionTarget:
    """Ordered experimental regression target aligned by compound identity."""

    target_id: str
    compounds: tuple[CompoundIdentity, ...]
    values: tuple[float, ...]
    unit: str
    description: str

    def __post_init__(self) -> None:
        """Validate target identity, compound alignment, and finite values."""
        _clean_identifier("target_id", self.target_id)
        _validate_compounds("compounds", self.compounds)
        _validate_numeric_values("values", self.values)

        if len(self.compounds) != len(self.values):
            raise ValueError("compounds and values must have the same length.")
        if (
            not is_of_type(self.unit, str)
            or not self.unit
            or self.unit != self.unit.strip()
        ):
            raise ValueError("unit must be non-empty without surrounding whitespace.")
        if (
            not is_of_type(self.description, str)
            or not self.description
            or self.description != self.description.strip()
        ):
            raise ValueError(
                "description must be non-empty without surrounding whitespace."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class Fold:
    """One explicit train/validation partition expressed by compound identity."""

    fold_id: str
    training_compounds: tuple[CompoundIdentity, ...]
    validation_compounds: tuple[CompoundIdentity, ...]

    def __post_init__(self) -> None:
        """Reject empty, duplicate, or overlapping fold memberships."""
        _clean_identifier("fold_id", self.fold_id)
        _validate_compounds("training_compounds", self.training_compounds)
        _validate_compounds("validation_compounds", self.validation_compounds)

        training_ids = set(
            map(lambda compound: compound.compound_id, self.training_compounds)
        )
        validation_ids = set(
            map(lambda compound: compound.compound_id, self.validation_compounds)
        )
        if training_ids & validation_ids:
            raise ValueError(
                "training_compounds and validation_compounds must not overlap."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class FoldPlan:
    """Deterministic cross-validation plan supplied by an evaluation layer."""

    plan_id: str
    folds: tuple[Fold, ...]

    def __post_init__(self) -> None:
        """Validate fold identity and one-time out-of-fold validation membership."""
        _clean_identifier("plan_id", self.plan_id)
        if not is_of_type(self.folds, tuple) or not self.folds:
            raise ValueError("folds must be a non-empty tuple.")
        if not all(map(lambda fold: is_of_type(fold, Fold), self.folds)):
            raise ValueError("Every folds item must be a Fold.")

        fold_ids = tuple(map(lambda fold: fold.fold_id, self.folds))
        if len(set(fold_ids)) != len(fold_ids):
            raise ValueError("folds must not contain duplicate fold IDs.")

        validation_ids = tuple(
            compound.compound_id
            for fold in self.folds
            for compound in fold.validation_compounds
        )
        if len(set(validation_ids)) != len(validation_ids):
            raise ValueError("A compound may appear in validation in at most one fold.")


@dataclass(frozen=True, slots=True, kw_only=True)
class PredictionVector:
    """Identity-preserving regression predictions from one fitted procedure."""

    compounds: tuple[CompoundIdentity, ...]
    values: tuple[float, ...]
    learner_id: str

    def __post_init__(self) -> None:
        """Validate ordered identities, predictions, and learner identity."""
        _validate_compounds("compounds", self.compounds)
        _validate_numeric_values("values", self.values)
        _clean_identifier("learner_id", self.learner_id)
        if len(self.compounds) != len(self.values):
            raise ValueError("compounds and values must have the same length.")


class Regressor(Protocol):
    """Minimal fitted-regression behavior required by PyEDEL.

    Calls are positional so backend-specific parameter names are not required.
    """

    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
        /,
    ) -> Self:
        """Fit only from the supplied training evidence."""
        ...

    def predict(self, x: NDArray[np.float64], /) -> NDArray[np.float64]:
        """Predict ordered regression outputs for supplied evidence."""
        ...


class ParameterisedRegressor(Regressor, Protocol):
    """A fitted-regression estimator that exposes its constructed parameters.

    Both scikit-learn estimators and the optional boosted-tree estimators follow
    the scikit-learn ``get_params`` convention. PyEDEL uses it only for
    inspection and for enumerating a predeclared candidate grid; it never writes
    parameters back into a constructed estimator.
    """

    def get_params(self, deep: bool = True) -> Mapping[str, object]:
        """Return the constructed estimator parameters by name."""
        ...


class RegressorFactory(Protocol):
    """Factory that creates a fresh estimator for an explicit random seed."""

    @property
    def learner_id(self) -> str:
        """Return stable algorithm-family identity."""
        ...

    def create(self, *, seed: int) -> Regressor:
        """Create one unfitted estimator isolated from other folds."""
        ...
