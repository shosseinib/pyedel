"""Typed scientific-evaluation contracts for leakage-resistant validation."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation._validation import is_of_type


__all__ = [
    "CompoundGrouping",
    "EvaluationCell",
    "EvaluationInformation",
    "EvaluationLearningMode",
    "FoldScore",
    "GroupingAxis",
    "GroupingConstraint",
    "LeakageGroup",
    "MetricDirection",
    "MetricSpec",
]


_EVALUATION_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_GROUP_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")


def _clean_identifier(field_name: str, value: str) -> str:
    """Validate one stable lowercase evaluation identifier."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if _EVALUATION_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must use lowercase letters, digits, and underscores "
            "and must start with a letter."
        )
    return value


def _clean_group_id(value: str) -> str:
    """Validate an externally supplied grouping identifier without rewriting it."""
    if not is_of_type(value, str):
        raise ValueError("group_id must be a string.")
    if _GROUP_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "group_id must be non-empty, whitespace-free, and use stable "
            "alphanumeric or ._:- characters."
        )
    return value


def _validate_compounds(
    field_name: str,
    compounds: tuple[CompoundIdentity, ...],
) -> None:
    """Validate a non-empty ordered tuple of unique compounds."""
    if not is_of_type(compounds, tuple) or not compounds:
        raise ValueError(f"{field_name} must be a non-empty tuple.")
    if not all(map(lambda item: is_of_type(item, CompoundIdentity), compounds)):
        raise ValueError(f"Every {field_name} item must be a CompoundIdentity.")
    compound_ids = tuple(map(lambda item: item.compound_id, compounds))
    if len(set(compound_ids)) != len(compound_ids):
        raise ValueError(f"{field_name} must not contain duplicate compounds.")


class GroupingAxis(Enum):
    """Scientific identity axes that may impose must-stay-together constraints."""

    CANONICAL_PARENT = "canonical_parent"
    SCAFFOLD = "scaffold"
    SOURCE_ASSAY = "source_assay"


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupingConstraint:
    """One provenance-bearing grouping membership supplied by upstream curation."""

    axis: GroupingAxis
    group_id: str

    def __post_init__(self) -> None:
        """Validate explicit grouping-axis and source group identity."""
        if not is_of_type(self.axis, GroupingAxis):
            raise ValueError("axis must be a GroupingAxis.")
        _clean_group_id(self.group_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompoundGrouping:
    """All must-stay-together constraints attached to one curated compound."""

    compound: CompoundIdentity
    constraints: tuple[GroupingConstraint, ...]

    def __post_init__(self) -> None:
        """Validate compound identity and unique constraint memberships."""
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")
        if not is_of_type(self.constraints, tuple):
            raise ValueError("constraints must be a tuple.")
        if not all(
            map(lambda item: is_of_type(item, GroupingConstraint), self.constraints)
        ):
            raise ValueError("Every constraints item must be a GroupingConstraint.")
        keys = tuple(map(lambda item: (item.axis, item.group_id), self.constraints))
        if len(set(keys)) != len(keys):
            raise ValueError("constraints must not contain duplicate memberships.")


@dataclass(frozen=True, slots=True, kw_only=True)
class LeakageGroup:
    """A transitive must-stay-together component for validation splitting."""

    group_id: str
    compounds: tuple[CompoundIdentity, ...]

    def __post_init__(self) -> None:
        """Validate deterministic leakage-group identity and membership."""
        _clean_identifier("group_id", self.group_id)
        _validate_compounds("compounds", self.compounds)


class MetricDirection(Enum):
    """Direction in which a metric represents improved predictive performance."""

    HIGHER_IS_BETTER = "higher_is_better"
    LOWER_IS_BETTER = "lower_is_better"


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricSpec:
    """Explicit metric semantics without choosing the project's primary metric."""

    metric_id: str
    direction: MetricDirection
    unit: str
    description: str

    def __post_init__(self) -> None:
        """Validate stable metric identity, direction, and human-readable semantics."""
        _clean_identifier("metric_id", self.metric_id)
        if not is_of_type(self.direction, MetricDirection):
            raise ValueError("direction must be a MetricDirection.")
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


class EvaluationInformation(Enum):
    """Factor describing whether receptor-dependent structural evidence is present."""

    LIGAND_ONLY = "ligand_only"
    LIGAND_PLUS_STRUCTURE = "ligand_plus_structure"


class EvaluationLearningMode(Enum):
    """Factor describing single-learner versus Ensemble-Learning procedures."""

    SINGLE = "single"
    ENSEMBLE = "ensemble"


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationCell:
    """One factorial cell in the structural-by-Ensemble-Learning comparison."""

    information: EvaluationInformation
    learning: EvaluationLearningMode

    def __post_init__(self) -> None:
        """Validate both factorial dimensions explicitly."""
        if not is_of_type(self.information, EvaluationInformation):
            raise ValueError("information must be an EvaluationInformation.")
        if not is_of_type(self.learning, EvaluationLearningMode):
            raise ValueError("learning must be an EvaluationLearningMode.")

    @property
    def cell_code(self) -> str:
        """Return the canonical A/B/C/D code for the two-factor design."""
        mapping = {
            (
                EvaluationInformation.LIGAND_ONLY,
                EvaluationLearningMode.SINGLE,
            ): "A",
            (
                EvaluationInformation.LIGAND_ONLY,
                EvaluationLearningMode.ENSEMBLE,
            ): "B",
            (
                EvaluationInformation.LIGAND_PLUS_STRUCTURE,
                EvaluationLearningMode.SINGLE,
            ): "C",
            (
                EvaluationInformation.LIGAND_PLUS_STRUCTURE,
                EvaluationLearningMode.ENSEMBLE,
            ): "D",
        }
        return mapping[(self.information, self.learning)]


@dataclass(frozen=True, slots=True, kw_only=True)
class FoldScore:
    """One outer-fold score for one matched factorial evaluation cell."""

    outer_fold_id: str
    target_id: str
    metric: MetricSpec
    cell: EvaluationCell
    test_compounds: tuple[CompoundIdentity, ...]
    value: float

    def __post_init__(self) -> None:
        """Validate fold, endpoint, metric, test identities, and finite score value."""
        _clean_identifier("outer_fold_id", self.outer_fold_id)
        _clean_identifier("target_id", self.target_id)
        if not is_of_type(self.metric, MetricSpec):
            raise ValueError("metric must be a MetricSpec.")
        if not is_of_type(self.cell, EvaluationCell):
            raise ValueError("cell must be an EvaluationCell.")
        _validate_compounds("test_compounds", self.test_compounds)
        if (
            not is_of_type(self.value, (int, float))
            or isinstance(self.value, bool)
            or not math.isfinite(float(self.value))
        ):
            raise ValueError("value must be a finite number.")
