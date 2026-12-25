"""Nested validation contracts that keep outer assessment isolated."""

from __future__ import annotations

import re
from dataclasses import dataclass

from pyedel.evaluation._validation import is_of_type
from pyedel.modeling.contracts import Fold, FoldPlan


__all__ = [
    "NestedEvaluationFold",
    "NestedEvaluationPlan",
    "build_nested_evaluation_plan",
]


_PLAN_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")


def _clean_plan_id(value: str) -> str:
    """Validate one stable lowercase nested-plan identifier."""
    if not is_of_type(value, str) or _PLAN_ID_PATTERN.fullmatch(value) is None:
        raise ValueError(
            "plan_id must use lowercase letters, digits, and underscores "
            "and must start with a letter."
        )
    return value


def _fold_universe(fold: Fold) -> frozenset[str]:
    """Return the full compound universe represented by one fold."""
    return frozenset(
        compound.compound_id
        for compound in (*fold.training_compounds, *fold.validation_compounds)
    )


def _plan_universe(plan: FoldPlan) -> frozenset[str]:
    """Validate one complete CV universe and return its compound IDs."""
    universes = tuple(map(_fold_universe, plan.folds))
    reference = universes[0]
    if not all(map(lambda universe: universe == reference, universes)):
        raise ValueError(
            "Every fold in a FoldPlan must use the same compound universe."
        )

    validation_ids = frozenset(
        compound.compound_id
        for fold in plan.folds
        for compound in fold.validation_compounds
    )
    if validation_ids != reference:
        raise ValueError(
            "FoldPlan validation compounds must cover its compound universe "
            "exactly once."
        )
    return reference


@dataclass(frozen=True, slots=True, kw_only=True)
class NestedEvaluationFold:
    """One outer assessment fold paired with inner selection folds."""

    outer_fold: Fold
    inner_plan: FoldPlan

    def __post_init__(self) -> None:
        """Require the inner universe to equal the outer training universe exactly."""
        if not is_of_type(self.outer_fold, Fold):
            raise ValueError("outer_fold must be a Fold.")
        if not is_of_type(self.inner_plan, FoldPlan):
            raise ValueError("inner_plan must be a FoldPlan.")

        outer_training = frozenset(
            map(
                lambda compound: compound.compound_id,
                self.outer_fold.training_compounds,
            )
        )
        inner_universe = _plan_universe(self.inner_plan)
        if inner_universe != outer_training:
            raise ValueError(
                "inner_plan compound universe must equal outer training compounds "
                "exactly."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class NestedEvaluationPlan:
    """Complete outer assessment with one isolated inner plan per outer fold."""

    plan_id: str
    folds: tuple[NestedEvaluationFold, ...]

    def __post_init__(self) -> None:
        """Validate outer-fold identity and complete one-time assessment coverage."""
        _clean_plan_id(self.plan_id)
        if not is_of_type(self.folds, tuple) or not self.folds:
            raise ValueError("folds must be a non-empty tuple.")
        if not all(
            map(lambda item: is_of_type(item, NestedEvaluationFold), self.folds)
        ):
            raise ValueError("Every folds item must be a NestedEvaluationFold.")

        outer_ids = tuple(map(lambda item: item.outer_fold.fold_id, self.folds))
        if len(set(outer_ids)) != len(outer_ids):
            raise ValueError("outer folds must not contain duplicate fold IDs.")

        outer_plan = FoldPlan(
            plan_id="outer_validation",
            folds=tuple(map(lambda item: item.outer_fold, self.folds)),
        )
        _plan_universe(outer_plan)


def build_nested_evaluation_plan(
    *,
    plan_id: str,
    outer_plan: FoldPlan,
    inner_plans: tuple[FoldPlan, ...],
) -> NestedEvaluationPlan:
    """Pair inner plans to outer folds in explicit deterministic order.

    Parameters
    ----------
    plan_id : str
        Identifier starting with a lowercase letter, followed by lowercase
        letters, digits, or underscores.
    outer_plan : FoldPlan
        Outer assessment folds over a single compound universe.
    inner_plans : tuple of FoldPlan
        Exactly one inner plan per outer fold, in the same order. Each inner
        universe must equal the corresponding outer training universe.

    Returns
    -------
    NestedEvaluationPlan
        Validated outer folds with their isolated inner selection plans.

    Raises
    ------
    ValueError
        If the plan identities, membership, coverage, or number of plans is
        inconsistent.

    Notes
    -----
    This validates membership and coverage. It does not derive chemical groups,
    fit a model, or certify the provenance of the caller's split policy.
    """
    if not is_of_type(outer_plan, FoldPlan):
        raise ValueError("outer_plan must be a FoldPlan.")
    if not is_of_type(inner_plans, tuple):
        raise ValueError("inner_plans must be a tuple.")
    if len(inner_plans) != len(outer_plan.folds):
        raise ValueError("There must be exactly one inner plan per outer fold.")
    if not all(map(lambda plan: is_of_type(plan, FoldPlan), inner_plans)):
        raise ValueError("Every inner_plans item must be a FoldPlan.")

    return NestedEvaluationPlan(
        plan_id=plan_id,
        folds=tuple(
            map(
                lambda pair: NestedEvaluationFold(
                    outer_fold=pair[0],
                    inner_plan=pair[1],
                ),
                zip(outer_plan.folds, inner_plans, strict=True),
            )
        ),
    )
