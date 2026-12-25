"""Unit tests for outer/inner nested validation isolation."""

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.nested import build_nested_evaluation_plan
from pyedel.modeling.contracts import Fold, FoldPlan


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _two_fold_plan(
    *,
    plan_id: str,
    compounds: tuple[CompoundIdentity, ...],
) -> FoldPlan:
    midpoint = len(compounds) // 2
    left = compounds[:midpoint]
    right = compounds[midpoint:]
    return FoldPlan(
        plan_id=plan_id,
        folds=(
            Fold(
                fold_id="fold_one",
                training_compounds=right,
                validation_compounds=left,
            ),
            Fold(
                fold_id="fold_two",
                training_compounds=left,
                validation_compounds=right,
            ),
        ),
    )


def test_nested_plan_accepts_inner_plans_over_outer_training_only() -> None:
    compounds = tuple(_compound(serial) for serial in range(1, 9))
    outer = _two_fold_plan(plan_id="outer_plan", compounds=compounds)
    inner_plans = tuple(
        _two_fold_plan(
            plan_id=f"inner_{index}",
            compounds=fold.training_compounds,
        )
        for index, fold in enumerate(outer.folds, start=1)
    )

    nested = build_nested_evaluation_plan(
        plan_id="nested_plan",
        outer_plan=outer,
        inner_plans=inner_plans,
    )

    assert len(nested.folds) == 2
    assert all(
        set(
            compound.compound_id
            for inner_fold in nested_fold.inner_plan.folds
            for compound in (
                *inner_fold.training_compounds,
                *inner_fold.validation_compounds,
            )
        )
        == {
            compound.compound_id
            for compound in nested_fold.outer_fold.training_compounds
        }
        for nested_fold in nested.folds
    )


def test_nested_plan_rejects_outer_validation_compound_in_inner_universe() -> None:
    compounds = tuple(_compound(serial) for serial in range(1, 9))
    outer = _two_fold_plan(plan_id="outer_plan", compounds=compounds)
    bad_inner_compounds = outer.folds[0].training_compounds[:-1] + (
        outer.folds[0].validation_compounds[0],
    )
    bad_inner = _two_fold_plan(
        plan_id="bad_inner",
        compounds=bad_inner_compounds,
    )
    good_inner = _two_fold_plan(
        plan_id="good_inner",
        compounds=outer.folds[1].training_compounds,
    )

    with pytest.raises(ValueError, match="outer training compounds exactly"):
        build_nested_evaluation_plan(
            plan_id="nested_plan",
            outer_plan=outer,
            inner_plans=(bad_inner, good_inner),
        )


def test_nested_plan_rejects_incomplete_outer_validation_coverage() -> None:
    compounds = tuple(_compound(serial) for serial in range(1, 5))
    outer = FoldPlan(
        plan_id="outer_plan",
        folds=(
            Fold(
                fold_id="fold_one",
                training_compounds=(compounds[1], compounds[2], compounds[3]),
                validation_compounds=(compounds[0],),
            ),
            Fold(
                fold_id="fold_two",
                training_compounds=(compounds[0], compounds[2], compounds[3]),
                validation_compounds=(compounds[1],),
            ),
        ),
    )
    inner_plans = tuple(
        _two_fold_plan(
            plan_id=f"inner_{index}",
            compounds=fold.training_compounds,
        )
        for index, fold in enumerate(outer.folds, start=1)
    )

    with pytest.raises(ValueError, match="cover its compound universe exactly once"):
        build_nested_evaluation_plan(
            plan_id="nested_plan",
            outer_plan=outer,
            inner_plans=inner_plans,
        )


def test_nested_plan_requires_one_inner_plan_per_outer_fold() -> None:
    compounds = tuple(_compound(serial) for serial in range(1, 9))
    outer = _two_fold_plan(plan_id="outer_plan", compounds=compounds)
    one_inner = _two_fold_plan(
        plan_id="inner_one",
        compounds=outer.folds[0].training_compounds,
    )

    with pytest.raises(ValueError, match="exactly one inner plan"):
        build_nested_evaluation_plan(
            plan_id="nested_plan",
            outer_plan=outer,
            inner_plans=(one_inner,),
        )
