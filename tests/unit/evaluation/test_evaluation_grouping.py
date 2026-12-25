"""Unit tests for transitive leakage grouping and grouped fold planning."""

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.contracts import (
    CompoundGrouping,
    GroupingAxis,
    GroupingConstraint,
)
from pyedel.evaluation.grouping import build_grouped_fold_plan, build_leakage_groups


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _constraint(axis: GroupingAxis, group_id: str) -> GroupingConstraint:
    return GroupingConstraint(axis=axis, group_id=group_id)


def test_grouping_closes_constraints_transitively_across_axes() -> None:
    groupings = (
        CompoundGrouping(
            compound=_compound(1),
            constraints=(_constraint(GroupingAxis.CANONICAL_PARENT, "parent:P001"),),
        ),
        CompoundGrouping(
            compound=_compound(2),
            constraints=(
                _constraint(GroupingAxis.CANONICAL_PARENT, "parent:P001"),
                _constraint(GroupingAxis.SCAFFOLD, "scaffold:S007"),
            ),
        ),
        CompoundGrouping(
            compound=_compound(3),
            constraints=(_constraint(GroupingAxis.SCAFFOLD, "scaffold:S007"),),
        ),
        CompoundGrouping(compound=_compound(4), constraints=()),
    )

    groups = build_leakage_groups(groupings)

    assert tuple(
        tuple(item.compound_id for item in group.compounds) for group in groups
    ) == (
        ("CMPD_000001", "CMPD_000002", "CMPD_000003"),
        ("CMPD_000004",),
    )


def test_grouped_fold_plan_never_splits_a_leakage_component() -> None:
    groupings = (
        CompoundGrouping(
            compound=_compound(1),
            constraints=(_constraint(GroupingAxis.SCAFFOLD, "scaffold:S001"),),
        ),
        CompoundGrouping(
            compound=_compound(2),
            constraints=(_constraint(GroupingAxis.SCAFFOLD, "scaffold:S001"),),
        ),
        CompoundGrouping(compound=_compound(3), constraints=()),
        CompoundGrouping(compound=_compound(4), constraints=()),
    )

    plan = build_grouped_fold_plan(
        groupings,
        n_splits=2,
        seed=17,
        plan_id="grouped_outer",
    )

    validation_sets = tuple(
        {item.compound_id for item in fold.validation_compounds} for fold in plan.folds
    )
    assert any({"CMPD_000001", "CMPD_000002"} <= ids for ids in validation_sets)
    assert not any(
        ("CMPD_000001" in ids) ^ ("CMPD_000002" in ids) for ids in validation_sets
    )


def test_grouped_fold_plan_is_deterministic_for_same_seed() -> None:
    groupings = tuple(
        CompoundGrouping(compound=_compound(serial), constraints=())
        for serial in range(1, 7)
    )

    first = build_grouped_fold_plan(
        groupings,
        n_splits=3,
        seed=29,
        plan_id="grouped_outer",
    )
    second = build_grouped_fold_plan(
        groupings,
        n_splits=3,
        seed=29,
        plan_id="grouped_outer",
    )

    assert tuple(
        tuple(item.compound_id for item in fold.validation_compounds)
        for fold in first.folds
    ) == tuple(
        tuple(item.compound_id for item in fold.validation_compounds)
        for fold in second.folds
    )


def test_grouped_fold_plan_covers_every_compound_once_as_validation() -> None:
    groupings = tuple(
        CompoundGrouping(compound=_compound(serial), constraints=())
        for serial in range(1, 7)
    )

    plan = build_grouped_fold_plan(
        groupings,
        n_splits=3,
        seed=5,
        plan_id="grouped_outer",
    )

    validation_ids = tuple(
        compound.compound_id
        for fold in plan.folds
        for compound in fold.validation_compounds
    )
    assert sorted(validation_ids) == [f"CMPD_{serial:06d}" for serial in range(1, 7)]


def test_grouped_fold_plan_fails_when_constraints_leave_too_few_groups() -> None:
    groupings = tuple(
        CompoundGrouping(
            compound=_compound(serial),
            constraints=(_constraint(GroupingAxis.SCAFFOLD, "scaffold:S001"),),
        )
        for serial in range(1, 5)
    )

    with pytest.raises(ValueError, match="independent leakage groups"):
        build_grouped_fold_plan(
            groupings,
            n_splits=2,
            seed=5,
            plan_id="grouped_outer",
        )


def test_leakage_groups_reject_duplicate_compound_identity() -> None:
    compound = _compound(1)
    groupings = (
        CompoundGrouping(compound=compound, constraints=()),
        CompoundGrouping(
            compound=compound,
            constraints=(_constraint(GroupingAxis.SCAFFOLD, "scaffold:S001"),),
        ),
    )

    with pytest.raises(ValueError, match="each compound exactly once"):
        build_leakage_groups(groupings)
