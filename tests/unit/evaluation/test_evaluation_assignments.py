"""Unit tests for persisted, verifiable member-to-fold assignments."""

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.assignments import (
    FoldAssignment,
    MemberAssignment,
    build_fold_assignment,
    verify_fold_assignment,
)
from pyedel.evaluation.contracts import (
    CompoundGrouping,
    GroupingAxis,
    GroupingConstraint,
)
from pyedel.evaluation.grouping import build_grouped_fold_plan, build_leakage_groups
from pyedel.evaluation.nested import build_nested_evaluation_plan


OUTER = 5
INNER = 3
SEED = 20261108
COMPONENT_SIZES = (7, 6, 3, 3, 3) + (2,) * 15 + (1,) * 71


def _cohort() -> tuple[CompoundGrouping, ...]:
    """Return a cohort mirroring the audited component profile."""
    groupings: list[CompoundGrouping] = []
    serial = 0
    for component_index, size in enumerate(COMPONENT_SIZES):
        group_id = f"scaffold:{component_index:04d}"
        for _ in range(size):
            serial += 1
            groupings.append(
                CompoundGrouping(
                    compound=CompoundIdentity(
                        compound_id=f"CMPD_{serial:06d}",
                        preferred_name=f"ligand-{serial}",
                    ),
                    constraints=(
                        GroupingConstraint(
                            axis=GroupingAxis.SCAFFOLD,
                            group_id=group_id,
                        ),
                    ),
                )
            )
    return tuple(groupings)


def _plans(groupings: tuple[CompoundGrouping, ...]):
    """Return the outer plan, nested plan and leakage components."""
    groups = build_leakage_groups(groupings)
    outer = build_grouped_fold_plan(
        groupings, n_splits=OUTER, seed=SEED, plan_id="cdk2_outer_5fold"
    )
    inner = tuple(
        build_grouped_fold_plan(
            tuple(
                grouping
                for grouping in groupings
                if grouping.compound.compound_id
                in {compound.compound_id for compound in fold.training_compounds}
            ),
            n_splits=INNER,
            seed=SEED,
            plan_id="cdk2_inner_3fold",
        )
        for fold in outer.folds
    )
    nested = build_nested_evaluation_plan(
        plan_id="cdk2_nested_5x3", outer_plan=outer, inner_plans=inner
    )
    return outer, nested, groups


def test_assignment_records_every_member_once() -> None:
    """Each compound gets one component, one test fold, and four inner contexts."""
    groupings = _cohort()
    outer, nested, groups = _plans(groupings)

    assignment = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=groups, seed=SEED
    )

    assert len(assignment) == 123
    assert len({item.compound_id for item in assignment.assignments}) == 123
    assert all(len(item.inner_fold_ids) == OUTER - 1 for item in assignment.assignments)
    assert all(
        item.outer_fold_id not in {context for context, _ in item.inner_fold_ids}
        for item in assignment.assignments
    )


def test_assignment_is_deterministic_and_replayable() -> None:
    """Identical inputs must reproduce an identical fingerprint."""
    groupings = _cohort()
    outer, nested, groups = _plans(groupings)

    first = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=groups, seed=SEED
    )
    second = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=groups, seed=SEED
    )

    assert first.fingerprint() == second.fingerprint()
    assert len(first.fingerprint()) == 64
    assert first.records() == second.records()


def test_assignment_keeps_components_in_one_test_fold() -> None:
    """A leakage component may appear as outer test in exactly one fold."""
    groupings = _cohort()
    outer, nested, groups = _plans(groupings)

    assignment = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=groups, seed=SEED
    )

    test_folds: dict[str, set[str]] = {}
    for item in assignment.assignments:
        test_folds.setdefault(item.component_id, set()).add(item.outer_fold_id)
    assert all(len(folds) == 1 for folds in test_folds.values())


def test_verifier_rejects_a_tampered_component() -> None:
    """A corrupted component identity must be detected, not repaired."""
    groupings = _cohort()
    outer, nested, groups = _plans(groupings)
    assignment = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=groups, seed=SEED
    )
    first = assignment.assignments[0]
    tampered = FoldAssignment(
        plan_id=assignment.plan_id,
        seed=assignment.seed,
        assignments=(
            MemberAssignment(
                compound_id=first.compound_id,
                component_id="group_9999",
                outer_fold_id=first.outer_fold_id,
                inner_fold_ids=first.inner_fold_ids,
            ),
            *assignment.assignments[1:],
        ),
    )

    with pytest.raises(ValueError, match="does not match the grouping component"):
        verify_fold_assignment(tampered, outer_plan=outer, nested=nested, groups=groups)


def test_verifier_rejects_a_missing_member() -> None:
    """Incomplete coverage must fail verification."""
    groupings = _cohort()
    outer, nested, groups = _plans(groupings)
    assignment = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=groups, seed=SEED
    )
    truncated = FoldAssignment(
        plan_id=assignment.plan_id,
        seed=assignment.seed,
        assignments=assignment.assignments[1:],
    )

    with pytest.raises(ValueError, match="cover the outer-plan universe"):
        verify_fold_assignment(
            truncated, outer_plan=outer, nested=nested, groups=groups
        )


def test_member_assignment_rejects_test_fold_as_inner_context() -> None:
    """A compound cannot be both outer test and inner training in one context."""
    with pytest.raises(ValueError, match="outer test fold"):
        MemberAssignment(
            compound_id="CMPD_000001",
            component_id="group_0001",
            outer_fold_id="fold_01",
            inner_fold_ids=(("fold_01", "fold_02"),),
        )


def test_assignment_payload_is_json_serializable() -> None:
    """The persisted payload must round-trip through JSON without loss."""
    import json

    groupings = _cohort()
    outer, nested, groups = _plans(groupings)
    assignment = build_fold_assignment(
        outer_plan=outer, nested=nested, groups=groups, seed=SEED
    )

    payload = json.loads(json.dumps(assignment.payload(), sort_keys=True))

    assert payload["plan_id"] == "cdk2_outer_5fold"
    assert payload["seed"] == SEED
    assert len(payload["members"]) == 123
    assert set(payload["members"][0]) == {
        "compound_id",
        "component_id",
        "outer_test_fold_id",
        "inner_fold_ids",
    }
