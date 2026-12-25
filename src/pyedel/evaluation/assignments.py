"""Persistable, verifiable member-to-fold assignments for one grouped split.

The assignment is derived data. It records which component a compound belongs
to, which outer fold holds it as a test member, and which inner fold contains it
inside each of the other outer folds' training sets. It never creates or edits a
split; a later execution phase replays an approved split instead of recomputing
one.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

from pyedel.evaluation._validation import is_of_type
from pyedel.evaluation.contracts import LeakageGroup
from pyedel.evaluation.nested import NestedEvaluationPlan
from pyedel.modeling.contracts import FoldPlan


__all__ = [
    "FoldAssignment",
    "MemberAssignment",
    "build_fold_assignment",
    "verify_fold_assignment",
]


def _require_text(field_name: str, value: str) -> str:
    """Validate one non-empty whitespace-free identifier."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be non-empty without surrounding whitespace."
        )
    return value


def _outer_test_members(outer_plan: FoldPlan) -> dict[str, str]:
    """Map every compound to the outer fold where it is a test member."""
    mapping: dict[str, str] = {}
    for fold in outer_plan.folds:
        for compound in fold.validation_compounds:
            if compound.compound_id in mapping:
                raise ValueError(
                    "a compound may be an outer test member in only one fold."
                )
            mapping[compound.compound_id] = fold.fold_id
    return mapping


def _inner_membership(
    nested: NestedEvaluationPlan,
) -> dict[tuple[str, str], str]:
    """Map (outer context fold, compound) to its inner fold identifier."""
    mapping: dict[tuple[str, str], str] = {}
    for item in nested.folds:
        context = item.outer_fold.fold_id
        for fold in item.inner_plan.folds:
            for compound in fold.validation_compounds:
                key = (context, compound.compound_id)
                if key in mapping:
                    raise ValueError(
                        "an inner plan must assign each compound to one fold."
                    )
                mapping[key] = fold.fold_id
    return mapping


def _component_map(groups: tuple[LeakageGroup, ...]) -> dict[str, str]:
    """Map every compound to its leakage component identifier."""
    mapping: dict[str, str] = {}
    for group in groups:
        for compound in group.compounds:
            if compound.compound_id in mapping:
                raise ValueError(
                    "a compound must belong to exactly one leakage component."
                )
            mapping[compound.compound_id] = group.group_id
    return mapping


@dataclass(frozen=True, slots=True, kw_only=True)
class MemberAssignment:
    """One compound's frozen component, outer test fold, and inner memberships."""

    compound_id: str
    component_id: str
    outer_fold_id: str
    inner_fold_ids: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        """Validate identifiers, inner-context uniqueness, and ordering."""
        _require_text("compound_id", self.compound_id)
        _require_text("component_id", self.component_id)
        _require_text("outer_fold_id", self.outer_fold_id)
        if not is_of_type(self.inner_fold_ids, tuple):
            raise ValueError("inner_fold_ids must be a tuple.")
        for pair in self.inner_fold_ids:
            if not is_of_type(pair, tuple) or len(pair) != 2:
                raise ValueError(
                    "every inner_fold_ids item must be a "
                    "(context_fold_id, inner_fold_id) pair."
                )
            _require_text("context_fold_id", pair[0])
            _require_text("inner_fold_id", pair[1])
        contexts = tuple(pair[0] for pair in self.inner_fold_ids)
        if len(set(contexts)) != len(contexts):
            raise ValueError("inner_fold_ids must not repeat an outer context fold.")
        if contexts != tuple(sorted(contexts)):
            raise ValueError(
                "inner_fold_ids must be ordered by context fold identifier."
            )
        if self.outer_fold_id in set(contexts):
            raise ValueError(
                "the outer test fold cannot also hold the compound as an "
                "inner training member."
            )

    def record(self) -> dict[str, object]:
        """Return one deterministic, serialization-ready record."""
        return {
            "compound_id": self.compound_id,
            "component_id": self.component_id,
            "outer_test_fold_id": self.outer_fold_id,
            "inner_fold_ids": [
                {"context_fold_id": context, "inner_fold_id": inner}
                for context, inner in self.inner_fold_ids
            ],
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class FoldAssignment:
    """Frozen member-to-fold assignment for one approved grouped split."""

    plan_id: str
    seed: int
    assignments: tuple[MemberAssignment, ...]

    def __post_init__(self) -> None:
        """Validate plan identity, seed, ordering, and member uniqueness."""
        _require_text("plan_id", self.plan_id)
        if (
            not is_of_type(self.seed, int)
            or isinstance(self.seed, bool)
            or not 0 <= self.seed < 2**32
        ):
            raise ValueError("seed must be an integer in [0, 2**32).")
        if not is_of_type(self.assignments, tuple) or not self.assignments:
            raise ValueError("assignments must be a non-empty tuple.")
        if not all(
            map(lambda item: is_of_type(item, MemberAssignment), self.assignments)
        ):
            raise ValueError("Every assignments item must be a MemberAssignment.")

        compound_ids = tuple(map(lambda item: item.compound_id, self.assignments))
        if len(set(compound_ids)) != len(compound_ids):
            raise ValueError("assignments must not contain duplicate compounds.")
        if compound_ids != tuple(sorted(compound_ids)):
            raise ValueError("assignments must be ordered by compound identifier.")

    def __len__(self) -> int:
        """Return the number of assigned compounds."""
        return len(self.assignments)

    def records(self) -> tuple[dict[str, object], ...]:
        """Return every assignment as a deterministic record."""
        return tuple(item.record() for item in self.assignments)

    def payload(self) -> dict[str, object]:
        """Return the canonical, serialization-ready assignment payload."""
        return {
            "plan_id": self.plan_id,
            "seed": self.seed,
            "members": [item.record() for item in self.assignments],
        }

    def fingerprint(self) -> str:
        """Return the SHA-256 digest of the canonical assignment payload."""
        return hashlib.sha256(
            json.dumps(self.payload(), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    def outer_test_compounds(self) -> dict[str, tuple[str, ...]]:
        """Return assigned outer-test compounds per fold, deterministically."""
        folds: dict[str, list[str]] = {}
        for item in self.assignments:
            folds.setdefault(item.outer_fold_id, []).append(item.compound_id)
        return {
            fold_id: tuple(sorted(compound_ids))
            for fold_id, compound_ids in sorted(folds.items())
        }

    def component_fold_pairs(self) -> dict[str, set[tuple[str, str | None]]]:
        """Return each component's observed (context fold, inner fold) pairs."""
        observed: dict[str, set[tuple[str, str | None]]] = {}
        for item in self.assignments:
            observed.setdefault(item.component_id, set()).add(
                (item.outer_fold_id, None)
            )
            for context, inner in item.inner_fold_ids:
                observed[item.component_id].add((context, inner))
        return observed


def build_fold_assignment(
    *,
    outer_plan: FoldPlan,
    nested: NestedEvaluationPlan,
    groups: tuple[LeakageGroup, ...],
    seed: int,
) -> FoldAssignment:
    """Derive the frozen member-to-fold assignment and verify its invariants."""
    if not is_of_type(outer_plan, FoldPlan):
        raise ValueError("outer_plan must be a FoldPlan.")
    if not is_of_type(nested, NestedEvaluationPlan):
        raise ValueError("nested must be a NestedEvaluationPlan.")
    if not is_of_type(groups, tuple) or not groups:
        raise ValueError("groups must be a non-empty tuple.")
    if not all(map(lambda group: is_of_type(group, LeakageGroup), groups)):
        raise ValueError("Every groups item must be a LeakageGroup.")

    components = _component_map(groups)
    outer_of = _outer_test_members(outer_plan)
    inner_of = _inner_membership(nested)

    if set(outer_of) != set(components):
        raise ValueError(
            "outer plan universe must equal the grouped compound universe."
        )

    assignments = tuple(
        MemberAssignment(
            compound_id=compound_id,
            component_id=components[compound_id],
            outer_fold_id=outer_of[compound_id],
            inner_fold_ids=tuple(
                sorted(
                    (context, inner)
                    for (context, member), inner in inner_of.items()
                    if member == compound_id
                )
            ),
        )
        for compound_id in sorted(outer_of)
    )
    assignment = FoldAssignment(
        plan_id=outer_plan.plan_id,
        seed=seed,
        assignments=assignments,
    )
    verify_fold_assignment(
        assignment, outer_plan=outer_plan, nested=nested, groups=groups
    )
    return assignment


def verify_fold_assignment(
    assignment: FoldAssignment,
    *,
    outer_plan: FoldPlan,
    nested: NestedEvaluationPlan,
    groups: tuple[LeakageGroup, ...],
) -> None:
    """Re-check every coverage and leakage invariant of one assignment."""
    if not is_of_type(assignment, FoldAssignment):
        raise ValueError("assignment must be a FoldAssignment.")
    if assignment.plan_id != outer_plan.plan_id:
        raise ValueError("assignment plan_id does not match the outer plan.")

    components = _component_map(groups)
    outer_of = _outer_test_members(outer_plan)
    inner_of = _inner_membership(nested)

    assigned = {item.compound_id for item in assignment.assignments}
    if assigned != set(outer_of):
        raise ValueError("assignment must cover the outer-plan universe exactly once.")

    declared_contexts = {item.outer_fold.fold_id for item in nested.folds}
    for item in assignment.assignments:
        if item.component_id != components[item.compound_id]:
            raise ValueError(
                f"{item.compound_id}: component_id {item.component_id!r} does "
                f"not match the grouping component "
                f"{components[item.compound_id]!r}."
            )
        if item.outer_fold_id != outer_of[item.compound_id]:
            raise ValueError(
                f"{item.compound_id}: outer_fold_id does not match the outer plan."
            )
        expected_contexts = declared_contexts - {item.outer_fold_id}
        contexts = {context for context, _inner in item.inner_fold_ids}
        if contexts != expected_contexts:
            raise ValueError(
                f"{item.compound_id}: inner contexts {sorted(contexts)} do not "
                f"equal the expected training contexts "
                f"{sorted(expected_contexts)}."
            )
        for context, inner in item.inner_fold_ids:
            if inner_of.get((context, item.compound_id)) != inner:
                raise ValueError(
                    f"{item.compound_id}: inner fold {inner!r} does not match "
                    f"the nested plan in context {context!r}."
                )

    for component_id, pairs in assignment.component_fold_pairs().items():
        outer_folds = {pair[0] for pair in pairs if pair[1] is None}
        if len(outer_folds) != 1:
            raise ValueError(
                f"{component_id}: component appears as outer test in "
                f"{sorted(outer_folds)}."
            )
        per_context: dict[str, set[str]] = {}
        for context, inner in pairs:
            if inner is None:
                continue
            per_context.setdefault(context, set()).add(inner)
        split = {
            context: sorted(inner)
            for context, inner in per_context.items()
            if len(inner) > 1
        }
        if split:
            raise ValueError(f"{component_id}: component crosses inner folds {split}.")
