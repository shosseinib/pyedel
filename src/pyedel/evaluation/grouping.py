"""Leakage-group construction and deterministic grouped-fold planning."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation._validation import is_of_type
from pyedel.evaluation.contracts import (
    CompoundGrouping,
    GroupingAxis,
    LeakageGroup,
)
from pyedel.modeling.contracts import Fold, FoldPlan


__all__ = [
    "build_grouped_fold_plan",
    "build_leakage_groups",
]


def _compound_ids(compounds: Iterable[CompoundIdentity]) -> tuple[str, ...]:
    """Return compound IDs in supplied order."""
    return tuple(map(lambda compound: compound.compound_id, compounds))


def _seeded_key(seed: int, group: LeakageGroup) -> str:
    """Return a stable seed-dependent tie-break key for one leakage group."""
    payload = f"{seed}:{group.group_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def build_leakage_groups(
    groupings: tuple[CompoundGrouping, ...],
) -> tuple[LeakageGroup, ...]:
    """Collapse transitive must-stay-together constraints into components.

    Parameters
    ----------
    groupings : tuple of CompoundGrouping
        Non-empty collection containing each curated compound exactly once.
        Memberships sharing an axis and group ID link their compounds.

    Returns
    -------
    tuple of LeakageGroup
        Deterministically ordered connected components with assigned group IDs.

    Raises
    ------
    ValueError
        If the collection is empty, has invalid entries, or repeats a compound ID.

    Notes
    -----
    Overlapping memberships are transitive, including across grouping axes.
    The caller supplies the chemical grouping evidence. This operation does
    not compute scaffolds, fingerprints, or experimental identities.
    """
    if not is_of_type(groupings, tuple) or not groupings:
        raise ValueError("groupings must be a non-empty tuple.")
    if not all(map(lambda item: is_of_type(item, CompoundGrouping), groupings)):
        raise ValueError("Every groupings item must be a CompoundGrouping.")

    compounds_by_id = {item.compound.compound_id: item.compound for item in groupings}
    if len(compounds_by_id) != len(groupings):
        raise ValueError("groupings must contain each compound exactly once.")

    parent = {compound_id: compound_id for compound_id in compounds_by_id}

    def find(compound_id: str) -> str:
        root = compound_id
        while parent[root] != root:
            root = parent[root]
        while parent[compound_id] != compound_id:
            next_id = parent[compound_id]
            parent[compound_id] = root
            compound_id = next_id
        return root

    def union(left_id: str, right_id: str) -> None:
        left_root = find(left_id)
        right_root = find(right_id)
        if left_root == right_root:
            return
        first, second = sorted((left_root, right_root))
        parent[second] = first

    members_by_constraint: dict[tuple[GroupingAxis, str], list[str]] = {}
    for item in groupings:
        for constraint in item.constraints:
            key = (constraint.axis, constraint.group_id)
            members_by_constraint.setdefault(key, []).append(item.compound.compound_id)

    for member_ids in members_by_constraint.values():
        if len(member_ids) < 2:
            continue
        anchor = member_ids[0]
        for member_id in member_ids[1:]:
            union(anchor, member_id)

    members_by_root: dict[str, list[CompoundIdentity]] = {}
    for compound_id in sorted(compounds_by_id):
        root = find(compound_id)
        members_by_root.setdefault(root, []).append(compounds_by_id[compound_id])

    ordered_components = sorted(
        map(
            lambda compounds: tuple(
                sorted(compounds, key=lambda compound: compound.compound_id)
            ),
            members_by_root.values(),
        ),
        key=lambda compounds: tuple(
            map(lambda compound: compound.compound_id, compounds)
        ),
    )
    return tuple(
        LeakageGroup(
            group_id=f"group_{index:04d}",
            compounds=compounds,
        )
        for index, compounds in enumerate(ordered_components, start=1)
    )


def build_grouped_fold_plan(
    groupings: tuple[CompoundGrouping, ...],
    *,
    n_splits: int,
    seed: int,
    plan_id: str,
) -> FoldPlan:
    """Allocate indivisible leakage groups to approximately balanced folds.

    Parameters
    ----------
    groupings : tuple of CompoundGrouping
        One record per curated compound, with upstream grouping constraints.
    n_splits : int
        Number of folds, at least two and at most the number of independent
        leakage groups.
    seed : int
        Seed for deterministic tie-breaking between groups of equal size.
    plan_id : str
        Identifier for the resulting cross-validation plan.

    Returns
    -------
    FoldPlan
        Ordered folds with disjoint training and validation compound sets.
        Each compound is held out once, with its entire leakage group.

    Raises
    ------
    ValueError
        If the input grouping, split count, seed, or resulting plan is invalid.

    Notes
    -----
    The assignment balances compound counts approximately, not endpoint values.
    The plan cannot establish the authenticity or completeness of the supplied
    chemical grouping constraints.
    """
    if not is_of_type(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ValueError("n_splits must be an integer greater than or equal to 2.")
    if not is_of_type(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer.")

    groups = build_leakage_groups(groupings)
    if len(groups) < n_splits:
        raise ValueError(
            "n_splits cannot exceed the number of independent leakage groups."
        )

    ordered_groups = sorted(
        groups,
        key=lambda group: (
            -len(group.compounds),
            _seeded_key(seed, group),
            group.group_id,
        ),
    )
    buckets: list[list[LeakageGroup]] = [[] for _ in range(n_splits)]
    bucket_sizes = [0 for _ in range(n_splits)]
    for group in ordered_groups:
        target_index = min(
            range(n_splits),
            key=lambda index: (bucket_sizes[index], index),
        )
        buckets[target_index].append(group)
        bucket_sizes[target_index] += len(group.compounds)

    all_compounds = tuple(
        sorted(
            map(lambda item: item.compound, groupings),
            key=lambda compound: compound.compound_id,
        )
    )
    all_ids = set(_compound_ids(all_compounds))

    def build_fold(index: int, bucket: list[LeakageGroup]) -> Fold:
        validation_compounds = tuple(
            sorted(
                (compound for group in bucket for compound in group.compounds),
                key=lambda compound: compound.compound_id,
            )
        )
        validation_ids = set(_compound_ids(validation_compounds))
        training_compounds = tuple(
            filter(
                lambda compound: compound.compound_id not in validation_ids,
                all_compounds,
            )
        )
        return Fold(
            fold_id=f"fold_{index:02d}",
            training_compounds=training_compounds,
            validation_compounds=validation_compounds,
        )

    folds = tuple(
        build_fold(index, bucket) for index, bucket in enumerate(buckets, start=1)
    )

    validation_ids = {
        compound.compound_id for fold in folds for compound in fold.validation_compounds
    }
    if validation_ids != all_ids:
        raise ValueError("Grouped fold construction did not cover every compound.")
    return FoldPlan(plan_id=plan_id, folds=folds)
