"""Focused tests for the deterministic altloc policy."""

from __future__ import annotations

from dataclasses import replace

import pytest

from pyedel.prep import altloc as altloc_module
from pyedel.prep.altloc import (
    count_short_contacts,
    plan_alternate_locations,
    select_alternate_locations,
    select_from_altloc_plan,
)
from pyedel.prep.contracts import AltlocPolicy, AtomRecord, ResidueKey


def _atom(
    resseq: int,
    name: str,
    *,
    altloc: str = "",
    occupancy: float = 1.0,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
    element: str = "C",
    resname: str = "LEU",
) -> AtomRecord:
    return AtomRecord(
        chain="A",
        resseq=resseq,
        resname=resname,
        name=name,
        element=element,
        x=x,
        y=y,
        z=z,
        altloc=altloc,
        occupancy=occupancy,
    )


def test_legacy_replay_occupancy_tie_uses_first_letter() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.5),
        _atom(1, "CB", altloc="B", occupancy=0.5, x=1.0),
    )
    selection = select_alternate_locations(
        atoms, policy=AltlocPolicy.OCCUPANCY_CLASH_LETTER
    )
    assert selection.labels == {"A:1": "A"}
    assert selection.override_events == ()


def test_higher_occupancy_wins() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.3),
        _atom(1, "CB", altloc="B", occupancy=0.7, x=1.0),
    )
    selection = select_alternate_locations(atoms, pocket_residues=frozenset())
    assert selection.labels == {"A:1": "B"}


def test_clash_override_switches_conformer() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.5),
        _atom(1, "CB", altloc="B", occupancy=0.5, x=6.0),
        _atom(4, "CB", x=0.5, y=1.0),
    )
    selection = select_alternate_locations(atoms, polymer_neighbors=())
    assert selection.labels == {"A:1": "B"}
    assert selection.override_events
    assert "compatibility" in selection.override_events[0]


def test_sequence_neighbours_are_not_clashes() -> None:
    atoms = (
        _atom(10, "C", x=0.0),
        _atom(11, "N", x=1.0),
    )
    assert count_short_contacts(atoms, 2.0) == ()


def test_unresolvable_clash_fails_closed() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.5),
        _atom(1, "CB", altloc="B", occupancy=0.5, x=0.6),
        _atom(4, "CB", x=0.5, y=1.0),
    )
    with pytest.raises(ValueError, match="short contacts"):
        select_alternate_locations(atoms, polymer_neighbors=())


def test_equivalent_tie_remains_unresolved() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.5),
        _atom(1, "CB", altloc="B", occupancy=0.5, x=1.0),
    )
    for ordered in (atoms, tuple(reversed(atoms))):
        with pytest.raises(ValueError, match="unresolved alternate-location"):
            select_alternate_locations(ordered, pocket_residues=frozenset())


@pytest.mark.parametrize("altloc", ("", "A"))
def test_zero_occupancy_only_option_fails(altloc: str) -> None:
    atoms = (_atom(1, "CB", altloc=altloc, occupancy=0.0),)
    for policy in (
        AltlocPolicy.OCCUPANCY_COMPATIBILITY,
        AltlocPolicy.OCCUPANCY_CLASH_LETTER,
    ):
        with pytest.raises(ValueError, match="zero-occupancy"):
            select_alternate_locations(atoms, policy=policy)


def test_supported_option_survives_zero_occupancy_alternative() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.0),
        _atom(1, "CB", altloc="B", occupancy=1.0, x=1.0),
    )
    assert select_alternate_locations(atoms).labels == {"A:1": "B"}


@pytest.mark.parametrize("occupancy", (-0.1, 1.1, float("nan"), float("inf")))
def test_invalid_occupancy_fails(occupancy: float) -> None:
    with pytest.raises(ValueError, match="invalid occupancy"):
        select_alternate_locations((_atom(1, "CB", occupancy=occupancy),))


def test_missing_heavy_atom_cannot_be_hidden_by_selection() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.6),
        _atom(1, "CB", altloc="B", occupancy=0.4, x=1.0),
        _atom(1, "CG", altloc="B", occupancy=0.4, x=2.5),
    )
    plan = plan_alternate_locations(
        atoms, origin_id="origin-1", pocket_residues=frozenset(), polymer_neighbors=()
    )
    assert select_from_altloc_plan(plan).labels == {"A:1": "B"}
    assert "incomplete heavy-atom inventory" in plan.rejected_options[0]


def test_pocket_options_preserved_with_common_origin() -> None:
    key = ResidueKey(chain="A", resseq=1)
    atoms = (
        _atom(1, "CA", occupancy=0.8, x=-2.0),
        _atom(1, "CB", altloc="A", occupancy=0.7),
        _atom(1, "CB", altloc="B", occupancy=0.3, x=1.0),
    )
    plan = plan_alternate_locations(
        atoms,
        origin_id="same-origin",
        pocket_residues=frozenset({key}),
        polymer_neighbors=(),
    )
    assert plan.origin_id == "same-origin"
    assert plan.conditional_partial_occupancy == ("A:1:CA",)
    assert tuple(option.label for option in plan.groups[0].options) == ("A", "B")
    with pytest.raises(ValueError, match="unresolved alternate-location"):
        select_from_altloc_plan(plan)
    with pytest.raises(ValueError, match="unresolved alternate-location"):
        select_alternate_locations(
            atoms
        )  # No pocket context is not evidence of distal location.
    for label in ("A", "B"):
        selection = select_from_altloc_plan(plan, reviewed_labels={key: label})
        assert selection.labels == {"A:1": label}


def test_multi_residue_alternatives_require_observed_topology() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.7),
        _atom(1, "CB", altloc="B", occupancy=0.3, x=1.0),
        _atom(4, "CB", x=10.0),
    )
    with pytest.raises(ValueError, match="verified polymer-neighbor topology"):
        select_alternate_locations(atoms)


def test_peptide_compatibility_not_letter_correlation() -> None:
    left = ResidueKey(chain="A", resseq=1)
    right = ResidueKey(chain="A", resseq=2)
    atoms = (
        _atom(1, "C", altloc="A", occupancy=0.5, x=0.0),
        _atom(1, "CA", altloc="A", occupancy=0.5, x=-1.4),
        _atom(1, "C", altloc="B", occupancy=0.5, x=10.0),
        _atom(1, "CA", altloc="B", occupancy=0.5, x=8.6),
        _atom(2, "N", altloc="A", occupancy=0.5, x=11.3, element="N"),
        _atom(2, "CA", altloc="A", occupancy=0.5, x=12.7),
        _atom(2, "N", altloc="B", occupancy=0.5, x=1.3, element="N"),
        _atom(2, "CA", altloc="B", occupancy=0.5, x=2.7),
    )
    plan = plan_alternate_locations(
        atoms,
        origin_id="origin-2",
        pocket_residues=frozenset({left, right}),
        polymer_neighbors=((left, right),),
    )
    assert {(c.left_label, c.right_label) for c in plan.conflicts} == {
        ("A", "A"),
        ("B", "B"),
    }
    with pytest.raises(ValueError, match="unresolved alternate-location"):
        select_from_altloc_plan(plan)
    with pytest.raises(ValueError, match="no compatible option"):
        select_from_altloc_plan(plan, reviewed_labels={left: "A", right: "A"})
    assert select_from_altloc_plan(plan, reviewed_labels={left: "A"}).labels == {
        "A:1": "A",
        "A:2": "B",
    }
    assert select_from_altloc_plan(plan, reviewed_labels={left: "B"}).labels == {
        "A:1": "B",
        "A:2": "A",
    }


def test_valid_assignment_preserves_unique_choice() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.3),
        _atom(1, "CB", altloc="B", occupancy=0.7, x=1.0),
    )
    plan = plan_alternate_locations(
        atoms, origin_id="origin-1", pocket_residues=frozenset(), polymer_neighbors=()
    )
    old = select_from_altloc_plan(plan)
    new = select_from_altloc_plan(plan, policy=AltlocPolicy.VALID_ASSIGNMENT)
    assert new == replace(old, policy=AltlocPolicy.VALID_ASSIGNMENT)


def test_valid_assignment_tie_is_geometry_ordered_and_retains_options() -> None:
    atoms = (
        _atom(1, "CB", altloc="B", occupancy=0.5),
        _atom(1, "CB", altloc="A", occupancy=0.5, x=1.0),
    )
    for variant, expected in (
        (atoms, "B"),
        (tuple(reversed(atoms)), "B"),
        (tuple(replace(a, altloc="A" if a.altloc == "B" else "B") for a in atoms), "A"),
    ):
        plan = plan_alternate_locations(
            variant,
            origin_id="origin-1",
            pocket_residues=frozenset({atoms[0].residue}),
            polymer_neighbors=(),
        )
        selection = select_from_altloc_plan(plan, policy=AltlocPolicy.VALID_ASSIGNMENT)
        assert selection.labels == {"A:1": expected}
        assert "witness" in selection.choices[0].reason
        assert len(plan.groups[0].options) == 2
        assert plan.origin_id == "origin-1"


def test_valid_assignment_recovers_from_incompatible_preferences() -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.7),
        _atom(1, "CB", altloc="B", occupancy=0.3, x=10.0),
        _atom(4, "CB", altloc="A", occupancy=0.7, x=0.5),
        _atom(4, "CB", altloc="B", occupancy=0.3, x=20.0),
    )
    plan = plan_alternate_locations(
        atoms, origin_id="origin-1", pocket_residues=frozenset(), polymer_neighbors=()
    )
    with pytest.raises(ValueError, match="no compatible option"):
        select_from_altloc_plan(plan)
    selection = select_from_altloc_plan(plan, policy=AltlocPolicy.VALID_ASSIGNMENT)
    assert selection.labels == {"A:1": "A", "A:4": "B"}
    assert all("witness" in choice.reason for choice in selection.choices)
    with pytest.raises(ValueError, match="no compatible option"):
        select_from_altloc_plan(
            plan,
            policy=AltlocPolicy.VALID_ASSIGNMENT,
            reviewed_labels={atoms[0].residue: "A", atoms[2].residue: "A"},
        )


def test_valid_assignment_detects_global_infeasibility() -> None:
    # All pairs have support, but three residues cannot share only two
    # mutually exclusive positions. Propagation alone cannot decide this.
    atoms = tuple(
        _atom(resseq, "CB", altloc=label, occupancy=0.5, x=x)
        for resseq in (1, 4, 7)
        for label, x in (("A", 0.0), ("B", 10.0))
    )
    plan = plan_alternate_locations(
        atoms, origin_id="origin-1", pocket_residues=frozenset(), polymer_neighbors=()
    )
    with pytest.raises(ValueError, match="no complete compatible assignment exists"):
        select_from_altloc_plan(plan, policy=AltlocPolicy.VALID_ASSIGNMENT)


def test_valid_assignment_budget_exhaustion_is_not_infeasibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.5),
        _atom(1, "CB", altloc="B", occupancy=0.5, x=10.0),
    )
    plan = plan_alternate_locations(
        atoms, origin_id="origin-1", pocket_residues=frozenset(), polymer_neighbors=()
    )
    monkeypatch.setattr(altloc_module, "_VALID_ASSIGNMENT_MAX_NODES", 1)
    with pytest.raises(ValueError, match="search limit reached; feasibility unknown"):
        select_from_altloc_plan(plan, policy=AltlocPolicy.VALID_ASSIGNMENT)


def test_valid_assignment_requires_qualification_context() -> None:
    atoms = (_atom(1, "CB"),)
    with pytest.raises(ValueError, match="verified qualification context"):
        select_alternate_locations(atoms, policy=AltlocPolicy.VALID_ASSIGNMENT)


@pytest.mark.parametrize("label", ("", "A"))
def test_valid_assignment_does_not_bypass_zero_occupancy(label: str) -> None:
    plan = plan_alternate_locations(
        (_atom(1, "CB", altloc=label, occupancy=0.0),),
        origin_id="origin-1",
        pocket_residues=frozenset(),
        polymer_neighbors=(),
    )
    with pytest.raises(ValueError, match="zero-occupancy"):
        select_from_altloc_plan(plan, policy=AltlocPolicy.VALID_ASSIGNMENT)


def test_valid_assignment_backtracks_after_infeasible_first_branch() -> None:
    # A at the first residue leaves an arc-consistent but unsatisfiable
    # triangle. B leaves a third compatible position for each other residue.
    atoms = (
        _atom(1, "CB", altloc="A", occupancy=0.5, x=20.0),
        _atom(1, "CB", altloc="B", occupancy=0.5, x=30.0),
        *(
            _atom(resseq, "CB", altloc=label, occupancy=0.3, x=x)
            for resseq in (4, 7, 10)
            for label, x in (("A", 0.0), ("B", 10.0), ("C", 20.0))
        ),
    )
    plan = plan_alternate_locations(
        atoms, origin_id="origin-1", pocket_residues=frozenset(), polymer_neighbors=()
    )
    result = select_from_altloc_plan(plan, policy=AltlocPolicy.VALID_ASSIGNMENT)
    assert result.labels["A:1"] == "B"
    assert {result.labels[k] for k in ("A:4", "A:7", "A:10")} == {"A", "B", "C"}
