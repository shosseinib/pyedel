"""Focused tests for residue-template assignment."""

from __future__ import annotations

import pytest

from pyedel.prep.contracts import ResidueKey
from pyedel.prep.templates import (
    TemplatePolicy,
    assign_residue_templates,
    meeko_template_argument,
)


AVAILABLE = frozenset(
    {"NLEU", "CLEU", "HIE", "TPO", "NMET", "NPRO", "LEU", "PRO", "MET", "THR", "HIS"}
)


def _residues(*items: tuple[int, str]) -> tuple[tuple[ResidueKey, str], ...]:
    return tuple((ResidueKey(chain="A", resseq=num), name) for num, name in items)


def test_terminal_histidine_and_modified_templates() -> None:
    assignments = assign_residue_templates(
        _residues((-5, "LEU"), (60, "HIS"), (160, "TPO"), (298, "LEU")),
        available=AVAILABLE,
    )
    keys = [item.template_key for item in assignments]
    assert keys == ["NLEU", "HIE", "TPO", "CLEU"]


def test_meeko_argument_lists_only_overrides() -> None:
    assignments = assign_residue_templates(
        _residues((-2, "PRO"), (60, "HIS"), (298, "LEU")),
        available=AVAILABLE,
    )
    argument = meeko_template_argument(assignments)
    assert argument == "A:-2=NPRO,A:60=HIE,A:298=CLEU"


def test_unknown_residue_fails_closed() -> None:
    with pytest.raises(ValueError, match="no supported template"):
        assign_residue_templates(
            _residues(
                (1, "XYZ"),
            ),
            available=AVAILABLE,
        )


def test_duplicate_residue_fails() -> None:
    with pytest.raises(ValueError, match="repeat"):
        assign_residue_templates(_residues((1, "LEU"), (1, "LEU")), available=AVAILABLE)


def test_template_policy_validation() -> None:
    with pytest.raises(ValueError, match="histidine"):
        TemplatePolicy(histidine="")
