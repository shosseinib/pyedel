"""Regression tests for target-agnostic, non-destructive normalization."""

from __future__ import annotations

import pytest
from collections.abc import Callable
from dataclasses import FrozenInstanceError
from typing import cast
from rdkit import Chem
from rdkit.Chem.rdchem import Mol

from pyedel.prep import (
    StandardizationStatus,
    standardize_smiles,
)

parse = cast(Callable[[str], Mol | None], getattr(Chem, "MolFromSmiles"))


@pytest.mark.parametrize(
    "smiles",
    [
        "CCO",
        "C[C@H](F)Cl",
        "CC(F)Cl",
        "F/C=C/F",
        "CC(=O)O",
        "CC(=O)[O-]",
        "[13CH3]C",
        "[Na+].[O-]C(=O)C",
    ],
)
def test_normalization_preserves_unchanged_structures(smiles: str) -> None:
    result = standardize_smiles(smiles)
    assert result.status is StandardizationStatus.PASS_NO_CHANGE
    assert not result.changed
    assert not result.review_reasons
    assert result.input_smiles == smiles
    assert result.canonical_input_smiles == result.normalized_smiles


def test_underspecified_stereo_is_not_assigned() -> None:
    result = standardize_smiles("CC(F)Cl")
    assert result.unassigned_stereocenters_before == 1
    assert result.unassigned_stereocenters_after == 1


def test_normalization_never_drops_salt_component() -> None:
    result = standardize_smiles("[Na+].[O-]C(=O)C")
    assert result.fragment_count_before == result.fragment_count_after == 2
    assert "[Na+]" in result.normalized_smiles


@pytest.mark.parametrize("smiles", ["", "  ", "C1CCCC", "this-is-not-smiles"])
def test_invalid_smiles_is_explicit_failure(smiles: str) -> None:
    with pytest.raises(ValueError):
        standardize_smiles(smiles)


def test_cxsmiles_enhanced_stereo_is_rejected() -> None:
    with pytest.raises(ValueError, match="CXSMILES metadata cannot be preserved"):
        standardize_smiles("C[C@H](F)Cl |&1:1|")


def test_changed_graph_requires_review(monkeypatch: pytest.MonkeyPatch) -> None:
    from pyedel.prep import standardization

    def different_graph(_mol: Mol) -> Mol | None:
        return parse("CCN")

    monkeypatch.setattr(standardization, "_normalize", different_graph)
    result = standardize_smiles("CCO")
    assert result.status is StandardizationStatus.REVIEW_REQUIRED
    assert "ISOMERIC_SMILES_CHANGED" in result.review_reasons
    assert "ATOM_OR_ISOTOPE_INVENTORY_CHANGED" in result.review_reasons


@pytest.mark.parametrize(
    ("source", "replacement", "reason"),
    [
        ("[13CH3]C", "CC", "ATOM_OR_ISOTOPE_INVENTORY_CHANGED"),
        ("CC(=O)[O-]", "CC(=O)O", "FORMAL_CHARGE_CHANGED"),
        ("CCO.[Na+]", "CCO", "FRAGMENT_COUNT_CHANGED"),
        ("C[C@H](F)Cl", "C[C@@H](F)Cl", "STEREO_SIGNATURE_CHANGED"),
        ("F/C=C/F", "F/C=C\\F", "STEREO_SIGNATURE_CHANGED"),
        ("CC(F)Cl", "C[C@H](F)Cl", "UNASSIGNED_STEREO_COUNT_CHANGED"),
    ],
)
def test_identity_changes_never_pass_automatically(
    source: str, replacement: str, reason: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pyedel.prep import standardization

    def changed(_mol: Mol) -> Mol | None:
        return parse(replacement)

    monkeypatch.setattr(standardization, "_normalize", changed)
    result = standardize_smiles(source)
    assert result.status is StandardizationStatus.REVIEW_REQUIRED
    assert reason in result.review_reasons
    assert result.input_smiles == source
    assert result.normalized_smiles


def test_real_functional_group_normalization_requires_review() -> None:
    result = standardize_smiles("C[S+2]([O-])([O-])O")
    assert result.status is StandardizationStatus.REVIEW_REQUIRED
    assert "ISOMERIC_SMILES_CHANGED" in result.review_reasons
    assert result.fragment_count_before == result.fragment_count_after == 1
    assert result.formal_charge_before == result.formal_charge_after


def test_missing_normalized_structure_fails_explicitly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pyedel.prep import standardization

    def absent(_mol: Mol) -> None:
        return None

    monkeypatch.setattr(standardization, "_normalize", absent)
    with pytest.raises(ValueError, match="returned no structure"):
        standardize_smiles("CCO")


def test_result_is_immutable() -> None:
    result = standardize_smiles("CCO")
    with pytest.raises(FrozenInstanceError):
        setattr(result, "input_smiles", "CCN")
