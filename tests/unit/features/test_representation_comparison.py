"""Unit tests for internal RDKit representation comparison."""

from __future__ import annotations

from collections.abc import Callable
from typing import cast

import pytest

pytest.importorskip(
    "rdkit",
    reason="Representation comparison tests require the optional cheminformatics dependency.",
    exc_type=ImportError,
)
pytestmark = pytest.mark.optional_dependency

from rdkit import Chem

from pyedel.features.representation_comparison import (
    RepresentationFormat,
    RepresentationInput,
    StereoRelation,
    compare_representations,
)


_read_smiles = cast(Callable[[str], Chem.Mol | None], getattr(Chem, "MolFromSmiles"))
_write_block = cast(Callable[[Chem.Mol], str], getattr(Chem, "MolToMolBlock"))
_add_h = cast(Callable[[Chem.Mol], Chem.Mol], getattr(Chem, "AddHs"))


def smiles(label: str, value: str) -> RepresentationInput:
    return RepresentationInput(
        label=label,
        format=RepresentationFormat.SMILES,
        value=value,
    )


def molfile(label: str, value: str) -> RepresentationInput:
    return RepresentationInput(
        label=label,
        format=RepresentationFormat.MOLFILE,
        value=value,
    )


def test_equivalent_graph_with_different_valid_smiles_matches() -> None:
    result = compare_representations(smiles("a", "OCC"), smiles("b", "CCO"))
    assert result.graph_match is True
    assert result.heavy_atom_connectivity_match is True
    assert result.stereo_relation is StereoRelation.MATCH
    assert result.isomeric_match is True
    assert result.charge_match is True
    assert result.isotope_match is True
    assert result.component_count_match is True
    assert result.discrepancy_notes == ()


def test_assigned_opposite_stereochemistry_is_reported() -> None:
    result = compare_representations(
        smiles("a", "C[C@H](N)C(=O)O"),
        smiles("b", "C[C@@H](N)C(=O)O"),
    )
    assert result.graph_match is True
    assert result.stereo_relation is StereoRelation.OPPOSITE
    assert result.isomeric_match is False
    assert "STEREO_OPPOSITE" in result.discrepancy_notes


def test_specified_versus_unspecified_stereo_is_not_a_match() -> None:
    result = compare_representations(
        smiles("a", "C[C@H](N)C(=O)O"),
        smiles("b", "CC(N)C(=O)O"),
    )
    assert result.graph_match is True
    assert result.stereo_relation is StereoRelation.SPECIFIED_VS_UNSPECIFIED
    assert result.right.unassigned_stereocentre_count == 1
    assert "STEREO_SPECIFIED_VS_UNSPECIFIED" in result.discrepancy_notes


def test_potential_undefined_stereocentre_on_both_sides() -> None:
    result = compare_representations(
        smiles("a", "CC(N)C(=O)O"),
        smiles("b", "CC(N)C(=O)O"),
    )
    assert result.graph_match is True
    assert result.stereo_relation is StereoRelation.BOTH_UNSPECIFIED
    assert result.left.unassigned_stereocentre_count == 1
    assert "UNASSIGNED_STEREO_BOTH_SIDES" in result.discrepancy_notes


def test_extra_fragment_is_reported_as_component_difference() -> None:
    result = compare_representations(
        smiles("a", "CCO.Cl"),
        smiles("b", "CCO"),
    )
    assert result.component_count_match is False
    assert result.left.component_count == 2
    assert result.right.component_count == 1
    assert "COMPONENT_COUNT_DIFFERS" in result.discrepancy_notes
    assert result.graph_match is False


def test_changed_formal_charge_is_reported() -> None:
    result = compare_representations(
        smiles("a", "CC(=O)[O-]"),
        smiles("b", "CC(=O)O"),
    )
    assert result.charge_match is False
    assert result.left.formal_charge == -1
    assert result.right.formal_charge == 0
    assert "FORMAL_CHARGE_DIFFERS" in result.discrepancy_notes


def test_isotope_difference_is_reported_without_changing_graph() -> None:
    result = compare_representations(
        smiles("a", "[13CH3]C(=O)O"),
        smiles("b", "CC(=O)O"),
    )
    assert result.graph_match is True
    assert result.heavy_atom_connectivity_match is True
    assert result.isotope_match is False
    assert result.left.isotope_signature == ("C13",)
    assert result.right.isotope_signature == ()
    assert result.stereo_relation is StereoRelation.MATCH
    assert result.isomeric_match is False
    assert "ISOTOPE_LABELING_DIFFERS" in result.discrepancy_notes


def test_alternate_tautomeric_depiction_is_not_silently_equated() -> None:
    result = compare_representations(
        smiles("a", "Oc1ccccn1"),
        smiles("b", "O=c1cccc[nH]1"),
    )
    assert result.graph_match is False
    assert result.heavy_atom_connectivity_match is True
    assert result.stereo_relation is StereoRelation.NOT_COMPARABLE_GRAPH_DIFFERS
    assert result.discrepancy_notes == ("TAUTOMER_OR_BOND_ORDER_DIFFERS",)


def test_invalid_smiles_returns_unknown_instead_of_match() -> None:
    result = compare_representations(
        smiles("a", "not_a_smiles"),
        smiles("b", "CCO"),
    )
    assert result.left.parsed is False
    assert result.left.parse_error is not None
    assert result.graph_match is None
    assert result.stereo_relation is StereoRelation.UNKNOWN
    assert result.isomeric_match is None
    assert result.discrepancy_notes == ("PARSE_FAILED:a",)


def test_invalid_molfile_returns_unknown_instead_of_match() -> None:
    result = compare_representations(
        molfile("block", "garbage"),
        smiles("b", "CCO"),
    )
    assert result.left.parsed is False
    assert result.stereo_relation is StereoRelation.UNKNOWN
    assert result.component_count_match is None


def test_empty_representation_is_reported_as_parse_error() -> None:
    result = compare_representations(smiles("a", "   "), smiles("b", "CCO"))
    assert result.left.parsed is False
    assert result.left.parse_error == "empty representation"


def test_smiles_and_molfile_agreement() -> None:
    mol = _read_smiles("C[C@H](N)C(=O)O")
    assert mol is not None
    block = _write_block(mol)
    result = compare_representations(
        smiles("smiles", "C[C@H](N)C(=O)O"),
        molfile("molblock", block),
    )
    assert result.graph_match is True
    assert result.stereo_relation is StereoRelation.MATCH
    assert result.isomeric_match is True
    assert result.discrepancy_notes == ()


def test_element_change_is_a_graph_difference() -> None:
    result = compare_representations(smiles("a", "CCO"), smiles("b", "CCN"))
    assert result.graph_match is False
    assert result.heavy_atom_connectivity_match is False
    assert result.stereo_relation is StereoRelation.NOT_COMPARABLE_GRAPH_DIFFERS
    assert "HEAVY_ATOM_CONNECTIVITY_DIFFERS" in result.discrepancy_notes


def test_comparison_is_deterministic_and_does_not_mutate_inputs() -> None:
    left_value = "C[C@H](N)C(=O)O"
    right_value = "C[C@@H](N)C(=O)O"
    left = smiles("a", left_value)
    right = smiles("b", right_value)
    first = compare_representations(left, right)
    second = compare_representations(left, right)
    assert first == second
    assert left.value == left_value
    assert right.value == right_value
    assert left.format is RepresentationFormat.SMILES


def test_representation_input_rejects_blank_label() -> None:
    with pytest.raises(ValueError, match="label must be a non-empty string"):
        RepresentationInput(
            label="",
            format=RepresentationFormat.SMILES,
            value="CCO",
        )


def test_isotope_positions_must_match_not_only_label_counts() -> None:
    result = compare_representations(
        smiles("a", "[13CH3]CO"),
        smiles("b", "C[13CH2]O"),
    )
    assert result.graph_match is True
    assert result.left.isotope_signature == result.right.isotope_signature == ("C13",)
    assert result.isotope_match is False
    assert result.stereo_relation is StereoRelation.MATCH
    assert "ISOTOPE_LABELING_DIFFERS" in result.discrepancy_notes


def test_same_isotope_positions_do_not_depend_on_smiles_atom_order() -> None:
    result = compare_representations(
        smiles("a", "[13CH3]CO"),
        smiles("b", "OC[13CH3]"),
    )
    assert result.graph_match is True
    assert result.isotope_match is True
    assert result.isomeric_match is True
    assert result.discrepancy_notes == ()


def test_isotope_positions_are_unknown_for_different_labelled_graphs() -> None:
    result = compare_representations(
        smiles("a", "[13CH3]CO"),
        smiles("b", "[13CH3]C=O"),
    )
    assert result.graph_match is False
    assert result.isotope_match is None
    assert "ISOTOPE_POSITION_NOT_COMPARABLE" in result.discrepancy_notes


def test_assigned_stereo_disagreement_is_not_masked_by_unspecified_centre() -> None:
    result = compare_representations(
        smiles("a", "C[C@H](O)C(F)Cl"),
        smiles("b", "C[C@@H](O)C(F)Cl"),
    )
    assert result.graph_match is True
    assert result.left.assigned_stereocentre_count == 1
    assert result.left.unassigned_stereocentre_count == 1
    assert result.right.assigned_stereocentre_count == 1
    assert result.right.unassigned_stereocentre_count == 1
    assert result.stereo_relation is StereoRelation.DECLARED_STEREO_DIFFERS
    assert "DECLARED_STEREO_DIFFERS" in result.discrepancy_notes
    assert "UNASSIGNED_STEREO_BOTH_SIDES" in result.discrepancy_notes


def test_partial_stereo_inversion_is_not_called_opposite() -> None:
    result = compare_representations(
        smiles("a", "C[C@H](O)[C@H](F)Cl"),
        smiles("b", "C[C@@H](O)[C@H](F)Cl"),
    )
    assert result.graph_match is True
    assert result.left.unassigned_stereocentre_count == 0
    assert result.right.unassigned_stereocentre_count == 0
    assert result.stereo_relation is StereoRelation.DECLARED_STEREO_DIFFERS
    assert result.discrepancy_notes == ("DECLARED_STEREO_DIFFERS",)


def test_explicit_regular_hydrogens_in_molfile_are_not_tautomer_difference() -> None:
    molecule = _read_smiles("CCO")
    assert molecule is not None
    explicit_h_block = _write_block(_add_h(molecule))
    result = compare_representations(
        smiles("smiles", "CCO"),
        molfile("explicit_h_molfile", explicit_h_block),
    )
    assert result.graph_match is True
    assert result.isomeric_match is True
    assert result.stereo_relation is StereoRelation.MATCH
    assert result.discrepancy_notes == ()


def test_isotope_labelled_hydrogen_is_retained_from_molfile() -> None:
    molecule = _read_smiles("[2H]OCC")
    assert molecule is not None
    explicit_h_block = _write_block(_add_h(molecule))
    result = compare_representations(
        smiles("deuterated", "[2H]OCC"),
        molfile("molfile", explicit_h_block),
    )
    assert result.graph_match is True
    assert result.isotope_match is True
    assert result.isomeric_match is True
    assert result.left.isotope_signature == result.right.isotope_signature == ("H2",)
    assert result.discrepancy_notes == ()


def test_explicit_h_molfile_preserves_declared_tetrahedral_stereo() -> None:
    molecule = _read_smiles("C[C@H](O)F")
    assert molecule is not None
    block = _write_block(_add_h(molecule))
    result = compare_representations(
        smiles("isomeric", "C[C@H](O)F"),
        molfile("explicit_h", block),
    )
    assert result.graph_match is True
    assert result.stereo_relation is StereoRelation.MATCH
    assert result.isomeric_match is True
    assert result.discrepancy_notes == ()


def test_symmetric_atom_reordering_does_not_invent_isotope_position_difference() -> (
    None
):
    result = compare_representations(
        smiles("a", "[13CH3]CC"),
        smiles("b", "CC[13CH3]"),
    )
    assert result.graph_match is True
    assert result.isotope_match is True
    assert result.discrepancy_notes == ()


def test_cis_trans_double_bond_remains_a_declared_stereo_difference() -> None:
    result = compare_representations(
        smiles("trans", "F/C=C/F"),
        smiles("cis", "F/C=C\\F"),
    )
    assert result.graph_match is True
    assert result.stereo_relation is StereoRelation.OPPOSITE
    assert "STEREO_OPPOSITE" in result.discrepancy_notes
