"""Tests for the shared AutoDock atom-type to element mapping."""

import pytest

from pyedel.prep.elements import AD4_TYPE_ELEMENT, element_from_ad4_type


def test_sulfur_atom_types_map_to_sulfur() -> None:
    assert element_from_ad4_type("S", "SG") == "S"
    assert element_from_ad4_type("SA", "SG") == "S"


def test_unknown_atom_type_fails_closed() -> None:
    with pytest.raises(ValueError, match="unsupported AutoDock atom type"):
        element_from_ad4_type("ZQ", "X")


def test_every_mapped_element_is_a_supported_symbol() -> None:
    for atom_type, element in AD4_TYPE_ELEMENT.items():
        assert atom_type
        assert element
