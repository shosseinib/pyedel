"""Focused tests for source-to-prepared identity mapping."""

from __future__ import annotations

import pytest

from pyedel.prep.contracts import AtomRecord
from pyedel.prep.mapping import map_prepared_to_source


def _atom(resseq: int, name: str, element: str = "C") -> AtomRecord:
    return AtomRecord(
        chain="A",
        resseq=resseq,
        resname="LEU",
        name=name,
        element=element,
        x=0.0,
        y=0.0,
        z=0.0,
    )


def test_maps_by_identity_and_reports_added_hydrogen() -> None:
    source = (_atom(1, "CA"), _atom(1, "CB"))
    prepared = (_atom(1, "CA"), _atom(1, "CB"), _atom(1, "H", "H"))
    result = map_prepared_to_source(source, prepared)
    assert len(result.mappings) == 2
    assert result.unmatched_prepared == ("A:1:H",)


def test_missing_source_atom_fails() -> None:
    with pytest.raises(ValueError, match="no source atom"):
        map_prepared_to_source((_atom(1, "CA"),), (_atom(1, "CB"),))


def test_duplicate_source_identity_fails() -> None:
    with pytest.raises(ValueError, match="duplicate source"):
        map_prepared_to_source((_atom(1, "CA"), _atom(1, "CA")), (_atom(1, "CA"),))
