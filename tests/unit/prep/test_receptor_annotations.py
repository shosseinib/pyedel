"""Keep the receptor residue-ordering type contract resolvable at runtime."""

import importlib
from collections.abc import Callable
from pathlib import Path
from typing import TextIO, cast, get_type_hints

import pytest

from pyedel.prep.contracts import AtomRecord, ReceptorPreparationRequest, ResidueKey


@pytest.mark.optional_dependency
def test_residue_ordering_annotation_uses_canonical_residue_key() -> None:
    pytest.importorskip("prody")
    module = importlib.import_module("pyedel.prep.receptor")
    hints = get_type_hints(getattr(module, "_ordered_residues"))
    assert hints["return"] == tuple[tuple[ResidueKey, str], ...]


@pytest.mark.optional_dependency
def test_unresolved_altloc_stops_before_backend(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("prody")
    from pyedel.prep import receptor

    source = tmp_path / "source.cif"
    source.touch()
    workspace = tmp_path / "work"
    atoms = tuple(
        AtomRecord(
            chain="A",
            resseq=1,
            resname="ALA",
            name="CB",
            element="C",
            x=x,
            y=0.0,
            z=0.0,
            altloc=label,
            occupancy=0.5,
        )
        for label, x in (("A", 0.0), ("B", 2.0))
    )

    def read_atoms(_source: str, _chain: str) -> tuple[AtomRecord, ...]:
        return atoms

    monkeypatch.setattr(receptor, "_read_cif_atoms", read_atoms)
    monkeypatch.setattr(
        receptor, "_available_templates", lambda: pytest.fail("backend reached")
    )
    request = ReceptorPreparationRequest(
        receptor_id="1ABCA",
        source_cif=str(source),
        chain="A",
        template_policy="test",
    )
    expectations = receptor.ReceptorExpectations(
        receptor_id="1ABCA",
        chain="A",
        residue_count=1,
    )
    with pytest.raises(ValueError, match="unresolved alternate-location"):
        receptor.prepare_receptor(
            request,
            workspace=workspace,
            expectations=expectations,
        )
    assert tuple(workspace.iterdir()) == ()


@pytest.mark.optional_dependency
@pytest.mark.parametrize("source_kind", ("pdb", "cif"))
def test_empty_parser_result_preserves_failure(
    source_kind: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent parsed structure retains the established AttributeError."""
    pytest.importorskip("prody")
    module = importlib.import_module("pyedel.prep.receptor")

    def empty_pdb(source: str, *, altloc: str) -> None:
        assert source
        assert altloc == "all"

    def empty_cif(stream: TextIO, *, altloc: str) -> None:
        assert stream.read() == ""
        assert altloc == "all"

    monkeypatch.setattr(module, "_parse_pdb", empty_pdb)
    monkeypatch.setattr(module, "_parse_cif", empty_cif)
    source = tmp_path / f"empty.{source_kind}"
    source.write_text("")
    reader_name = "_read_pdb_atoms" if source_kind == "pdb" else "_read_cif_atoms"
    reader = cast(Callable[[str, str], object], getattr(module, reader_name))
    with pytest.raises(
        AttributeError, match="'NoneType' object has no attribute 'select'"
    ):
        reader(str(source), "A")
