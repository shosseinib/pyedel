"""Regression tests for the qualification-to-preparation handoff."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple, cast

import pytest

from pyedel.prep import (
    AltlocPolicy,
    AltlocPreparationContext,
    AtomRecord,
    ReceptorPreparationRequest,
    ResidueKey,
    canonical_digest,
    file_sha256,
)

pytestmark = pytest.mark.optional_dependency
pytest.importorskip("prody")
from pyedel.prep import receptor  # noqa: E402


class _Fixture(NamedTuple):
    request: ReceptorPreparationRequest
    expectations: receptor.ReceptorExpectations
    context: AltlocPreparationContext
    atoms: tuple[AtomRecord, ...]
    calls: list[tuple[str, ...]]


def _atom(resseq: int, name: str, label: str, x: float) -> AtomRecord:
    return AtomRecord(
        chain="A",
        resseq=resseq,
        resname="ALA",
        name=name,
        element="N" if name == "N" else "C",
        x=x,
        y=0.0,
        z=0.0,
        occupancy=0.5,
        altloc=label,
    )


@pytest.fixture
def handoff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _Fixture:
    """Use opposite local labels for a geometrically compatible peptide pair."""
    source = tmp_path / "input.cif"
    source.write_text("frozen synthetic input\n")
    atoms = (
        _atom(1, "C", "A", 0.0),
        _atom(1, "CA", "A", -1.4),
        _atom(1, "C", "B", 10.0),
        _atom(1, "CA", "B", 8.6),
        _atom(2, "N", "A", 11.3),
        _atom(2, "CA", "A", 12.7),
        _atom(2, "N", "B", 1.3),
        _atom(2, "CA", "B", 2.7),
    )
    left, right = atoms[0].residue, atoms[-1].residue
    context = AltlocPreparationContext(
        origin_id="1ABC:A:A",
        source_sha256=file_sha256(source),
        chain="A",
        qualification_evidence_sha256=canonical_digest({"fixture": "review"}),
        pocket_residues=frozenset({left, right}),
        polymer_neighbors=((left, right),),
        reviewed_labels=((left, "A"),),
    )
    calls: list[tuple[str, ...]] = []

    def read_atoms(_source: str, _chain: str) -> tuple[AtomRecord, ...]:
        return atoms

    def run_stub(command: tuple[str, ...], _log: Path) -> None:
        calls.append(command)
        monomers = {
            atom.residue.label: {
                "input_resname": atom.resname,
                "residue_template_key": atom.resname,
            }
            for atom in atoms
        }
        Path(command[command.index("-j") + 1]).write_text(
            json.dumps({"monomers": monomers})
        )
        Path(command[command.index("-p") + 1]).touch()

    def parse_stub(_path: Path) -> tuple[dict[str, object], ...]:
        return tuple(
            dict(
                chain=a.chain,
                resseq=a.resseq,
                resname=a.resname,
                name=a.name,
                icode=a.icode,
                x=a.x,
                y=a.y,
                z=a.z,
                atom_type=a.element,
                charge=0.1,
            )
            for a in (*atoms[:2], *atoms[-2:])
        )

    monkeypatch.setattr(receptor, "_read_cif_atoms", read_atoms)
    monkeypatch.setattr(receptor, "_available_templates", lambda: frozenset({"ALA"}))

    def engine_stub(name: str) -> str:
        return name

    monkeypatch.setattr(receptor, "_engine_script", engine_stub)
    monkeypatch.setattr(receptor, "_meeko_version", lambda: "test")
    monkeypatch.setattr(receptor, "_run", run_stub)
    monkeypatch.setattr(receptor, "_parse_pdbqt", parse_stub)
    return _Fixture(
        ReceptorPreparationRequest(
            receptor_id="1ABCA",
            source_cif=str(source),
            chain="A",
            template_policy="fixture",
        ),
        receptor.ReceptorExpectations(receptor_id="1ABCA", chain="A", residue_count=2),
        context,
        atoms,
        calls,
    )


def test_reviewed_handoff_prepares_only_selected_atoms(
    handoff: _Fixture, tmp_path: Path
) -> None:
    result = receptor.prepare_receptor(
        handoff.request,
        workspace=tmp_path / "output",
        expectations=handoff.expectations,
        altloc_context=handoff.context,
    )
    assert result.passed
    assert len(handoff.calls) == 1
    assert result.altloc.labels == {"A:1": "A", "A:2": "B"}
    assert result.heavy_atoms == 4
    lines = [
        line
        for line in Path(result.selected_pdb_path).read_text().splitlines()
        if line.startswith("ATOM")
    ]
    assert tuple(float(line[30:38]) for line in lines) == (0.0, -1.4, 1.3, 2.7)
    decisions = result.provenance.decisions
    payload = cast(
        dict[str, object], json.loads(decisions["altloc_qualification_context"])
    )
    assert decisions["receptor_origin_id"] == handoff.context.origin_id
    assert payload["source_sha256"] == handoff.context.source_sha256
    assert payload["qualification_evidence_sha256"] == (
        handoff.context.qualification_evidence_sha256
    )
    assert payload["selected_labels"] == result.altloc.labels
    assert payload["polymer_neighbors"] == [["A:1", "A:2"]]
    assert payload["pocket_residues"] == ["A:1", "A:2"]
    assert payload["reviewed_labels"] == {"A:1": "A"}
    assert decisions["altloc_qualification_digest"] == canonical_digest(payload)
    assert "provenance-corrected max finite displacement=0 A" in next(
        check.detail for check in result.checks if check.check_id == "R7"
    )


def test_unique_assignment_is_recomputed_without_review_override(
    handoff: _Fixture, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    atoms = tuple(
        replace(
            a,
            occupancy=0.7 if (a.resseq, a.altloc) in {(1, "A"), (2, "B")} else 0.3,
        )
        for a in handoff.atoms
    )

    def read_atoms(_source: str, _chain: str) -> tuple[AtomRecord, ...]:
        return atoms

    monkeypatch.setattr(receptor, "_read_cif_atoms", read_atoms)
    context = replace(handoff.context, pocket_residues=frozenset(), reviewed_labels=())
    result = receptor.prepare_receptor(
        handoff.request,
        workspace=tmp_path / "output",
        expectations=handoff.expectations,
        altloc_context=context,
    )
    assert result.passed
    assert result.altloc.labels == {"A:1": "A", "A:2": "B"}
    assert all(
        choice.reason != "explicit reviewed option" for choice in result.altloc.choices
    )


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("no_context", "verified polymer-neighbor topology"),
        ("stale_source", "source SHA-256 mismatch"),
        ("wrong_chain", "chain mismatch"),
        ("legacy", "requires the compatibility policy"),
        ("unknown_pocket", "unknown observed pocket position"),
        ("unknown_neighbor", "invalid observed polymer-neighbor mapping"),
        ("unresolved", "unresolved alternate-location"),
        ("incompatible", "no compatible option"),
        ("unsupported_label", "unsupported reviewed option"),
        ("zero_occupancy", "unsupported reviewed option"),
    ],
)
def test_invalid_handoff_fails_before_backend(
    handoff: _Fixture,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
    message: str,
) -> None:
    context: AltlocPreparationContext | None = handoff.context
    request = handoff.request
    left, right = handoff.atoms[0].residue, handoff.atoms[-1].residue
    unknown = ResidueKey(chain="A", resseq=99)
    if fault == "no_context":
        context = None
    elif fault == "stale_source":
        Path(request.source_cif).write_text("changed input\n")
    elif fault == "wrong_chain":
        context = replace(
            context,
            chain="B",
            pocket_residues=frozenset(),
            polymer_neighbors=(),
            reviewed_labels=(),
        )
    elif fault == "legacy":
        request = replace(request, altloc_policy=AltlocPolicy.OCCUPANCY_CLASH_LETTER)
    elif fault == "unknown_pocket":
        context = replace(context, pocket_residues=frozenset({unknown}))
    elif fault == "unknown_neighbor":
        context = replace(context, polymer_neighbors=((left, unknown),))
    elif fault == "unresolved":
        context = replace(context, reviewed_labels=())
    elif fault == "incompatible":
        context = replace(context, reviewed_labels=((left, "A"), (right, "A")))
    elif fault == "unsupported_label":
        context = replace(context, reviewed_labels=((left, "X"),))
    elif fault == "zero_occupancy":
        atoms = tuple(
            replace(a, occupancy=0.0) if a.residue == left and a.altloc == "A" else a
            for a in handoff.atoms
        )

        def read_atoms(_source: str, _chain: str) -> tuple[AtomRecord, ...]:
            return atoms

        monkeypatch.setattr(receptor, "_read_cif_atoms", read_atoms)

    work = tmp_path / "output"
    with pytest.raises(ValueError, match=message):
        receptor.prepare_receptor(
            request,
            workspace=work,
            expectations=handoff.expectations,
            altloc_context=context,
        )
    assert handoff.calls == []
    assert not list(work.glob("*.pdbqt"))
    assert not list(work.glob("*_selected.pdb"))


def test_context_rejects_duplicate_review(handoff: _Fixture) -> None:
    pair = handoff.context.reviewed_labels[0]
    with pytest.raises(ValueError, match="must not repeat"):
        replace(handoff.context, reviewed_labels=(pair, pair))


def test_valid_assignment_preparation_handoff(
    handoff: _Fixture, tmp_path: Path
) -> None:
    request = replace(handoff.request, altloc_policy=AltlocPolicy.VALID_ASSIGNMENT)
    context = replace(handoff.context, reviewed_labels=())
    result = receptor.prepare_receptor(
        request,
        workspace=tmp_path / "output",
        expectations=handoff.expectations,
        altloc_context=context,
    )
    assert result.passed
    assert len(handoff.calls) == 1
    assert result.altloc.policy is AltlocPolicy.VALID_ASSIGNMENT
    assert result.altloc.labels == {"A:1": "A", "A:2": "B"}
    decisions = result.provenance.decisions
    payload = cast(
        dict[str, object], json.loads(decisions["altloc_qualification_context"])
    )
    assert payload["selection_policy"] == "valid_assignment"
    assert payload["selection_semantics"] == "screened witness; not joint occupancy"
    assert payload["selected_labels"] == result.altloc.labels
    assert payload["selection_reasons"] == {
        choice.residue.label: choice.reason for choice in result.altloc.choices
    }
    assert decisions["altloc_qualification_digest"] == canonical_digest(payload)


def test_valid_assignment_without_context_fails_before_backend(
    handoff: _Fixture, tmp_path: Path
) -> None:
    request = replace(handoff.request, altloc_policy=AltlocPolicy.VALID_ASSIGNMENT)
    with pytest.raises(ValueError, match="verified qualification context"):
        receptor.prepare_receptor(
            request,
            workspace=tmp_path / "output",
            expectations=handoff.expectations,
        )
    assert handoff.calls == []


@pytest.mark.parametrize("fault", ("source", "chain"))
def test_valid_assignment_rejects_context_identity_mismatch(
    handoff: _Fixture, tmp_path: Path, fault: str
) -> None:
    request = replace(handoff.request, altloc_policy=AltlocPolicy.VALID_ASSIGNMENT)
    if fault == "source":
        context = replace(handoff.context, source_sha256="0" * 64)
        match = "source SHA-256 mismatch"
    else:
        context = replace(
            handoff.context,
            chain="B",
            origin_id="9XYZ:B:B",
            pocket_residues=frozenset(),
            polymer_neighbors=(),
            reviewed_labels=(),
        )
        match = "chain mismatch"
    with pytest.raises(ValueError, match=match):
        receptor.prepare_receptor(
            request,
            workspace=tmp_path,
            expectations=handoff.expectations,
            altloc_context=context,
        )
    assert not handoff.calls
