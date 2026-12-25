"""Regression tests for the receptor-specific validation contracts."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from pyedel.prep.contracts import (
    AltlocPolicy,
    AltlocSelection,
    AtomRecord,
    PreparationCheck,
    PreparationProvenance,
    PreparationStatus,
    ReceptorPreparationRequest,
    ResidueTemplateAssignment,
)
from pyedel.prep.mapping import map_prepared_to_source

pytestmark = pytest.mark.optional_dependency


pytest.importorskip("prody")
from pyedel.prep import receptor  # noqa: E402


def _atom(resseq: int = 4, resname: str = "ALA", name: str = "CA") -> AtomRecord:
    return AtomRecord(
        chain="A",
        resseq=resseq,
        resname=resname,
        name=name,
        element="C",
        x=0.0,
        y=0.0,
        z=0.0,
    )


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        (0.0, 0.0, PreparationStatus.PASS),
        (0.01, 0.0, PreparationStatus.PASS),
        (0.0101, 0.0, PreparationStatus.FAIL),
        (1.0, 0.0, PreparationStatus.FAIL),
        (0.008, 0.008, PreparationStatus.FAIL),
        (float("nan"), 0.0, PreparationStatus.FAIL),
        (float("inf"), 0.0, PreparationStatus.FAIL),
    ],
)
def test_r7_checks_absolute_euclidean_displacement(
    x: float, y: float, expected: PreparationStatus
) -> None:
    source = (_atom(),)
    prepared = (replace(source[0], x=x, y=y),)
    check = receptor._validate_heavy_coordinates(  # pyright: ignore[reportPrivateUsage]
        source, prepared, map_prepared_to_source(source, prepared), 0.01
    )
    assert check.check_id == "R7"
    assert check.status == expected


def test_r7_allows_reordering_and_added_hydrogen() -> None:
    source = (_atom(), _atom(name="CB"))
    hydrogen = replace(source[0], name="H", element="H")
    prepared = (source[1], hydrogen, source[0])
    check = receptor._validate_heavy_coordinates(  # pyright: ignore[reportPrivateUsage]
        source, prepared, map_prepared_to_source(source, prepared), 0.01
    )
    assert check.status == PreparationStatus.PASS


@pytest.mark.parametrize("kind", ["deletion", "duplicate", "element", "chain"])
def test_r7_rejects_nonbijective_or_changed_identity(kind: str) -> None:
    source = (_atom(), _atom(name="CB"))
    if kind == "deletion":
        prepared = source[:1]
    elif kind == "duplicate":
        prepared = (source[0], source[0])
    elif kind == "element":
        prepared = (replace(source[0], element="N"), source[1])
    else:
        prepared = (replace(source[0], chain="B"), source[1])
    check = receptor._validate_heavy_coordinates(  # pyright: ignore[reportPrivateUsage]
        source, prepared, map_prepared_to_source(source, prepared), 0.01
    )
    assert check.status == PreparationStatus.FAIL


def _checks(
    expectations: receptor.ReceptorExpectations,
    source: tuple[AtomRecord, ...],
    prepared: tuple[AtomRecord, ...],
    templates: tuple[ResidueTemplateAssignment, ...],
) -> dict[str, PreparationCheck]:
    digest = "0" * 64
    provenance = PreparationProvenance(
        tool="meeko",
        tool_version="0.8.0",
        command=("diagnostic-only",),
        input_sha256=digest,
        output_sha256=digest,
        charge_model="gasteiger",
        created_utc="2026-11-26T00:00:00Z",
        templates={item.residue.label: item.template_key for item in templates},
        decisions={},
    )
    return {
        check.check_id: check
        for check in receptor._validate(  # pyright: ignore[reportPrivateUsage]
            expectations=expectations,
            source=source,
            prepared_atoms=prepared,
            mapping=map_prepared_to_source(source, prepared),
            templates=templates,
            altloc=AltlocSelection(
                policy=AltlocPolicy.OCCUPANCY_COMPATIBILITY,
                choices=(),
                override_events=(),
                short_contacts=(),
            ),
            provenance=provenance,
            source_sha256=digest,
            charge_sum=1.0,
            pdbqt_atoms=({"atom_type": "C"},),
        )
    }


def _template(atom: AtomRecord, key: str) -> ResidueTemplateAssignment:
    return ResidueTemplateAssignment(
        residue=atom.residue,
        resname=atom.resname,
        template_key=key,
        reason="synthetic regression fixture",
    )


def test_generic_receptor_has_no_cdk2_requirements() -> None:
    source = (_atom(), _atom(132))
    expectations = receptor.ReceptorExpectations(
        receptor_id="1ABCA",
        chain="A",
        residue_count=2,
    )
    templates = (_template(source[0], "NALA"), _template(source[1], "CALA"))
    shifted = (replace(source[0], x=1.0), source[1])
    checks = _checks(expectations, source, shifted, templates)
    assert checks["R3"].status == PreparationStatus.PASS
    assert checks["R5"].status == PreparationStatus.PASS
    assert checks["R7"].status == PreparationStatus.FAIL
    unchanged = _checks(expectations, source, source, templates)
    assert all(check.status == PreparationStatus.PASS for check in unchanged.values())


@pytest.mark.parametrize(
    ("name", "template_key", "expected"),
    [
        ("THR", "THR", PreparationStatus.PASS),
        ("ALA", "ALA", PreparationStatus.FAIL),
        ("TPO", "TPO", PreparationStatus.FAIL),
    ],
)
def test_explicit_thr_requirement_is_preserved(
    name: str, template_key: str, expected: PreparationStatus
) -> None:
    source = (_atom(160, name), _atom(161, "HIS"))
    templates = (_template(source[0], template_key), _template(source[1], "HIE"))
    expectations = receptor.ReceptorExpectations(
        receptor_id="1ABCA",
        chain="A",
        residue_count=2,
        unmodified_threonine_residue=160,
        histidine_template="HIE",
    )
    checks = _checks(expectations, source, source, templates)
    assert checks["R3"].status == expected
    assert checks["R5"].status == PreparationStatus.PASS


@pytest.mark.parametrize(
    ("name", "template_key", "expected"),
    [
        ("TPO", "TPO", PreparationStatus.PASS),
        ("TPO", "THR", PreparationStatus.FAIL),
        ("THR", "TPO", PreparationStatus.FAIL),
    ],
)
def test_explicit_tpo_requirement_is_preserved(
    name: str, template_key: str, expected: PreparationStatus
) -> None:
    residue = _atom(160, name)
    atoms = ("N", "CA", "C", "O", "CB", "CG2", "OG1", "P", "O1P", "O2P", "O3P")
    source = (
        *(
            replace(residue, name=atom, element=atom[0], x=float(i))
            for i, atom in enumerate(atoms)
        ),
        _atom(161, "HIS"),
    )
    templates = (_template(residue, template_key), _template(source[-1], "HIE"))
    expectations = receptor.ReceptorExpectations(
        receptor_id="1ABCA",
        chain="A",
        residue_count=2,
        tpo_residue=160,
        histidine_template="HIE",
    )
    checks = _checks(expectations, source, source, templates)
    assert checks["R3"].status == expected


def test_explicit_histidine_requirement_rejects_wrong_template() -> None:
    source = (_atom(4, "HIS"),)
    templates = (_template(source[0], "HID"),)
    generic = receptor.ReceptorExpectations(
        receptor_id="1ABCA",
        chain="A",
        residue_count=1,
    )
    explicit = replace(generic, histidine_template="HIE")
    assert (
        _checks(generic, source, source, templates)["R5"].status
        == PreparationStatus.PASS
    )
    assert (
        _checks(explicit, source, source, templates)["R5"].status
        == PreparationStatus.FAIL
    )


@pytest.mark.parametrize("tolerance", [0.0, -0.01, float("nan"), float("inf")])
def test_invalid_tolerance_is_rejected(tolerance: float) -> None:
    with pytest.raises(ValueError, match="tolerance"):
        receptor.ReceptorExpectations(
            receptor_id="1ABCA",
            chain="A",
            residue_count=1,
            tolerance=tolerance,
        )


def test_conflicting_threonine_requirements_are_rejected() -> None:
    with pytest.raises(ValueError, match="either TPO or unmodified threonine"):
        receptor.ReceptorExpectations(
            receptor_id="1ABCA",
            chain="A",
            residue_count=1,
            tpo_residue=160,
            unmodified_threonine_residue=160,
        )


@pytest.mark.parametrize("shift", (0.0, 1.0))
def test_prepare_receptor_applies_r7_to_backend_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shift: float
) -> None:
    source_path = tmp_path / "source.cif"
    source_path.touch()
    source = (_atom(4), replace(_atom(132), x=6.0))

    def read_atoms(_source: str, _chain: str) -> tuple[AtomRecord, ...]:
        return source

    def run_stub(command: tuple[str, ...], _log: Path) -> None:
        monomers = {
            atom.residue.label: {
                "input_resname": atom.resname,
                "residue_template_key": atom.resname,
            }
            for atom in source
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
                x=a.x + (shift if a.resseq == 4 else 0.0),
                y=a.y,
                z=a.z,
                atom_type="C",
                charge=0.1,
            )
            for a in source
        )

    monkeypatch.setattr(receptor, "_read_cif_atoms", read_atoms)
    monkeypatch.setattr(receptor, "_available_templates", lambda: frozenset({"ALA"}))

    def engine_stub(name: str) -> str:
        return name

    monkeypatch.setattr(receptor, "_engine_script", engine_stub)
    monkeypatch.setattr(receptor, "_meeko_version", lambda: "test")
    monkeypatch.setattr(receptor, "_run", run_stub)
    monkeypatch.setattr(receptor, "_parse_pdbqt", parse_stub)
    request = ReceptorPreparationRequest(
        receptor_id="1ABCA",
        source_cif=str(source_path),
        chain="A",
        template_policy="fixture",
    )
    expectations = receptor.ReceptorExpectations(
        receptor_id="1ABCA", chain="A", residue_count=2
    )
    if shift:
        with pytest.raises(ValueError, match="R7"):
            receptor.prepare_receptor(
                request, workspace=tmp_path, expectations=expectations
            )
    else:
        result = receptor.prepare_receptor(
            request, workspace=tmp_path, expectations=expectations
        )
        assert (
            next(c for c in result.checks if c.check_id == "R7").status
            == PreparationStatus.PASS
        )


@pytest.mark.parametrize(
    ("fault", "expected"),
    [
        ("none", PreparationStatus.PASS),
        ("no_provenance", PreparationStatus.FAIL),
        ("protonated", PreparationStatus.FAIL),
        ("missing_bond", PreparationStatus.FAIL),
        ("wrong_map", PreparationStatus.FAIL),
        ("wrong_atom_type", PreparationStatus.FAIL),
        ("different_residue", PreparationStatus.FAIL),
        ("extra_displacement", PreparationStatus.FAIL),
        ("other_atom_moves", PreparationStatus.FAIL),
    ],
)
def test_r7_requires_terminal_chemistry_and_reciprocal_provenance(
    fault: str, expected: PreparationStatus
) -> None:
    source = (
        _atom(132, "LEU", "C"),
        replace(_atom(132, "LEU", "O"), x=1.0, element="O"),
        replace(_atom(132, "LEU", "OXT"), y=1.0, element="O"),
        replace(_atom(131, "ALA", "CA"), x=8.0),
    )
    output = (
        source[0],
        replace(source[1], x=0.0, y=1.0),
        replace(source[2], x=1.0, y=0.0),
        source[3],
    )
    if fault == "extra_displacement":
        output = (output[0], replace(output[1], y=1.02), *output[2:])
    elif fault == "other_atom_moves":
        output = (*output[:3], replace(output[3], x=8.02))

    # Template indices C/O/OXT are 0/1/2. Raw format preserves source order.
    def graph(*, raw: bool, protonated: bool = False) -> str:
        coords = (
            [[a.x, a.y, a.z] for a in source[:3]]
            if raw
            else [[a.x, a.y, a.z] for a in output[:3]]
        )
        return json.dumps(
            {
                "defaults": {"atom": {"z": 6, "chg": 0, "impHs": 0}, "bond": {"bo": 1}},
                "molecules": [
                    {
                        "atoms": [
                            {},
                            {"z": 8},
                            {
                                "z": 8,
                                "chg": 0 if raw or protonated else -1,
                                "impHs": int(protonated),
                            },
                            {"z": 7},
                        ],
                        "bonds": [{"atoms": [0, 1], "bo": 1 if raw else 2}]
                        + ([] if fault == "missing_bond" else [{"atoms": [0, 2]}]),
                        "conformers": [{"coords": coords}],
                    }
                ],
            }
        )

    names = ["C", "O", "OXT", "N"]
    monomer = {
        "residue_template_key": "CLEU",
        "input_resname": "ALA" if fault == "different_residue" else "LEU",
        "atom_name": names,
        "template": {
            "atom_name": names,
            "link_labels": {"3": "N-term"},
            "mol": graph(raw=False, protonated=fault == "protonated"),
        },
        "raw_rdkit_mol": graph(raw=True),
        "rdkit_mol": graph(raw=False),
        "mapidx_to_raw": {"0": 0, "1": 2, "2": 1},
        "mapidx_from_raw": {"0": 0, "1": 1 if fault == "wrong_map" else 2, "2": 1},
    }
    monomers = (
        {}
        if fault == "no_provenance"
        else {"A:132": cast(receptor._MeekoMonomer, monomer)}  # pyright: ignore[reportPrivateUsage]
    )
    records: tuple[dict[str, object], ...] = (
        dict(atom_type="C", charge=0.1),
        dict(atom_type="OA", charge=-0.531),
        dict(atom_type="O" if fault == "wrong_atom_type" else "OA", charge=-0.532),
        dict(atom_type="C", charge=0.1),
    )
    check = receptor._validate_heavy_coordinates(  # pyright: ignore[reportPrivateUsage]
        source,
        output,
        map_prepared_to_source(source, output),
        0.01,
        monomers=monomers,
        pdbqt_atoms=records,
    )
    assert check.status == expected
    if fault == "none":
        assert "name-matched max finite displacement=1.41421356 A" in check.detail
        assert "provenance-corrected max finite displacement=0 A" in check.detail
        assert "types=OA/OA (match)" in check.detail
        assert "charges(O/OXT)=-0.531/-0.532 e (different)" in check.detail
