"""Explicit terminal intent is site-bound and fails closed."""

from dataclasses import replace

import pytest

from pyedel.prep import (
    AtomRecord,
    CTerminalState,
    NTerminalState,
    ResidueKey,
    TemplatePolicy,
    TerminalChemistry,
    assign_residue_templates,
    validate_terminal_atom_inventory,
)

CAP = ResidueKey(chain="A", resseq=-1)
N = ResidueKey(chain="A", resseq=2, icode="A")
C = ResidueKey(chain="A", resseq=132)
FREE = TerminalChemistry(
    n_site=N,
    c_site=C,
    n_state=NTerminalState.FREE_PROTONATED,
    c_state=CTerminalState.FREE_CARBOXYLATE,
)
ACETYL = replace(FREE, n_state=NTerminalState.N_ACETYLATED, acetyl_cap=CAP)
AVAILABLE = frozenset(
    {"ACE", "CYS", "NCYS", "ALA", "CALA", "NMET", "MET", "HIE", "NHIE"}
)


def _keys(
    chemistry: TerminalChemistry,
    residues: tuple[tuple[ResidueKey, str], ...],
    available: frozenset[str] = AVAILABLE,
) -> tuple[str, ...]:
    return tuple(
        item.template_key
        for item in assign_residue_templates(
            residues,
            available=available,
            policy=TemplatePolicy(terminal_chemistry=chemistry),
        )
    )


@pytest.mark.parametrize(
    "resname,expected", [("CYS", "NCYS"), ("MET", "NMET"), ("HIS", "NHIE")]
)
def test_free(resname: str, expected: str) -> None:
    assert _keys(FREE, ((N, resname), (C, "ALA"))) == (expected, "CALA")


def test_acetylated() -> None:
    assert _keys(ACETYL, ((CAP, "ACE"), (N, "CYS"), (C, "ALA"))) == (
        "ACE",
        "CYS",
        "CALA",
    )
    assert ACETYL.record()["n_site"] == "A:2A"


@pytest.mark.parametrize("missing", ["ACE", "CYS", "CALA"])
def test_no_fallback_acetyl(missing: str) -> None:
    with pytest.raises(ValueError, match="no supported template"):
        _keys(ACETYL, ((CAP, "ACE"), (N, "CYS"), (C, "ALA")), AVAILABLE - {missing})


def test_no_fallback_free() -> None:
    with pytest.raises(ValueError, match="no supported template"):
        _keys(FREE, ((N, "CYS"), (C, "ALA")), AVAILABLE - {"NCYS"})


@pytest.mark.parametrize(
    "residues",
    [
        ((N, "CYS"), (C, "ALA")),
        ((CAP, "ACE"), (C, "ALA"), (N, "CYS")),
        ((CAP, "ALA"), (N, "CYS"), (C, "ALA")),
        (
            (CAP, "ACE"),
            (N, "CYS"),
            (ResidueKey(chain="B", resseq=3), "ALA"),
            (C, "ALA"),
        ),
    ],
)
def test_wrong_sites(residues: tuple[tuple[ResidueKey, str], ...]) -> None:
    with pytest.raises(ValueError):
        _keys(ACETYL, residues)


def test_free_cannot_consume_cap() -> None:
    with pytest.raises(ValueError):
        _keys(FREE, ((CAP, "ACE"), (N, "CYS"), (C, "ALA")))


def test_invalid_declarations() -> None:
    with pytest.raises(ValueError):
        replace(FREE, acetyl_cap=CAP)
    with pytest.raises(ValueError):
        replace(FREE, n_state=NTerminalState.N_ACETYLATED)
    with pytest.raises(ValueError):
        replace(FREE, c_site=N)
    with pytest.raises(ValueError):
        replace(FREE, c_site=ResidueKey(chain="B", resseq=132))


def test_no_conflicting_policy() -> None:
    with pytest.raises(ValueError):
        TemplatePolicy(force_termini=False, terminal_chemistry=ACETYL)


def _atom(key: ResidueKey, resname: str, name: str, element: str) -> AtomRecord:
    return AtomRecord(
        chain=key.chain,
        resseq=key.resseq,
        icode=key.icode,
        resname=resname,
        name=name,
        element=element,
        x=0.0,
        y=0.0,
        z=0.0,
    )


ATOMS = tuple(
    _atom(key, resname, name, element)
    for key, resname, names in (
        (CAP, "ACE", (("C", "C"), ("O", "O"), ("CH3", "C"))),
        (N, "CYS", (("N", "N"), ("CA", "C"))),
        (C, "ALA", (("C", "C"), ("O", "O"), ("OXT", "O"))),
    )
    for name, element in names
)


def test_inventory() -> None:
    validate_terminal_atom_inventory(ATOMS, ACETYL)
    validate_terminal_atom_inventory(ATOMS[3:], FREE)


@pytest.mark.parametrize("index", range(len(ATOMS)))
def test_missing_atom(index: int) -> None:
    with pytest.raises(ValueError):
        validate_terminal_atom_inventory(ATOMS[:index] + ATOMS[index + 1 :], ACETYL)


def test_duplicate_atom() -> None:
    with pytest.raises(ValueError, match="inventory"):
        validate_terminal_atom_inventory(ATOMS + (ATOMS[0],), ACETYL)


def test_wrong_element() -> None:
    with pytest.raises(ValueError, match="inventory"):
        validate_terminal_atom_inventory(
            (replace(ATOMS[0], element="N"),) + ATOMS[1:], ACETYL
        )


def test_extra_cap_heavy_atom() -> None:
    with pytest.raises(ValueError, match="unexpected ACE"):
        validate_terminal_atom_inventory(
            ATOMS[:3] + (_atom(CAP, "ACE", "XX", "C"),) + ATOMS[3:], ACETYL
        )
