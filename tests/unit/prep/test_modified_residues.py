"""Target-independent modified-residue identity validation."""

from dataclasses import replace

import pytest

from pyedel.prep import AtomRecord, ModifiedResidueExpectation, ResidueKey
from pyedel.prep.contracts import ResidueTemplateAssignment
from pyedel.prep.modified_residues import check_modified_residues

# Explicit fixture identities for the supported internal phosphoresidues.
NAMES = {
    "TPO": "N CA C O CB CG2 OG1 P O1P O2P O3P",
    "SEP": "N CA C O CB OG P O1P O2P O3P",
    "PTR": "N CA C O CB CG CD1 CD2 CE1 CE2 CZ OH P O1P O2P O3P",
}


def site(key: ResidueKey, name: str) -> tuple[AtomRecord, ...]:
    return tuple(
        AtomRecord(
            chain=key.chain,
            resseq=key.resseq,
            icode=key.icode,
            resname=name,
            name=atom,
            element=atom[0],
            x=0.0,
            y=0.0,
            z=0.0,
        )
        for atom in NAMES[name].split()
    )


def template(key: ResidueKey, name: str) -> ResidueTemplateAssignment:
    return ResidueTemplateAssignment(
        residue=key, resname=name, template_key=name, reason="fixture"
    )


KEYS = (
    ResidueKey(chain="A", resseq=342),
    ResidueKey(chain="A", resseq=345),
    ResidueKey(chain="A", resseq=346),
)
SITES = tuple(zip(KEYS, ("TPO", "TPO", "SEP")))
ATOMS = tuple(a for key, name in SITES for a in site(key, name))
TEMPLATES = tuple(template(key, name) for key, name in SITES)
EXPECTED = tuple(
    ModifiedResidueExpectation(residue=key, resname=name) for key, name in SITES
)


def test_multiple_sites_and_automatic_detection() -> None:
    for expected in ((), EXPECTED, EXPECTED[:1]):
        ok, detail = check_modified_residues(
            source=ATOMS, prepared=ATOMS, templates=TEMPLATES, expected=expected
        )
        assert ok
        assert all(key.label in detail for key in KEYS)
        assert "160" not in detail


@pytest.mark.parametrize("name", ("TPO", "SEP", "PTR"))
def test_supported_modified_residues_and_full_key(name: str) -> None:
    keys = (
        ResidueKey(chain="A", resseq=1, icode="A"),
        ResidueKey(chain="A", resseq=1, icode="B"),
        ResidueKey(chain="B", resseq=1, icode="A"),
    )
    atoms = tuple(a for key in keys for a in site(key, name))
    assignments = tuple(template(key, name) for key in keys)
    assert check_modified_residues(source=atoms, prepared=atoms, templates=assignments)[
        0
    ]
    assert not check_modified_residues(
        source=atoms, prepared=atoms, templates=assignments[:-1]
    )[0]


@pytest.mark.parametrize("index", (0, 1, 2))
@pytest.mark.parametrize(
    "fault",
    (
        "missing_atom",
        "duplicate_atom",
        "wrong_element",
        "wrong_identity",
        "wrong_template",
        "missing_template",
        "duplicate_template",
        "missing_source",
    ),
)
def test_each_site_fails_independently(index: int, fault: str) -> None:
    key = KEYS[index]
    source, prepared, templates = ATOMS, ATOMS, TEMPLATES
    if fault == "missing_atom":
        prepared = tuple(a for a in ATOMS if not (a.residue == key and a.name == "P"))
    elif fault == "duplicate_atom":
        prepared += (next(a for a in ATOMS if a.residue == key),)
    elif fault == "wrong_element":
        prepared = tuple(
            replace(a, element="C") if a.residue == key and a.name == "P" else a
            for a in ATOMS
        )
    elif fault == "wrong_identity":
        prepared = tuple(
            replace(a, resname="THR") if a.residue == key else a for a in ATOMS
        )
    elif fault == "wrong_template":
        templates = tuple(
            replace(t, template_key="THR") if t.residue == key else t for t in templates
        )
    elif fault == "missing_template":
        templates = tuple(t for t in templates if t.residue != key)
    elif fault == "duplicate_template":
        templates += (TEMPLATES[index],)
    elif fault == "missing_source":
        source = tuple(a for a in ATOMS if a.residue != key)
    ok, detail = check_modified_residues(
        source=source, prepared=prepared, templates=templates, expected=EXPECTED
    )
    assert not ok
    assert key.label in detail


def test_no_phosphorylation_has_no_target_specific_requirement() -> None:
    ordinary = (
        AtomRecord(
            chain="A",
            resseq=7,
            resname="ALA",
            name="CA",
            element="C",
            x=0.0,
            y=0.0,
            z=0.0,
        ),
    )
    assert check_modified_residues(source=ordinary, prepared=ordinary, templates=())[0]
    assert not check_modified_residues(
        source=ordinary, prepared=ordinary, templates=(), expected=EXPECTED
    )[0]
    assert not check_modified_residues(
        source=ordinary, prepared=ATOMS, templates=TEMPLATES
    )[0]


def test_invalid_expectations() -> None:
    with pytest.raises(ValueError, match="supported modified"):
        ModifiedResidueExpectation(residue=KEYS[0], resname="THR")
    with pytest.raises(ValueError, match="duplicate"):
        check_modified_residues(
            source=ATOMS,
            prepared=ATOMS,
            templates=TEMPLATES,
            expected=(EXPECTED[0], EXPECTED[0]),
        )
