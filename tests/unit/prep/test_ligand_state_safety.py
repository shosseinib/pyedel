"""Regression tests for fail-closed stereo embedding and label-independent state QC."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import TypedDict, cast

import pytest
from rdkit import Chem
from rdkit.Chem.rdchem import Mol

from pyedel.prep import ligand
from pyedel.prep.contracts import (
    AtomIdentityMapping,
    LigandPreparationRequest,
    PreparedChemicalState,
    PreparationStatus,
)

# These unit tests intentionally exercise the private preparation core.
# Limit the exception to private imports; all chemical/data types remain checked.
from pyedel.prep.ligand import _Embedded as Embedded  # pyright: ignore[reportPrivateUsage]
from pyedel.prep.ligand import _embed as embed  # pyright: ignore[reportPrivateUsage]
from pyedel.prep.ligand import _validate as validate  # pyright: ignore[reportPrivateUsage]


# Use only these documented RDKit call forms; retain the parser's failure result.
mol_from_smiles = cast(Callable[[str], Mol | None], getattr(Chem, "MolFromSmiles"))
mol_to_smiles = cast(Callable[[Mol], str], getattr(Chem, "MolToSmiles"))
mol_to_inchikey = cast(Callable[[Mol], str], getattr(Chem, "MolToInchiKey"))
formal_charge = cast(Callable[[Mol], int], getattr(Chem, "GetFormalCharge"))
remove_hs = cast(Callable[[Mol], Mol], getattr(Chem, "RemoveHs"))


def _request(smiles: str, *, label: str = "STATE") -> LigandPreparationRequest:
    molecule = mol_from_smiles(smiles)
    assert molecule is not None
    return LigandPreparationRequest(
        compound_id="CMPD_STEREO",
        state=PreparedChemicalState(
            compound_id="CMPD_STEREO",
            state_label=label,
            formal_charge=formal_charge(molecule),
            protonation_note="Input graph is a computational state hypothesis",
            tautomer_note="No tautomer enumeration performed",
            stereochemistry_note="No stereochemistry inferred from a 3D seed",
            identity_inchikey=mol_to_inchikey(molecule),
        ),
        source_smiles=smiles,
        seed=17,
    )


@pytest.mark.parametrize(
    ("smiles", "expected"),
    [
        ("CC(F)Cl", "Atom_Tetrahedral"),
        ("FC=CF", "Bond_Double"),
        ("CC(=N\\O)O", "Bond_Double"),
    ],
)
def test_undefined_stereochemistry_rejected_before_embedding(
    smiles: str, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_embedding(*_args: object, **_kwargs: object) -> None:
        pytest.fail("ETKDG must not run on an underspecified stereoisomer")

    monkeypatch.setattr(ligand.AllChem, "EmbedMolecule", no_embedding)
    with pytest.raises(ValueError, match="unspecified stereochemistry") as caught:
        embed(_request(smiles))
    assert expected in str(caught.value)


def test_smiles_entrypoint_never_writes_ambiguous_state(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unspecified stereochemistry"):
        ligand.prepare_ligand(_request("CC(F)Cl"), workspace=tmp_path)
    assert not (tmp_path / "CMPD_STEREO.sdf").exists()
    assert not (tmp_path / "CMPD_STEREO.pdbqt").exists()


@pytest.mark.parametrize("smiles", ["CCO", "C[C@H](F)Cl", "F/C=C/F", "CC(=O)O"])
def test_explicit_state_embeds_without_stereo_mutation(smiles: str) -> None:
    request = _request(smiles, label="STEREO_GENERATED_L165")
    embedded = embed(request)
    molecule = cast(Mol, getattr(embedded, "molecule"))
    assert embedded.unassigned_centres_before == 0
    assert not embedded.generated_stereo_centres
    source = mol_from_smiles(smiles)
    assert source is not None
    assert mol_to_smiles(remove_hs(molecule)) == mol_to_smiles(source)
    assert mol_to_inchikey(molecule) == request.state.identity_inchikey


def test_source_state_identity_checked_before_embedding() -> None:
    request = _request("C[C@H](F)Cl")
    opposite = mol_from_smiles("C[C@@H](F)Cl")
    assert opposite is not None
    mismatch = replace(
        request,
        state=replace(request.state, identity_inchikey=mol_to_inchikey(opposite)),
    )
    with pytest.raises(ValueError, match="InChIKey"):
        embed(mismatch)


def test_source_formal_charge_checked_before_embedding() -> None:
    request = _request("CC(=O)[O-]")
    mismatch = replace(request, state=replace(request.state, formal_charge=0))
    with pytest.raises(ValueError, match="formal charge"):
        embed(mismatch)


class _AtomTypes(TypedDict):
    element: str
    atom_type: str


def _checks(
    request: LigandPreparationRequest,
    embedded: Embedded,
    *,
    prepared_inchikey: str | None = None,
) -> dict[str, PreparationStatus]:
    molecule = cast(Mol, getattr(embedded, "molecule"))
    heavy = tuple(atom for atom in molecule.GetAtoms() if atom.GetSymbol() != "H")
    prepared_atoms: tuple[_AtomTypes, ...] = tuple(
        {"element": atom.GetSymbol(), "atom_type": atom.GetSymbol()} for atom in heavy
    )
    mapping = tuple(
        AtomIdentityMapping(
            source_index=atom.GetIdx(),
            prepared_serial=atom.GetIdx() + 1,
            name=f"A{atom.GetIdx()}",
            element=atom.GetSymbol(),
        )
        for atom in heavy
    )
    return {
        check.check_id: check.status
        for check in validate(
            request=request,
            embedded=embedded,
            prepared_atoms=prepared_atoms,
            mapping=mapping,
            prepared_inchikey=prepared_inchikey or mol_to_inchikey(molecule),
            prepared_charge=formal_charge(molecule),
            torsdof=0,
        )
    }


@pytest.mark.parametrize(
    "label", ["L165_LEGACY", "STEREO_GENERATED", "GENERATED", "ANY_STATE"]
)
def test_state_checks_do_not_depend_on_state_label(label: str) -> None:
    request = _request("CC(=O)[O-]", label=label)
    results = _checks(request, embed(request))
    for name in ("L1", "L2", "L3", "L4"):
        assert results[name] is PreparationStatus.PASS


def test_generated_label_cannot_bypass_full_inchikey_check() -> None:
    request = _request("C[C@H](F)Cl", label="GENERATED")
    opposite = mol_from_smiles("C[C@@H](F)Cl")
    assert opposite is not None
    results = _checks(
        request,
        embed(request),
        prepared_inchikey=mol_to_inchikey(opposite),
    )
    assert results["L2"] is PreparationStatus.FAIL


def test_generic_graph_check_rejects_altered_ionization_with_any_label() -> None:
    request = _request("CC(=O)O", label="ARBITRARY")
    other_request = _request("CC(=O)[O-]", label="ARBITRARY")
    results = _checks(request, embed(other_request))
    assert results["L4"] is PreparationStatus.FAIL


def test_mmff_nonconvergence_fails_before_writing_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exhausted iteration budget must not produce a docking input."""

    def exhausted(*_args: object, **_kwargs: object) -> int:
        return 1

    monkeypatch.setattr(ligand.AllChem, "MMFFOptimizeMolecule", exhausted)
    with pytest.raises(ValueError, match="did not converge within"):
        ligand.prepare_ligand(_request("CCO"), workspace=tmp_path)
    assert not (tmp_path / "CMPD_STEREO.sdf").exists()
    assert not (tmp_path / "CMPD_STEREO.pdbqt").exists()


def test_mmff_unknown_error_code_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def failed(*_args: object, **_kwargs: object) -> int:
        return -1

    monkeypatch.setattr(ligand.AllChem, "MMFFOptimizeMolecule", failed)
    with pytest.raises(ValueError, match="MMFF optimisation failed"):
        embed(_request("CCO"))
