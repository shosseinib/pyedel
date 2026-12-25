"""Unit tests for RDKit-backed ligand feature projection."""

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import cast

import pytest

pytest.importorskip(
    "rdkit",
    reason="RDKit projection tests require the optional cheminformatics dependency.",
    exc_type=ImportError,
)
pytestmark = pytest.mark.optional_dependency

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors

from pyedel.data.compounds import CompoundIdentity
from pyedel.features.foundation_projection import (
    FeatureProjectionError,
    FoundationLigandValues,
    project_supplied_foundation_ligand,
)
from pyedel.features.rdkit_projection import (
    DescriptorCalculator,
    project_rdkit_foundation8,
    project_rdkit_legacy14,
)
from pyedel.features.representations import (
    FOUNDATION8_V1,
    LEGACY14_V1,
    FeatureSourceKind,
)
from tools.testing import approx


# Independent RDKit oracle: do not use the production descriptor mapping.
def _descriptor(name: str) -> Callable[[Chem.Mol], float | int]:
    return cast(Callable[[Chem.Mol], float | int], getattr(Descriptors, name))


_read_smiles = cast(Callable[[str], Chem.Mol | None], getattr(Chem, "MolFromSmiles"))
_write_block = cast(Callable[[Chem.Mol], str], getattr(Chem, "MolToMolBlock"))
_charge = cast(Callable[[Chem.Mol], int], getattr(Chem.rdmolops, "GetFormalCharge"))
_stereocenters = cast(
    Callable[[Chem.Mol], int], getattr(rdMolDescriptors, "CalcNumAtomStereoCenters")
)


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="caffeine",
    )


def _mol() -> Chem.Mol:
    mol = _read_smiles("Cn1c(=O)c2c(ncn2C)n(C)c1=O")
    assert mol is not None
    return mol


def test_rdkit_foundation8_follows_schema_order() -> None:
    mol = _mol()
    vector = project_rdkit_foundation8(compound=_compound(), mol=mol)

    assert vector.schema is FOUNDATION8_V1
    assert vector.values == approx(
        (
            _descriptor("MolWt")(mol),
            _descriptor("MolLogP")(mol),
            _descriptor("TPSA")(mol),
            _descriptor("NumHAcceptors")(mol),
            _descriptor("NumHDonors")(mol),
            _descriptor("NumRotatableBonds")(mol),
            _descriptor("NumAromaticRings")(mol),
            _descriptor("HeavyAtomCount")(mol),
        )
    )
    assert vector.provenance.source_kind is FeatureSourceKind.COMPUTED
    assert vector.provenance.method_id == "rdkit_foundation8_v1"


def test_rdkit_legacy14_reproduces_historical_descriptor_values() -> None:
    mol = _mol()
    historical_values = (
        _descriptor("MolWt")(mol),
        _descriptor("TPSA")(mol),
        _descriptor("NumHAcceptors")(mol),
        _descriptor("NumHDonors")(mol),
        _descriptor("MolLogP")(mol),
        _descriptor("NumRotatableBonds")(mol),
        _descriptor("NumAromaticRings")(mol),
        _descriptor("HeavyAtomCount")(mol),
        _descriptor("MolMR")(mol),
        _charge(mol),
        _descriptor("RingCount")(mol),
        _descriptor("FractionCSP3")(mol),
        _descriptor("EState_VSA1")(mol),
        _stereocenters(mol),
    )
    vector = project_rdkit_legacy14(compound=_compound(), mol=mol)

    assert vector.schema is LEGACY14_V1
    assert vector.values == approx(historical_values)


def test_rdkit_projection_does_not_mutate_caller_molecule() -> None:
    mol = _mol()
    before = _write_block(mol)
    mol.SetProp("caller_property", "preserve-me")

    project_rdkit_legacy14(compound=_compound(), mol=mol)

    assert _write_block(mol) == before
    assert mol.GetProp("caller_property") == "preserve-me"


def test_legacy_stereocenter_valueerror_falls_back_to_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pyedel.features import rdkit_projection

    def _raise(_: Chem.Mol) -> int:
        raise ValueError("fixture stereochemistry failure")

    monkeypatch.setattr(
        rdkit_projection.rdMolDescriptors,
        "CalcNumAtomStereoCenters",
        _raise,
    )

    vector = project_rdkit_legacy14(compound=_compound(), mol=_mol())

    assert vector.values[-1] == 0


def test_supplied_and_rdkit_foundation_vectors_keep_distinct_provenance() -> None:
    rdkit_vector = project_rdkit_foundation8(
        compound=_compound(),
        mol=_mol(),
        source_reference="RDKit fixture molecule",
    )
    values = rdkit_vector.values
    supplied_vector = project_supplied_foundation_ligand(
        compound=_compound(),
        values=FoundationLigandValues(
            molecular_weight=float(values[0]),
            alogp=float(values[1]),
            polar_surface_area=float(values[2]),
            hydrogen_bond_acceptor_count=int(values[3]),
            hydrogen_bond_donor_count=int(values[4]),
            rotatable_bond_count=int(values[5]),
            aromatic_ring_count=int(values[6]),
            heavy_atom_count=int(values[7]),
        ),
        source_reference="supplied fixture",
    )

    assert supplied_vector.values == rdkit_vector.values
    assert supplied_vector.provenance != rdkit_vector.provenance
    assert supplied_vector.provenance.source_kind is FeatureSourceKind.SUPPLIED_DATA
    assert rdkit_vector.provenance.source_kind is FeatureSourceKind.COMPUTED


def test_rdkit_projection_rejects_non_molecule_input() -> None:
    with pytest.raises(FeatureProjectionError, match="RDKit Mol"):
        project_rdkit_foundation8(
            compound=_compound(),
            mol=cast(Chem.Mol, "not-a-molecule"),
        )


def test_rdkit_descriptor_failure_is_projection_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pyedel.features import rdkit_projection

    def _raise(_: Chem.Mol) -> float:
        raise RuntimeError("fixture descriptor failure")

    monkeypatch.setattr(
        rdkit_projection,
        "_DESCRIPTOR_CALCULATORS",
        MappingProxyType(
            {
                **cast(
                    Mapping[str, DescriptorCalculator],
                    getattr(rdkit_projection, "_DESCRIPTOR_CALCULATORS"),
                ),
                "molecular_weight": _raise,
            }
        ),
    )

    with pytest.raises(FeatureProjectionError, match="descriptor calculation"):
        project_rdkit_foundation8(compound=_compound(), mol=_mol())
