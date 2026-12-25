"""RDKit-backed ligand projections into typed PyEDEL feature schemas."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import cast

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.rdchem import Mol

from pyedel.data.compounds import CompoundIdentity
from pyedel.features._validation import is_of_type
from pyedel.features.foundation_projection import FeatureProjectionError
from pyedel.features.representations import (
    FOUNDATION8_V1,
    LEGACY14_V1,
    FeatureSchema,
    FeatureSourceKind,
    FeatureValue,
    LigandFeatureVector,
    RepresentationProvenance,
)


__all__ = [
    "project_rdkit_foundation8",
    "project_rdkit_legacy14",
]


type DescriptorCalculator = Callable[[Mol], FeatureValue]


def _descriptor(name: str) -> DescriptorCalculator:
    """Bind RDKit's documented numeric descriptors despite incomplete stubs."""
    return cast(DescriptorCalculator, getattr(Descriptors, name))


def _atom_stereocenter_count(mol: Mol) -> int:
    """Preserve the historical PyEDEL fallback for stereocenter counting."""
    try:
        calculator = cast(
            Callable[[Mol], int], getattr(rdMolDescriptors, "CalcNumAtomStereoCenters")
        )
        return int(calculator(mol))
    except ValueError:
        return 0


_DESCRIPTOR_CALCULATORS: Mapping[str, DescriptorCalculator] = MappingProxyType(
    {
        "molecular_weight": _descriptor("MolWt"),
        "alogp": _descriptor("MolLogP"),
        "polar_surface_area": _descriptor("TPSA"),
        "hydrogen_bond_acceptor_count": _descriptor("NumHAcceptors"),
        "hydrogen_bond_donor_count": _descriptor("NumHDonors"),
        "rotatable_bond_count": _descriptor("NumRotatableBonds"),
        "aromatic_ring_count": _descriptor("NumAromaticRings"),
        "heavy_atom_count": _descriptor("HeavyAtomCount"),
        "molar_refractivity": _descriptor("MolMR"),
        "formal_charge": cast(
            DescriptorCalculator, getattr(Chem.rdmolops, "GetFormalCharge")
        ),
        "ring_count": _descriptor("RingCount"),
        "fraction_csp3": _descriptor("FractionCSP3"),
        "estate_vsa1": _descriptor("EState_VSA1"),
        "atom_stereocenter_count": _atom_stereocenter_count,
    }
)


def _calculate_schema_values(
    *,
    mol: Mol,
    schema: FeatureSchema,
) -> tuple[FeatureValue, ...]:
    """Calculate one supported schema in its declared deterministic order."""
    try:
        return tuple(
            map(
                lambda term: _DESCRIPTOR_CALCULATORS[term.feature_id](mol),
                schema.terms,
            )
        )
    except KeyError as exc:
        raise FeatureProjectionError(
            f"RDKit projection does not support feature {exc.args[0]!r}."
        ) from exc
    except Exception as exc:
        raise FeatureProjectionError(
            f"RDKit descriptor calculation failed: {exc}"
        ) from exc


def _project_rdkit(
    *,
    compound: CompoundIdentity,
    mol: Mol,
    schema: FeatureSchema,
    method_id: str,
    source_reference: str | None,
) -> LigandFeatureVector:
    """Project one molecule copy so caller-owned molecular state is untouched."""
    if not is_of_type(mol, Mol):
        raise FeatureProjectionError("mol must be an RDKit Mol.")

    working_mol = Chem.Mol(mol)
    values = _calculate_schema_values(mol=working_mol, schema=schema)

    try:
        return LigandFeatureVector(
            compound=compound,
            schema=schema,
            values=values,
            provenance=RepresentationProvenance(
                source_kind=FeatureSourceKind.COMPUTED,
                method_id=method_id,
                source_reference=source_reference,
            ),
        )
    except ValueError as exc:
        raise FeatureProjectionError(
            f"RDKit values could not be projected into {schema.schema_id}: {exc}"
        ) from exc


def project_rdkit_foundation8(
    *,
    compound: CompoundIdentity,
    mol: Mol,
    source_reference: str | None = None,
) -> LigandFeatureVector:
    """Calculate the foundation eight-property vocabulary with RDKit."""
    return _project_rdkit(
        compound=compound,
        mol=mol,
        schema=FOUNDATION8_V1,
        method_id="rdkit_foundation8_v1",
        source_reference=source_reference,
    )


def project_rdkit_legacy14(
    *,
    compound: CompoundIdentity,
    mol: Mol,
    source_reference: str | None = None,
) -> LigandFeatureVector:
    """Reproduce the historical fourteen-property PyEDEL calculation."""
    return _project_rdkit(
        compound=compound,
        mol=mol,
        schema=LEGACY14_V1,
        method_id="rdkit_legacy14_v1",
        source_reference=source_reference,
    )
