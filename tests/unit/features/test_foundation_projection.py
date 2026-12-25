"""Unit tests for supplied foundation-study feature projections."""

import math

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.features.foundation_projection import (
    AUTODOCK4_FOUNDATION4_V1,
    FeatureProjectionError,
    FoundationLigandValues,
    FoundationReceptorRecord,
    FoundationReceptorValues,
    project_supplied_foundation_ligand,
    project_supplied_foundation_receptor,
    project_supplied_foundation_representation,
)
from pyedel.features.representations import FOUNDATION8_V1, FeatureSourceKind
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="fixture ligand",
    )


def _target() -> TargetIdentity:
    return TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(
            taxonomy_id=9606,
            scientific_name="Homo sapiens",
        ),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt",
            value="P24941",
        ),
    )


def _receptor_state(serial: int) -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id=f"RSTATE_{serial:06d}",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value=f"X{serial:03d}",
            ),
            chains=(
                StructureChainReference(
                    label_asym_id="A",
                    auth_asym_id="A",
                ),
            ),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _ligand_values() -> FoundationLigandValues:
    return FoundationLigandValues(
        molecular_weight=321.4,
        alogp=2.7,
        polar_surface_area=64.1,
        hydrogen_bond_acceptor_count=5,
        hydrogen_bond_donor_count=2,
        rotatable_bond_count=4,
        aromatic_ring_count=2,
        heavy_atom_count=23,
    )


def _receptor_values(offset: float = 0.0) -> FoundationReceptorValues:
    return FoundationReceptorValues(
        vdw_hbond_desolv_energy=-7.1 - offset,
        electrostatic_energy=-1.2 - offset,
        torsional_free_energy=0.6 + offset,
        final_total_internal_energy=-0.4 - offset,
    )


def test_foundation_structural_schema_preserves_paper_order() -> None:
    assert tuple(term.feature_id for term in AUTODOCK4_FOUNDATION4_V1.terms) == (
        "autodock4_vdw_hbond_desolv_energy",
        "autodock4_electrostatic_energy",
        "autodock4_torsional_free_energy",
        "autodock4_final_total_internal_energy",
    )


def test_supplied_ligand_projection_uses_foundation8_without_recalculation() -> None:
    vector = project_supplied_foundation_ligand(
        compound=_compound(),
        values=_ligand_values(),
        source_reference="Mohammadi foundation fixture",
    )

    assert vector.schema is FOUNDATION8_V1
    assert vector.values == (321.4, 2.7, 64.1, 5, 2, 4, 2, 23)
    assert vector.provenance.source_kind is FeatureSourceKind.SUPPLIED_DATA
    assert vector.provenance.method_id == "foundation8_supplied_v1"


def test_supplied_receptor_projection_uses_foundation4() -> None:
    vector = project_supplied_foundation_receptor(
        compound=_compound(),
        receptor_state=_receptor_state(1),
        values=_receptor_values(),
        source_reference="Mohammadi foundation fixture",
    )

    assert vector.schema is AUTODOCK4_FOUNDATION4_V1
    assert vector.values == (-7.1, -1.2, 0.6, -0.4)
    assert vector.provenance.source_kind is FeatureSourceKind.SUPPLIED_DATA
    assert vector.provenance.method_id == "autodock4_foundation4_supplied_v1"


def test_full_supplied_representation_preserves_receptor_order() -> None:
    first = _receptor_state(1)
    second = _receptor_state(2)
    representation = project_supplied_foundation_representation(
        compound=_compound(),
        ligand_values=_ligand_values(),
        receptor_records=(
            FoundationReceptorRecord(
                receptor_state=second,
                values=_receptor_values(1.0),
            ),
            FoundationReceptorRecord(
                receptor_state=first,
                values=_receptor_values(0.0),
            ),
        ),
        source_reference="Mohammadi foundation fixture",
    )

    assert tuple(
        vector.receptor_state.receptor_state_id
        for vector in representation.receptor_features
    ) == ("RSTATE_000002", "RSTATE_000001")
    assert all(
        vector.schema is AUTODOCK4_FOUNDATION4_V1
        for vector in representation.receptor_features
    )


def test_full_supplied_representation_rejects_duplicate_receptor_states() -> None:
    receptor = _receptor_state(1)
    record = FoundationReceptorRecord(
        receptor_state=receptor,
        values=_receptor_values(),
    )

    with pytest.raises(FeatureProjectionError, match="duplicate receptor"):
        project_supplied_foundation_representation(
            compound=_compound(),
            ligand_values=_ligand_values(),
            receptor_records=(record, record),
            source_reference="Mohammadi foundation fixture",
        )


def test_supplied_ligand_counts_must_be_nonnegative_integers() -> None:
    with pytest.raises(ValueError, match="heavy_atom_count"):
        FoundationLigandValues(
            molecular_weight=100.0,
            alogp=1.0,
            polar_surface_area=20.0,
            hydrogen_bond_acceptor_count=1,
            hydrogen_bond_donor_count=1,
            rotatable_bond_count=0,
            aromatic_ring_count=0,
            heavy_atom_count=-1,
        )


def test_supplied_values_reject_nonfinite_numbers() -> None:
    with pytest.raises(ValueError, match="electrostatic_energy"):
        FoundationReceptorValues(
            vdw_hbond_desolv_energy=-7.0,
            electrostatic_energy=math.inf,
            torsional_free_energy=0.5,
            final_total_internal_energy=-0.2,
        )


def test_supplied_projection_requires_explicit_source_reference() -> None:
    with pytest.raises(FeatureProjectionError, match="source_reference"):
        project_supplied_foundation_ligand(
            compound=_compound(),
            values=_ligand_values(),
            source_reference=" ",
        )
