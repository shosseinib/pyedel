"""Unit tests for typed ligand and receptor feature representations."""

from dataclasses import FrozenInstanceError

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
from pyedel.features.representations import (
    ALOGP,
    FOUNDATION8_V1,
    LEGACY14_V1,
    MOLECULAR_WEIGHT,
    POLAR_SURFACE_AREA,
    CompoundFeatureRepresentation,
    FeatureFamily,
    FeatureSchema,
    FeatureSourceKind,
    FeatureTerm,
    LigandFeatureVector,
    RepresentationProvenance,
    ReceptorFeatureVector,
    build_early_fusion_view,
    build_ligand_only_view,
    build_receptor_expert_views,
    select_receptor_subspace,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def _compound(serial: int = 1) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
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


def _receptor_state(serial: int = 1) -> ReceptorStateIdentity:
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


def _ligand_provenance() -> RepresentationProvenance:
    return RepresentationProvenance(
        source_kind=FeatureSourceKind.SUPPLIED_DATA,
        method_id="foundation_data_import_v1",
        source_reference="foundation fixture",
    )


def _structural_provenance(serial: int = 1) -> RepresentationProvenance:
    return RepresentationProvenance(
        source_kind=FeatureSourceKind.DOCKING_RESULT,
        method_id="autodock4_foundation_projection_v1",
        execution_id=f"DEXEC_{serial:06d}",
        result_id=f"DRESULT_{serial:06d}",
        pose_selection_policy="best_ranked_pose",
    )


def _structural_schema() -> FeatureSchema:
    return FeatureSchema(
        schema_id="autodock4_foundation4_v1",
        family=FeatureFamily.RECEPTOR_DEPENDENT,
        terms=(
            FeatureTerm(
                feature_id="autodock4_electrostatic_energy",
                name="AutoDock4 electrostatic energy",
                family=FeatureFamily.RECEPTOR_DEPENDENT,
                unit="kcal/mol",
                description="Source-native AutoDock4 electrostatic term.",
            ),
            FeatureTerm(
                feature_id="autodock4_torsional_free_energy",
                name="AutoDock4 torsional free energy",
                family=FeatureFamily.RECEPTOR_DEPENDENT,
                unit="kcal/mol",
                description="Source-native AutoDock4 torsional term.",
            ),
        ),
        purpose="Fixture structural schema for representation tests.",
    )


def _ligand_vector(
    *,
    compound: CompoundIdentity | None = None,
    schema: FeatureSchema = FOUNDATION8_V1,
) -> LigandFeatureVector:
    actual_compound = _compound() if compound is None else compound
    return LigandFeatureVector(
        compound=actual_compound,
        schema=schema,
        values=tuple(float(index) for index in range(len(schema.terms))),
        provenance=_ligand_provenance(),
    )


def _receptor_vector(
    serial: int,
    *,
    compound: CompoundIdentity | None = None,
    schema: FeatureSchema | None = None,
) -> ReceptorFeatureVector:
    actual_compound = _compound() if compound is None else compound
    actual_schema = _structural_schema() if schema is None else schema
    return ReceptorFeatureVector(
        compound=actual_compound,
        receptor_state=_receptor_state(serial),
        schema=actual_schema,
        values=(-7.0 - serial, 0.25 * serial),
        provenance=_structural_provenance(serial),
    )


def _representation() -> CompoundFeatureRepresentation:
    compound = _compound()
    schema = _structural_schema()
    return CompoundFeatureRepresentation(
        compound=compound,
        ligand=_ligand_vector(compound=compound),
        receptor_features=(
            _receptor_vector(1, compound=compound, schema=schema),
            _receptor_vector(2, compound=compound, schema=schema),
        ),
    )


def test_foundation8_preserves_exact_paper_order() -> None:
    assert tuple(term.feature_id for term in FOUNDATION8_V1.terms) == (
        "molecular_weight",
        "alogp",
        "polar_surface_area",
        "hydrogen_bond_acceptor_count",
        "hydrogen_bond_donor_count",
        "rotatable_bond_count",
        "aromatic_ring_count",
        "heavy_atom_count",
    )


def test_legacy14_preserves_historical_pyedel_order() -> None:
    assert tuple(term.feature_id for term in LEGACY14_V1.terms) == (
        "molecular_weight",
        "polar_surface_area",
        "hydrogen_bond_acceptor_count",
        "hydrogen_bond_donor_count",
        "alogp",
        "rotatable_bond_count",
        "aromatic_ring_count",
        "heavy_atom_count",
        "molar_refractivity",
        "formal_charge",
        "ring_count",
        "fraction_csp3",
        "estate_vsa1",
        "atom_stereocenter_count",
    )


def test_foundation8_and_legacy14_are_distinct_schemas() -> None:
    assert FOUNDATION8_V1 != LEGACY14_V1
    assert len(FOUNDATION8_V1.terms) == 8
    assert len(LEGACY14_V1.terms) == 14
    assert LEGACY14_V1.terms[:8] != FOUNDATION8_V1.terms


def test_shared_terms_reuse_same_semantic_feature_objects() -> None:
    legacy_terms = {term.feature_id: term for term in LEGACY14_V1.terms}
    assert legacy_terms["molecular_weight"] is MOLECULAR_WEIGHT
    assert legacy_terms["alogp"] is ALOGP
    assert legacy_terms["polar_surface_area"] is POLAR_SURFACE_AREA


def test_schema_rejects_duplicate_feature_ids() -> None:
    with pytest.raises(ValueError, match="duplicate feature IDs"):
        FeatureSchema(
            schema_id="duplicate_v1",
            family=FeatureFamily.LIGAND_ONLY,
            terms=(MOLECULAR_WEIGHT, MOLECULAR_WEIGHT),
            purpose="Duplicate fixture.",
        )


def test_schema_rejects_mixed_feature_families() -> None:
    structural = _structural_schema().terms[0]
    with pytest.raises(ValueError, match="schema family"):
        FeatureSchema(
            schema_id="mixed_v1",
            family=FeatureFamily.LIGAND_ONLY,
            terms=(MOLECULAR_WEIGHT, structural),
            purpose="Mixed fixture.",
        )


def test_ligand_vector_rejects_structural_schema() -> None:
    with pytest.raises(ValueError, match="ligand-only schema"):
        LigandFeatureVector(
            compound=_compound(),
            schema=_structural_schema(),
            values=(-1.0, 2.0),
            provenance=_ligand_provenance(),
        )


def test_receptor_vector_rejects_ligand_schema() -> None:
    with pytest.raises(ValueError, match="receptor-dependent schema"):
        ReceptorFeatureVector(
            compound=_compound(),
            receptor_state=_receptor_state(),
            schema=FOUNDATION8_V1,
            values=tuple(float(index) for index in range(8)),
            provenance=_structural_provenance(),
        )


@pytest.mark.parametrize("invalid", (float("nan"), float("inf"), -float("inf"), True))
def test_feature_vectors_reject_nonfinite_or_boolean_values(
    invalid: float | bool,
) -> None:
    values = list(float(index) for index in range(8))
    values[0] = invalid
    with pytest.raises(ValueError):
        LigandFeatureVector(
            compound=_compound(),
            schema=FOUNDATION8_V1,
            values=tuple(values),
            provenance=_ligand_provenance(),
        )


def test_feature_vector_requires_schema_aligned_value_count() -> None:
    with pytest.raises(ValueError, match="values length"):
        LigandFeatureVector(
            compound=_compound(),
            schema=FOUNDATION8_V1,
            values=(1.0,),
            provenance=_ligand_provenance(),
        )


def test_ligand_vector_rejects_docking_provenance() -> None:
    with pytest.raises(ValueError, match="must not use docking-result"):
        LigandFeatureVector(
            compound=_compound(),
            schema=FOUNDATION8_V1,
            values=tuple(float(index) for index in range(8)),
            provenance=_structural_provenance(),
        )


def test_docking_provenance_requires_complete_lineage() -> None:
    with pytest.raises(ValueError, match="requires execution_id"):
        RepresentationProvenance(
            source_kind=FeatureSourceKind.DOCKING_RESULT,
            method_id="autodock4_foundation_projection_v1",
            execution_id="DEXEC_000001",
        )


def test_non_docking_provenance_rejects_docking_lineage() -> None:
    with pytest.raises(ValueError, match="require source_kind=docking_result"):
        RepresentationProvenance(
            source_kind=FeatureSourceKind.COMPUTED,
            method_id="rdkit_legacy14_v1",
            execution_id="DEXEC_000001",
        )


def test_compound_representation_rejects_mixed_compounds() -> None:
    compound = _compound()
    with pytest.raises(ValueError, match="representation compound"):
        CompoundFeatureRepresentation(
            compound=compound,
            ligand=_ligand_vector(compound=compound),
            receptor_features=(_receptor_vector(1, compound=_compound(2)),),
        )


def test_compound_representation_rejects_duplicate_receptor_states() -> None:
    compound = _compound()
    schema = _structural_schema()
    with pytest.raises(ValueError, match="duplicate receptor states"):
        CompoundFeatureRepresentation(
            compound=compound,
            ligand=_ligand_vector(compound=compound),
            receptor_features=(
                _receptor_vector(1, compound=compound, schema=schema),
                _receptor_vector(1, compound=compound, schema=schema),
            ),
        )


def test_compound_representation_rejects_mixed_structural_schemas() -> None:
    compound = _compound()
    alternative = FeatureSchema(
        schema_id="alternative_structural_v1",
        family=FeatureFamily.RECEPTOR_DEPENDENT,
        terms=(
            FeatureTerm(
                feature_id="alternative_energy",
                name="Alternative energy",
                family=FeatureFamily.RECEPTOR_DEPENDENT,
                unit="kcal/mol",
                description="Alternative structural fixture.",
            ),
        ),
        purpose="Alternative structural fixture schema.",
    )
    with pytest.raises(ValueError, match="same structural schema"):
        CompoundFeatureRepresentation(
            compound=compound,
            ligand=_ligand_vector(compound=compound),
            receptor_features=(
                _receptor_vector(1, compound=compound),
                ReceptorFeatureVector(
                    compound=compound,
                    receptor_state=_receptor_state(2),
                    schema=alternative,
                    values=(-4.0,),
                    provenance=_structural_provenance(2),
                ),
            ),
        )


def test_ligand_only_view_retains_schema_and_value_order() -> None:
    view = build_ligand_only_view(_representation())
    assert tuple(coordinate.coordinate_id for coordinate in view.coordinates) == tuple(
        f"ligand::foundation8_v1::{term.feature_id}" for term in FOUNDATION8_V1.terms
    )
    assert view.values == tuple(float(index) for index in range(8))


def test_early_fusion_preserves_explicit_receptor_order() -> None:
    representation = _representation()
    view = build_early_fusion_view(representation)
    ids = tuple(coordinate.coordinate_id for coordinate in view.coordinates)
    assert ids[8:] == (
        "RSTATE_000001::autodock4_foundation4_v1::autodock4_electrostatic_energy",
        "RSTATE_000001::autodock4_foundation4_v1::autodock4_torsional_free_energy",
        "RSTATE_000002::autodock4_foundation4_v1::autodock4_electrostatic_energy",
        "RSTATE_000002::autodock4_foundation4_v1::autodock4_torsional_free_energy",
    )
    assert view.values[-4:] == (-8.0, 0.25, -9.0, 0.5)


def test_receptor_expert_views_reuse_one_receptor_at_a_time() -> None:
    experts = build_receptor_expert_views(_representation())
    assert len(experts) == 2
    assert tuple(
        coordinate.coordinate_id for coordinate in experts[0].coordinates[-2:]
    ) == (
        "RSTATE_000001::autodock4_foundation4_v1::autodock4_electrostatic_energy",
        "RSTATE_000001::autodock4_foundation4_v1::autodock4_torsional_free_energy",
    )
    assert tuple(
        coordinate.coordinate_id for coordinate in experts[1].coordinates[-2:]
    ) == (
        "RSTATE_000002::autodock4_foundation4_v1::autodock4_electrostatic_energy",
        "RSTATE_000002::autodock4_foundation4_v1::autodock4_torsional_free_energy",
    )


def test_receptor_subspace_preserves_requested_order() -> None:
    subset = select_receptor_subspace(
        _representation(),
        ("RSTATE_000002", "RSTATE_000001"),
    )
    assert tuple(
        vector.receptor_state.receptor_state_id for vector in subset.receptor_features
    ) == ("RSTATE_000002", "RSTATE_000001")


def test_receptor_subspace_rejects_duplicate_ids() -> None:
    with pytest.raises(ValueError, match="must not contain duplicates"):
        select_receptor_subspace(
            _representation(),
            ("RSTATE_000001", "RSTATE_000001"),
        )


def test_receptor_subspace_rejects_unknown_id() -> None:
    with pytest.raises(ValueError, match="Unknown receptor_state_ids"):
        select_receptor_subspace(
            _representation(),
            ("RSTATE_999999",),
        )


def test_representations_are_immutable() -> None:
    vector = _ligand_vector()
    with pytest.raises(FrozenInstanceError):
        vector.values = (1.0,)  # type: ignore[misc]
