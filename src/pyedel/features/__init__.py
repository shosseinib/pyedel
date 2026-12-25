"""Intentional public API for feature representations and projections."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyedel.data.compounds import CompoundIdentity

from pyedel.features.atp_site_extraction import (
    AtpSiteFeatureMatrix,
    CoverageLedger,
    ReceptorBlockPlan,
    extract_atp_site_matrix,
    group_executions_by_receptor,
)
from pyedel.features.atp_site_geometry import (
    ATP_SITE_RESIDUES,
    CDK2_ATP_SITE_SELECTION,
    DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    HINGE_RESIDUES,
    AtpSiteGeometryError,
    PoseSiteMeasurement,
    ReceptorSiteGeometry,
    SiteResidueSelection,
    load_receptor_site_geometry,
    measure_pose_site_geometry,
)
from pyedel.features.atp_site_projection import (
    ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2,
    AtpSiteFeatureRecord,
    SeedSiteObservation,
    project_atp_site_features,
)
from pyedel.features.docking_projection import (
    VINA_AFFINITY_V1,
    project_autodock4_foundation4,
    project_vina_affinity,
)
from pyedel.features.fingerprints import (
    MORGAN_V1,
    FingerprintMatrix,
    FingerprintSpec,
    materialize_fingerprints,
    morgan_tanimoto_matrix,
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
from pyedel.features.seed_aggregation import (
    AggregatedStructuralFeature,
    ScoreStability,
    SeedObservation,
    StructuralMeasurementStatus,
    VINA_AFFINITY_SEED_MEDIAN,
    VINA_AFFINITY_SEED_MEDIAN_V1,
    aggregate_seed_scores,
)
from pyedel.features.representations import (
    FOUNDATION8_V1,
    LEGACY14_V1,
    CompoundFeatureRepresentation,
    FeatureCoordinate,
    FeatureFamily,
    FeatureSchema,
    FeatureSourceKind,
    FeatureTerm,
    FeatureValue,
    FlattenedFeatureVector,
    LigandFeatureCoordinate,
    LigandFeatureVector,
    ReceptorFeatureCoordinate,
    ReceptorFeatureVector,
    RepresentationProvenance,
    build_early_fusion_view,
    build_ligand_only_view,
    build_receptor_expert_views,
    select_receptor_subspace,
)


if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Mol


def project_rdkit_foundation8(
    *,
    compound: CompoundIdentity,
    mol: Mol,
    source_reference: str | None = None,
) -> LigandFeatureVector:
    """Project foundation-eight ligand descriptors through optional RDKit."""
    from pyedel.features.rdkit_projection import project_rdkit_foundation8 as project

    return project(
        compound=compound,
        mol=mol,
        source_reference=source_reference,
    )


def project_rdkit_legacy14(
    *,
    compound: CompoundIdentity,
    mol: Mol,
    source_reference: str | None = None,
) -> LigandFeatureVector:
    """Project legacy fourteen-property descriptors through optional RDKit."""
    from pyedel.features.rdkit_projection import project_rdkit_legacy14 as project

    return project(
        compound=compound,
        mol=mol,
        source_reference=source_reference,
    )


__all__ = [
    "AggregatedStructuralFeature",
    "ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2",
    "ATP_SITE_RESIDUES",
    "CDK2_ATP_SITE_SELECTION",
    "AtpSiteFeatureMatrix",
    "AtpSiteFeatureRecord",
    "CoverageLedger",
    "AtpSiteGeometryError",
    "DEFAULT_CONTACT_CUTOFF_ANGSTROM",
    "extract_atp_site_matrix",
    "group_executions_by_receptor",
    "HINGE_RESIDUES",
    "load_receptor_site_geometry",
    "measure_pose_site_geometry",
    "PoseSiteMeasurement",
    "project_atp_site_features",
    "ReceptorBlockPlan",
    "ReceptorSiteGeometry",
    "SiteResidueSelection",
    "SeedSiteObservation",
    "AUTODOCK4_FOUNDATION4_V1",
    "build_early_fusion_view",
    "build_ligand_only_view",
    "build_receptor_expert_views",
    "CompoundFeatureRepresentation",
    "FeatureCoordinate",
    "FeatureFamily",
    "FeatureProjectionError",
    "FeatureSchema",
    "FeatureSourceKind",
    "FeatureTerm",
    "FeatureValue",
    "FingerprintMatrix",
    "FingerprintSpec",
    "FlattenedFeatureVector",
    "FOUNDATION8_V1",
    "FoundationLigandValues",
    "FoundationReceptorRecord",
    "FoundationReceptorValues",
    "LEGACY14_V1",
    "LigandFeatureCoordinate",
    "LigandFeatureVector",
    "materialize_fingerprints",
    "morgan_tanimoto_matrix",
    "MORGAN_V1",
    "project_autodock4_foundation4",
    "project_rdkit_foundation8",
    "project_rdkit_legacy14",
    "project_supplied_foundation_ligand",
    "project_supplied_foundation_receptor",
    "project_supplied_foundation_representation",
    "project_vina_affinity",
    "ReceptorFeatureCoordinate",
    "ReceptorFeatureVector",
    "RepresentationProvenance",
    "select_receptor_subspace",
    "ScoreStability",
    "SeedObservation",
    "StructuralMeasurementStatus",
    "VINA_AFFINITY_SEED_MEDIAN",
    "VINA_AFFINITY_SEED_MEDIAN_V1",
    "VINA_AFFINITY_V1",
    "aggregate_seed_scores",
]
