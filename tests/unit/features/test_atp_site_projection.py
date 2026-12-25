"""Tests for the approved six-value ATP-site structural projection."""

from dataclasses import replace
from pathlib import Path

import numpy as np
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
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    ExecutionParameter,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.results import (
    DockingPoseResult,
    DockingResultIdentity,
    DockingScore,
    DockingScoreTerm,
    ScoreDirection,
)
from pyedel.features.atp_site_geometry import (
    PoseSiteMeasurement,
    ReceptorSiteGeometry,
    load_receptor_site_geometry,
)
from pyedel.features.atp_site_projection import (
    ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2,
    AtpSiteFeatureRecord,
    SeedSiteObservation,
    project_atp_site_features,
    rank_one_pose,
)
from pyedel.features.representations import FeatureFamily, FeatureSourceKind
from pyedel.features.seed_aggregation import StructuralMeasurementStatus
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from tools.testing import approx


SEEDS = (20261110, 20261117, 20261124)


def _compound() -> CompoundIdentity:
    return CompoundIdentity(compound_id="CMPD_000001", preferred_name="fixture")


def _receptor_state() -> ReceptorStateIdentity:
    target = TargetIdentity(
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
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=target,
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(namespace="PDB", value="4GCJ"),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _score(name: str, value: float) -> DockingScore:
    return DockingScore(
        term=DockingScoreTerm(
            name=name,
            unit="kcal/mol",
            direction=ScoreDirection.LOWER_IS_BETTER,
        ),
        value=value,
    )


def _execution(
    *,
    execution_id: str = "DEXEC_000001",
    affinity: float = -8.0,
    ranks: tuple[int, ...] = (1, 2),
    x: float = 0.0,
) -> DockingExecutionSuccess:
    compound = _compound()
    receptor = _receptor_state()
    poses = tuple(
        DockingPoseResult(
            pose=PoseIdentity(
                pose_id=f"POSE_{index:06d}",
                compound=compound,
                receptor_state=receptor,
                geometry=PoseGeometry(
                    coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000001"),
                    atoms=(
                        PoseAtomCoordinate(
                            local_atom_index=1,
                            atomic_number=6,
                            x=x,
                            y=0.0,
                            z=0.0,
                        ),
                    ),
                ),
            ),
            scores=(
                _score("vina_affinity", affinity + index - 1),
                _score("vina_inter_plus_intra", affinity),
            ),
            metrics=(),
            rank=rank,
        )
        for index, rank in enumerate(ranks, start=1)
    )
    result = DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=compound,
        receptor_state=receptor,
        pose_results=poses,
    )
    return DockingExecutionSuccess(
        execution_id=execution_id,
        compound=compound,
        receptor_state=receptor,
        provenance=DockingExecutionProvenance(
            engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.7"),
            parameters=(
                ExecutionParameter(name="scoring", value="vina"),
                ExecutionParameter(name="exhaustiveness", value=8),
            ),
        ),
        result=result,
    )


def _measurement(
    *,
    d_min_site: float = 3.5,
    contact_pairs_site: int = 4,
    d_min_hinge: float = 4.5,
    contact_pairs_hinge: int = 2,
) -> PoseSiteMeasurement:
    return PoseSiteMeasurement(
        d_min_site=d_min_site,
        contact_pairs_site=contact_pairs_site,
        d_min_hinge=d_min_hinge,
        contact_pairs_hinge=contact_pairs_hinge,
        ligand_heavy_atom_count=20,
        receptor_site_atom_count=56,
        receptor_hinge_atom_count=55,
        contact_cutoff_angstrom=4.0,
    )


def _available(
    seed: int,
    *,
    affinity: float,
    measurement: PoseSiteMeasurement | None = None,
    execution_id: str | None = None,
    pose_id: str | None = None,
) -> SeedSiteObservation:
    return SeedSiteObservation(
        seed=seed,
        status=StructuralMeasurementStatus.AVAILABLE,
        execution_id=execution_id or f"DEXEC_{seed}",
        result_id="DRESULT_000001",
        pose_id=pose_id or f"POSE_{seed}",
        affinity=affinity,
        measurement=measurement or _measurement(),
    )


def _record(observations: tuple[SeedSiteObservation, ...]) -> AtpSiteFeatureRecord:
    return project_atp_site_features(
        compound=_compound(),
        receptor_state=_receptor_state(),
        receptor=_receptor(),
        observations=observations,
        expected_seeds=SEEDS,
    )


def _receptor() -> ReceptorSiteGeometry:
    """Return a minimal receptor geometry fixture for projection tests."""
    return ReceptorSiteGeometry(
        receptor_id="4GCJA",
        source_sha256="a" * 64,
        chain_ids=("A",),
        site_atom_count=1,
        hinge_atom_count=1,
        site_coordinates=np.zeros((1, 3), dtype=np.float64),
        hinge_coordinates=np.ones((1, 3), dtype=np.float64),
    )


def test_schema_has_exactly_six_ordered_terms() -> None:
    schema = ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2
    assert schema.schema_id == "atp_site_localization_contact_descriptor_v2"
    assert schema.family is FeatureFamily.RECEPTOR_DEPENDENT
    assert tuple(term.feature_id for term in schema.terms) == (
        "vina_affinity_seed_median",
        "vina_affinity_range_seed",
        "atp_site_min_distance_seed_median",
        "atp_site_contact_pairs_seed_median",
        "hinge_min_distance_seed_median",
        "hinge_contact_pairs_seed_median",
    )


def test_rank_one_pose_is_selected_uniquely() -> None:
    pose = rank_one_pose(_execution(ranks=(2, 1)))
    assert pose.rank == 1


def test_rank_one_pose_rejects_ambiguous_or_absent_selection() -> None:
    with pytest.raises(ValueError, match="exactly one pose with rank == 1"):
        rank_one_pose(_execution(ranks=(1, 1)))
    with pytest.raises(ValueError, match="exactly one pose with rank == 1"):
        rank_one_pose(_execution(ranks=(2, 3)))


def test_bad_rank_one_reaches_real_feature_invalid_path() -> None:
    observation = SeedSiteObservation.from_execution(
        seed=SEEDS[0],
        execution=_execution(ranks=(2, 3)),
        receptor=_receptor(),
    )
    assert observation.status is StructuralMeasurementStatus.FEATURE_INVALID
    assert observation.affinity is None
    assert observation.execution_id == "DEXEC_000001"
    assert observation.result_id == "DRESULT_000001"
    assert observation.detail is not None and "rank == 1" in observation.detail


def test_two_seeds_can_form_same_six_term_schema() -> None:
    seeds = SEEDS[:2]
    record = project_atp_site_features(
        compound=_compound(),
        receptor_state=_receptor_state(),
        receptor=_receptor(),
        observations=tuple(
            _available(seed, affinity=-8.0 + index) for index, seed in enumerate(seeds)
        ),
        expected_seeds=seeds,
    )
    assert record.status is StructuralMeasurementStatus.AVAILABLE
    assert len(record.values) == 6
    assert record.values[:2] == (-7.5, 1.0)


def test_seed_medians_and_range_follow_the_signed_aggregation() -> None:
    record = _record(
        (
            _available(
                20261110,
                affinity=-8.0,
                measurement=_measurement(d_min_site=3.0, contact_pairs_site=10),
            ),
            _available(
                20261117,
                affinity=-7.0,
                measurement=_measurement(d_min_site=5.0, contact_pairs_site=30),
            ),
            _available(
                20261124,
                affinity=-6.0,
                measurement=_measurement(d_min_site=4.0, contact_pairs_site=20),
            ),
        )
    )
    assert record.status is StructuralMeasurementStatus.AVAILABLE
    assert record.values == (
        -7.0,  # median affinity
        2.0,  # range across seeds
        4.0,  # median d_min(S)
        20.0,  # median n_contact(S)
        4.5,  # median d_min(H)
        2.0,  # median n_contact(H)
    )
    assert record.feature is not None
    assert record.feature.provenance.source_kind is FeatureSourceKind.COMPUTED
    assert record.feature.provenance.method_id == "atp_site_contact_descriptor_v2"
    assert record.feature.provenance.source_reference is not None
    assert record.feature.provenance.source_reference.startswith("sha256:")


def test_observed_zero_contacts_remain_a_value() -> None:
    record = _record(
        tuple(
            _available(
                seed,
                affinity=-7.0,
                measurement=_measurement(contact_pairs_site=0, contact_pairs_hinge=0),
            )
            for seed in SEEDS
        )
    )
    assert record.status is StructuralMeasurementStatus.AVAILABLE
    assert record.values[3] == 0.0
    assert record.values[5] == 0.0


def test_a_missing_seed_yields_no_value_and_no_imputation() -> None:
    record = _record(
        (
            _available(20261110, affinity=-8.0),
            SeedSiteObservation.not_executed(seed=20261117),
            _available(20261124, affinity=-6.0),
        )
    )
    assert record.status is StructuralMeasurementStatus.NOT_EXECUTED
    assert record.feature is None
    assert record.reasons == ("20261117:not_executed:seed was not executed",)


def test_status_priority_prefers_invalid_over_failed_over_absent() -> None:
    record = _record(
        (
            SeedSiteObservation.invalid(
                seed=20261110, detail="rank-1 pose missing", execution_id="DEXEC_1"
            ),
            SeedSiteObservation.not_executed(seed=20261117),
            SeedSiteObservation.not_executed(seed=20261124),
        )
    )
    assert record.status is StructuralMeasurementStatus.FEATURE_INVALID
    record = _record(
        (
            SeedSiteObservation.not_executed(seed=20261110),
            SeedSiteObservation.not_executed(seed=20261117),
            SeedSiteObservation.not_executed(seed=20261124),
        )
    )
    assert record.status is StructuralMeasurementStatus.NOT_EXECUTED


def test_observations_must_match_the_expected_seeds() -> None:
    with pytest.raises(ValueError, match="expected seeds"):
        project_atp_site_features(
            compound=_compound(),
            receptor_state=_receptor_state(),
            receptor=_receptor(),
            observations=tuple(_available(seed, affinity=-7.0) for seed in (1, 2, 3)),
            expected_seeds=SEEDS,
        )


def test_projection_is_deterministic_and_evidence_sensitive() -> None:
    observations = tuple(
        _available(seed, affinity=-7.0 - index) for index, seed in enumerate(SEEDS)
    )
    first = _record(observations)
    second = _record(observations)
    assert first.feature is not None and second.feature is not None
    assert first.feature.values == second.feature.values
    assert (
        first.feature.provenance.source_reference
        == second.feature.provenance.source_reference
    )

    changed = _record(
        tuple(
            _available(seed, affinity=-7.0 - index, pose_id=f"POSE_9{index}")
            for index, seed in enumerate(SEEDS)
        )
    )
    assert changed.feature is not None
    assert (
        changed.feature.provenance.source_reference
        != first.feature.provenance.source_reference
    )


def _write_site_receptor(path: Path) -> Path:
    """Write a minimal prepared receptor carrying all twelve required residues."""
    residues = (
        ("LYS", 33),
        ("GLU", 51),
        ("PHE", 80),
        ("GLU", 81),
        ("PHE", 82),
        ("LEU", 83),
        ("HIS", 84),
        ("GLN", 85),
        ("ASP", 86),
        ("ASP", 145),
    )
    lines: list[str] = []
    for serial, (name, number) in enumerate(residues, start=1):
        lines.append(
            f"ATOM  {serial:5d} CA   {name:>3s} A{number:4d}    "
            f"{float(serial):8.3f}{0.0:8.3f}{0.0:8.3f}"
            f"  1.00  0.00    +0.000 C "
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_from_execution_measures_the_rank_one_pose(tmp_path: Path) -> None:
    path = _write_site_receptor(tmp_path / "receptor.pdbqt")
    receptor = load_receptor_site_geometry(receptor_id="1TESTA", path=path)
    observation = SeedSiteObservation.from_execution(
        seed=20261110,
        execution=_execution(affinity=-8.5),
        receptor=receptor,
    )
    assert observation.status is StructuralMeasurementStatus.AVAILABLE
    assert observation.affinity == approx(-8.5)
    assert observation.pose_id == "POSE_000001"
    assert observation.measurement is not None
    assert observation.measurement.receptor_site_atom_count == 6


def test_record_rejects_a_foreign_schema() -> None:
    from pyedel.features.docking_projection import VINA_AFFINITY_V1

    record = _record(tuple(_available(seed, affinity=-7.0) for seed in SEEDS))
    with pytest.raises(ValueError, match="approved v2 schema"):
        AtpSiteFeatureRecord(
            compound=record.compound,
            receptor_state=record.receptor_state,
            receptor_id=record.receptor_id,
            schema=VINA_AFFINITY_V1,
            observations=record.observations,
            status=record.status,
            feature=record.feature,
            reasons=record.reasons,
        )


def test_record_rejects_feature_identity_mismatch() -> None:
    record = _record(tuple(_available(seed, affinity=-7.0) for seed in SEEDS))
    assert record.feature is not None
    other = CompoundIdentity(compound_id="CMPD_000002", preferred_name="other")
    inconsistent = replace(record.feature, compound=other)
    with pytest.raises(ValueError, match="identities and schema"):
        replace(record, feature=inconsistent)
