"""Owner-signed-off additive ATP-site structural representation (v2).

The representation contains exactly six receptor-resolved values per receptor:
the seed-median Vina affinity, its cross-seed range, and seed medians of the
ATP-site and hinge minimum-distance and contact-pair descriptors. Rank-1 pose
selection is a representation-construction rule; it never invalidates another
pose and never acts as a geometric-validity filter.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from dataclasses import dataclass

from pyedel.data.compounds import CompoundIdentity
from pyedel.docking.executions import (
    DockingExecutionFailure,
    DockingExecutionSuccess,
)
from pyedel.docking.results import DockingPoseResult
from pyedel.features._validation import is_of_type
from pyedel.features.atp_site_geometry import (
    DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    AtpSiteGeometryError,
    PoseSiteMeasurement,
    ReceptorSiteGeometry,
    measure_pose_site_geometry,
)
from pyedel.features.docking_projection import project_vina_affinity
from pyedel.features.seed_aggregation import (
    StructuralMeasurementStatus,
    VINA_AFFINITY_SEED_MEDIAN,
)
from pyedel.features.representations import (
    FeatureFamily,
    FeatureSchema,
    FeatureSourceKind,
    FeatureTerm,
    ReceptorFeatureVector,
    RepresentationProvenance,
)
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "ATP_SITE_CONTACT_PAIRS_SEED_MEDIAN",
    "ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2",
    "ATP_SITE_MIN_DISTANCE_SEED_MEDIAN",
    "AtpSiteFeatureRecord",
    "HINGE_CONTACT_PAIRS_SEED_MEDIAN",
    "HINGE_MIN_DISTANCE_SEED_MEDIAN",
    "SeedSiteObservation",
    "VINA_AFFINITY_RANGE_SEED",
    "project_atp_site_features",
    "rank_one_pose",
]


VINA_AFFINITY_RANGE_SEED = FeatureTerm(
    feature_id="vina_affinity_range_seed",
    name="Range of AutoDock Vina affinity across seeds",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="kcal/mol",
    description=(
        "Maximum minus minimum of the independent best-rank AutoDock Vina "
        "affinities across the fixed seeds, for one compound-receptor pair. "
        "Recorded as a seed-reproducibility descriptor, not an affinity, an "
        "uncertainty calibration or evidence of structural gain."
    ),
)
ATP_SITE_MIN_DISTANCE_SEED_MEDIAN = FeatureTerm(
    feature_id="atp_site_min_distance_seed_median",
    name="Median minimum ATP-site heavy-atom distance across seeds",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="angstrom",
    description=(
        "Median across fixed seeds of the minimum Euclidean distance between "
        "the rank-1 pose's heavy atoms and the heavy atoms of the approved "
        "ATP-site residue set S."
    ),
)
ATP_SITE_CONTACT_PAIRS_SEED_MEDIAN = FeatureTerm(
    feature_id="atp_site_contact_pairs_seed_median",
    name="Median ATP-site heavy-atom contact-pair count across seeds",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="count",
    description=(
        "Median across fixed seeds of the number of ligand-receptor heavy-atom "
        "pairs within 4.0 angstrom of the approved ATP-site residue set S. "
        "A pair count, not a residue, hydrogen-bond or unique-atom count."
    ),
)
HINGE_MIN_DISTANCE_SEED_MEDIAN = FeatureTerm(
    feature_id="hinge_min_distance_seed_median",
    name="Median minimum hinge heavy-atom distance across seeds",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="angstrom",
    description=(
        "Median across fixed seeds of the minimum Euclidean distance between "
        "the rank-1 pose's heavy atoms and the heavy atoms of the approved "
        "hinge residue set H."
    ),
)
HINGE_CONTACT_PAIRS_SEED_MEDIAN = FeatureTerm(
    feature_id="hinge_contact_pairs_seed_median",
    name="Median hinge heavy-atom contact-pair count across seeds",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="count",
    description=(
        "Median across fixed seeds of the number of ligand-receptor heavy-atom "
        "pairs within 4.0 angstrom of the approved hinge residue set H."
    ),
)

ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2 = FeatureSchema(
    schema_id="atp_site_localization_contact_descriptor_v2",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    terms=(
        VINA_AFFINITY_SEED_MEDIAN,
        VINA_AFFINITY_RANGE_SEED,
        ATP_SITE_MIN_DISTANCE_SEED_MEDIAN,
        ATP_SITE_CONTACT_PAIRS_SEED_MEDIAN,
        HINGE_MIN_DISTANCE_SEED_MEDIAN,
        HINGE_CONTACT_PAIRS_SEED_MEDIAN,
    ),
    purpose=(
        "Additive owner-signed-off receptor-resolved structural representation: "
        "six seed-aggregated values per receptor from rank-1 poses. It reuses "
        "the frozen localization v1 policy as separate provenance and does not "
        "reclassify, filter or delete any pose."
    ),
)
"""Ordered six-term vocabulary; the value order is part of the contract."""

POSE_SELECTION_POLICY = "rank_one_pose_per_seed"
_METHOD_ID = "atp_site_contact_descriptor_v2"
_STATUS_PRIORITY = (
    StructuralMeasurementStatus.RECEPTOR_EXCLUDED,
    StructuralMeasurementStatus.FEATURE_INVALID,
    StructuralMeasurementStatus.EXECUTION_FAILED,
    StructuralMeasurementStatus.NOT_EXECUTED,
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SeedSiteObservation:
    """One seed's rank-1 measurement, or its explicit missingness state."""

    seed: int
    status: StructuralMeasurementStatus
    execution_id: str | None = None
    result_id: str | None = None
    pose_id: str | None = None
    affinity: float | None = None
    measurement: PoseSiteMeasurement | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not is_of_type(self.seed, int):
            raise ValueError("seed must be an integer.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if not is_of_type(self.status, StructuralMeasurementStatus):
            raise ValueError("status must be a StructuralMeasurementStatus.")
        if self.detail is not None and (
            not is_of_type(self.detail, str) or not self.detail
        ):
            raise ValueError("detail must be a non-empty string when present.")
        if self.status is StructuralMeasurementStatus.AVAILABLE:
            if not isinstance(self.measurement, PoseSiteMeasurement):
                raise ValueError("available observations require a measurement.")
            if self.execution_id is None or self.result_id is None:
                raise ValueError(
                    "available observations require execution_id and result_id."
                )
            if self.pose_id is None:
                raise ValueError("available observations require a pose_id.")
            if (
                isinstance(self.affinity, bool)
                or not isinstance(self.affinity, (int, float))
                or not math.isfinite(float(self.affinity))
            ):
                raise ValueError("available observations require a finite affinity.")
        else:
            if self.measurement is not None or self.affinity is not None:
                raise ValueError(
                    "unavailable observations must not carry measurements."
                )
            if self.detail is None:
                raise ValueError("unavailable observations require a detail.")

    @classmethod
    def from_execution(
        cls,
        *,
        seed: int,
        execution: DockingExecutionSuccess,
        receptor: ReceptorSiteGeometry,
        contact_cutoff_angstrom: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    ) -> "SeedSiteObservation":
        """Measure one successful execution's rank-1 pose against one receptor."""
        if not is_of_type(execution, DockingExecutionSuccess):
            raise ValueError("execution must be a DockingExecutionSuccess.")
        try:
            pose_result = rank_one_pose(execution)
            affinity = float(project_vina_affinity(execution).values[0])
            measurement = measure_pose_site_geometry(
                geometry=pose_result.pose.geometry,
                receptor=receptor,
                contact_cutoff_angstrom=contact_cutoff_angstrom,
            )
        except ValueError as error:
            # An executed, successfully parsed job may still have no valid
            # rank-1 descriptor. This is not an engine execution failure.
            return cls.invalid(
                seed=seed,
                execution_id=execution.execution_id,
                result_id=execution.result.result_id,
                detail=f"{type(error).__name__}: {error}",
            )
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.AVAILABLE,
            execution_id=execution.execution_id,
            result_id=execution.result.result_id,
            pose_id=pose_result.pose.pose_id,
            affinity=affinity,
            measurement=measurement,
        )

    @classmethod
    def from_failure(
        cls,
        *,
        seed: int,
        failure: DockingExecutionFailure,
    ) -> "SeedSiteObservation":
        """Represent a failed execution without inventing a value."""
        if not is_of_type(failure, DockingExecutionFailure):
            raise ValueError("failure must be a DockingExecutionFailure.")
        detail = f"{failure.failure.stage.value}/{failure.failure.category.value}"
        if failure.failure.message:
            detail = f"{detail}: {failure.failure.message}"
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.EXECUTION_FAILED,
            execution_id=failure.execution_id,
            detail=detail,
        )

    @classmethod
    def not_executed(cls, *, seed: int) -> "SeedSiteObservation":
        """Represent a seed that was never scheduled."""
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.NOT_EXECUTED,
            detail="seed was not executed",
        )

    @classmethod
    def invalid(
        cls,
        *,
        seed: int,
        detail: str,
        execution_id: str | None = None,
        result_id: str | None = None,
    ) -> "SeedSiteObservation":
        """Represent an execution whose approved descriptors are invalid."""
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.FEATURE_INVALID,
            execution_id=execution_id,
            result_id=result_id,
            detail=detail,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class AtpSiteFeatureRecord:
    """One compound-receptor block of the approved six-value representation."""

    compound: CompoundIdentity
    receptor_state: ReceptorStateIdentity
    receptor_id: str
    schema: FeatureSchema
    observations: tuple[SeedSiteObservation, ...]
    status: StructuralMeasurementStatus
    feature: ReceptorFeatureVector | None
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")
        if not is_of_type(self.receptor_state, ReceptorStateIdentity):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")
        if not is_of_type(self.receptor_id, str) or not self.receptor_id:
            raise ValueError("receptor_id must be a non-empty string.")
        if self.schema != ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2:
            raise ValueError("record schema must be the approved v2 schema.")
        if not is_of_type(self.observations, tuple) or not all(
            is_of_type(item, SeedSiteObservation) for item in self.observations
        ):
            raise ValueError("observations must be a tuple of SeedSiteObservation.")
        if not self.observations or len(
            {item.seed for item in self.observations}
        ) != len(self.observations):
            raise ValueError("record observations must have unique seeds.")
        if not is_of_type(self.status, StructuralMeasurementStatus):
            raise ValueError("status must be a StructuralMeasurementStatus.")
        missing_statuses = {
            item.status
            for item in self.observations
            if item.status is not StructuralMeasurementStatus.AVAILABLE
        }
        expected_status = (
            next(value for value in _STATUS_PRIORITY if value in missing_statuses)
            if missing_statuses
            else StructuralMeasurementStatus.AVAILABLE
        )
        if self.status is not expected_status:
            raise ValueError("record status contradicts its seed observations.")
        if not is_of_type(self.reasons, tuple) or not all(
            is_of_type(reason, str) and reason for reason in self.reasons
        ):
            raise ValueError("reasons must be a tuple of non-empty strings.")
        if self.status is StructuralMeasurementStatus.AVAILABLE:
            if not isinstance(self.feature, ReceptorFeatureVector):
                raise ValueError("available records require a feature vector.")
            if (
                self.feature.compound != self.compound
                or self.feature.receptor_state != self.receptor_state
                or self.feature.schema != self.schema
            ):
                raise ValueError("feature identities and schema must match the record.")
            if self.reasons:
                raise ValueError("available records must not carry reasons.")
        else:
            if self.feature is not None:
                raise ValueError("unavailable records must not carry a feature.")
            if not self.reasons:
                raise ValueError("unavailable records require reasons.")

    @property
    def values(self) -> tuple[float, ...]:
        """Return the six approved values when the block is available."""
        if self.feature is None:
            raise ValueError("unavailable records have no values.")
        return tuple(float(value) for value in self.feature.values)


def rank_one_pose(execution: DockingExecutionSuccess) -> DockingPoseResult:
    """Return the unique source-reported rank-1 pose of one execution.

    ``pyedel.features.docking_projection`` implements the same rule privately.
    It is not exported, and the approved contract requires this selection rule
    publicly, so the rule is restated here without tuple-order fallback.
    """
    if not is_of_type(execution, DockingExecutionSuccess):
        raise ValueError("execution must be a DockingExecutionSuccess.")
    best = tuple(
        pose_result
        for pose_result in execution.result.pose_results
        if pose_result.rank == 1
    )
    if len(best) != 1:
        raise ValueError(
            "Structural projection requires exactly one pose with rank == 1."
        )
    if not best[0].pose.geometry.atoms:
        raise AtpSiteGeometryError("rank-1 pose carries no atoms.")
    return best[0]


def _validate_seeds(expected_seeds: tuple[int, ...]) -> None:
    if not is_of_type(expected_seeds, tuple) or len(expected_seeds) < 2:
        raise ValueError("expected_seeds must contain at least two seeds for a range.")
    if any(
        isinstance(seed, bool) or not is_of_type(seed, int) or seed < 0
        for seed in expected_seeds
    ):
        raise ValueError("expected_seeds must be non-negative integers.")
    if len(set(expected_seeds)) != len(expected_seeds):
        raise ValueError("expected_seeds must be distinct.")


def _finite_affinity(observation: SeedSiteObservation) -> float:
    """Return one validated finite affinity from an available observation."""
    if observation.affinity is None:
        raise ValueError("available observation lost its affinity.")
    value = float(observation.affinity)
    if not math.isfinite(value):
        raise ValueError("affinities must be finite.")
    return value


def _digest(
    observations: tuple[SeedSiteObservation, ...],
    receptor: ReceptorSiteGeometry,
) -> str:
    parts = [f"receptor:{receptor.receptor_id}:{receptor.source_sha256}"]
    parts.extend(
        (
            f"chain:{','.join(receptor.chain_ids)}",
            "site:" + ",".join(residue.label for residue in receptor.site_residues),
            "hinge:" + ",".join(residue.label for residue in receptor.hinge_residues),
            "frame:"
            + (
                receptor.coordinate_frame.frame_id
                if receptor.coordinate_frame is not None
                else "UNVERIFIED"
            ),
        )
    )
    for observation in sorted(observations, key=lambda item: item.seed):
        if observation.measurement is None:
            parts.append(f"{observation.seed}:{observation.status.value}")
            continue
        measurement = observation.measurement
        parts.append(
            "|".join(
                (
                    str(observation.seed),
                    str(observation.execution_id),
                    str(observation.result_id),
                    str(observation.pose_id),
                    _finite_affinity(observation).hex(),
                    float(measurement.d_min_site).hex(),
                    str(measurement.contact_pairs_site),
                    float(measurement.d_min_hinge).hex(),
                    str(measurement.contact_pairs_hinge),
                )
            )
        )
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()


def project_atp_site_features(
    *,
    compound: CompoundIdentity,
    receptor_state: ReceptorStateIdentity,
    receptor: ReceptorSiteGeometry,
    observations: tuple[SeedSiteObservation, ...],
    expected_seeds: tuple[int, ...],
) -> AtpSiteFeatureRecord:
    """Aggregate declared seed observations into the six-value block.

    All declared seeds must be available for a value. Otherwise the record carries
    an explicit missingness status and reasons, and no value is imputed: an
    observed zero stays a measured zero, and a missing measurement never
    becomes zero.
    """
    _validate_seeds(expected_seeds)
    if not is_of_type(compound, CompoundIdentity):
        raise ValueError("compound must be a CompoundIdentity.")
    if not is_of_type(receptor_state, ReceptorStateIdentity):
        raise ValueError("receptor_state must be a ReceptorStateIdentity.")
    if not is_of_type(receptor, ReceptorSiteGeometry):
        raise ValueError("receptor must be a ReceptorSiteGeometry.")
    if not is_of_type(observations, tuple) or len(observations) != len(expected_seeds):
        raise ValueError("observations must contain all expected seeds.")
    if not all(is_of_type(item, SeedSiteObservation) for item in observations):
        raise ValueError("observations must be SeedSiteObservation values.")
    if tuple(sorted(item.seed for item in observations)) != tuple(
        sorted(expected_seeds)
    ):
        raise ValueError("observations must match the expected seeds exactly.")

    available = tuple(
        observation
        for observation in observations
        if observation.status is StructuralMeasurementStatus.AVAILABLE
    )
    if len(available) == len(expected_seeds):
        measurements = tuple(observation.measurement for observation in available)
        if any(measurement is None for measurement in measurements):
            raise ValueError("available observation lost its measurement.")
        affinities = tuple(_finite_affinity(observation) for observation in available)
        site_distances = tuple(
            measurement.d_min_site
            for measurement in measurements
            if measurement is not None
        )
        site_contacts = tuple(
            measurement.contact_pairs_site
            for measurement in measurements
            if measurement is not None
        )
        hinge_distances = tuple(
            measurement.d_min_hinge
            for measurement in measurements
            if measurement is not None
        )
        hinge_contacts = tuple(
            measurement.contact_pairs_hinge
            for measurement in measurements
            if measurement is not None
        )
        values = (
            float(statistics.median(affinities)),
            float(max(affinities) - min(affinities)),
            float(statistics.median(site_distances)),
            float(statistics.median(site_contacts)),
            float(statistics.median(hinge_distances)),
            float(statistics.median(hinge_contacts)),
        )
        vector = ReceptorFeatureVector(
            compound=compound,
            receptor_state=receptor_state,
            schema=ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2,
            values=values,
            provenance=RepresentationProvenance(
                source_kind=FeatureSourceKind.COMPUTED,
                method_id=_METHOD_ID,
                source_reference=(
                    f"sha256:{_digest(observations, receptor)}"
                    f";policy:{POSE_SELECTION_POLICY}"
                ),
            ),
        )
        return AtpSiteFeatureRecord(
            compound=compound,
            receptor_state=receptor_state,
            receptor_id=receptor.receptor_id,
            schema=ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2,
            observations=observations,
            status=StructuralMeasurementStatus.AVAILABLE,
            feature=vector,
            reasons=(),
        )

    present = {observation.status for observation in observations}
    status = next(value for value in _STATUS_PRIORITY if value in present)
    reasons = tuple(
        f"{observation.seed}:{observation.status.value}:{observation.detail}"
        for observation in sorted(observations, key=lambda item: item.seed)
        if observation.status is not StructuralMeasurementStatus.AVAILABLE
    )
    return AtpSiteFeatureRecord(
        compound=compound,
        receptor_state=receptor_state,
        receptor_id=receptor.receptor_id,
        schema=ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2,
        observations=observations,
        status=status,
        feature=None,
        reasons=reasons,
    )
