"""Uniform pose-localization QC policy for receptor-dependent docking features.

The policy is independent of docking affinity, activity labels and predictive
performance. It flags poses that are not localized to the reference ATP-site
region; the primary analysis keeps all raw poses, while the prespecified
sensitivity analysis repeats the analysis without non-localized poses.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from pyedel.docking._validation import has_runtime_type


__all__ = [
    "PoseLocalizationFlag",
    "PoseLocalizationMeasurement",
    "PoseLocalizationPolicy",
    "classify_pose_localization",
    "sensitivity_pose_ids",
]


class PoseLocalizationFlag(StrEnum):
    """Uniform localization flag for one pose."""

    LOCALIZED = "localized"
    PERIPHERAL = "peripheral"
    NOT_ASSESSABLE = "not_assessable"


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseLocalizationPolicy:
    """Frozen, receptor-independent localization thresholds."""

    policy_id: str = "atp_site_localization_uniform_v1"
    max_centroid_distance: float = 5.0
    min_ligand_atom_coverage: float = 0.5
    min_reference_atom_coverage: float = 0.5
    sensitivity_rule_id: str = "exclude_nonlocalized_pose_sensitivity_v1"

    def __post_init__(self) -> None:
        """Validate the uniform thresholds and identifiers."""
        for name in ("policy_id", "sensitivity_rule_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        for name in (
            "max_centroid_distance",
            "min_ligand_atom_coverage",
            "min_reference_atom_coverage",
        ):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative number.")
        for name in ("min_ligand_atom_coverage", "min_reference_atom_coverage"):
            if getattr(self, name) > 1.0:
                raise ValueError(f"{name} must be at most 1.0.")


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseLocalizationMeasurement:
    """Observed pose localization metrics; missing values are explicit."""

    pose_id: str
    centroid_distance: float | None
    ligand_atom_coverage: float | None
    reference_atom_coverage: float | None

    def __post_init__(self) -> None:
        """Validate identity and optional non-negative measurements."""
        if not has_runtime_type(self.pose_id, str) or not self.pose_id.strip():
            raise ValueError("pose_id must be a non-empty string.")
        for name in (
            "centroid_distance",
            "ligand_atom_coverage",
            "reference_atom_coverage",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or value < 0
            ):
                raise ValueError(f"{name} must be a non-negative number or None.")
        for name in ("ligand_atom_coverage", "reference_atom_coverage"):
            value = getattr(self, name)
            if value is not None and value > 1.0:
                raise ValueError(f"{name} must be at most 1.0.")


def classify_pose_localization(
    measurement: PoseLocalizationMeasurement,
    *,
    policy: PoseLocalizationPolicy | None = None,
) -> PoseLocalizationFlag:
    """Classify one pose using the uniform, prespecified thresholds."""
    policy = policy or PoseLocalizationPolicy()
    if not has_runtime_type(measurement, PoseLocalizationMeasurement):
        raise ValueError("measurement must be a PoseLocalizationMeasurement.")
    if not has_runtime_type(policy, PoseLocalizationPolicy):
        raise ValueError("policy must be a PoseLocalizationPolicy.")
    if (
        measurement.centroid_distance is None
        or measurement.ligand_atom_coverage is None
        or measurement.reference_atom_coverage is None
    ):
        return PoseLocalizationFlag.NOT_ASSESSABLE
    if (
        measurement.centroid_distance <= policy.max_centroid_distance
        and measurement.ligand_atom_coverage >= policy.min_ligand_atom_coverage
        and measurement.reference_atom_coverage >= policy.min_reference_atom_coverage
    ):
        return PoseLocalizationFlag.LOCALIZED
    return PoseLocalizationFlag.PERIPHERAL


def sensitivity_pose_ids(
    measurements: tuple[PoseLocalizationMeasurement, ...],
    *,
    policy: PoseLocalizationPolicy | None = None,
) -> tuple[str, ...]:
    """Return the prespecified sensitivity subset: localized poses only."""
    policy = policy or PoseLocalizationPolicy()
    if not has_runtime_type(measurements, tuple) or not measurements:
        raise ValueError("measurements must be a non-empty tuple.")
    ids: list[str] = []
    for measurement in measurements:
        if not has_runtime_type(measurement, PoseLocalizationMeasurement):
            raise ValueError(
                "measurements must contain PoseLocalizationMeasurement values."
            )
        if (
            classify_pose_localization(measurement, policy=policy)
            is PoseLocalizationFlag.LOCALIZED
        ):
            ids.append(measurement.pose_id)
    if len(set(ids)) != len(ids):
        raise ValueError("measurements must not repeat a pose_id.")
    return tuple(sorted(ids))
