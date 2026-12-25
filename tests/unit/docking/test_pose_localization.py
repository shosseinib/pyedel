"""Tests for the uniform pose-localization QC policy."""

from __future__ import annotations

import pytest

from pyedel.docking.pose_localization_policy import (
    PoseLocalizationFlag,
    PoseLocalizationMeasurement,
    PoseLocalizationPolicy,
    classify_pose_localization,
    sensitivity_pose_ids,
)


def _m(
    pose_id: str, distance: float | None, lig: float | None, ref: float | None
) -> PoseLocalizationMeasurement:
    return PoseLocalizationMeasurement(
        pose_id=pose_id,
        centroid_distance=distance,
        ligand_atom_coverage=lig,
        reference_atom_coverage=ref,
    )


def test_localized_and_peripheral_use_uniform_thresholds() -> None:
    assert (
        classify_pose_localization(_m("p1", 4.9, 0.5, 0.5))
        is PoseLocalizationFlag.LOCALIZED
    )
    assert (
        classify_pose_localization(_m("p2", 5.1, 0.9, 0.9))
        is PoseLocalizationFlag.PERIPHERAL
    )
    assert (
        classify_pose_localization(_m("p3", 1.0, 0.49, 0.9))
        is PoseLocalizationFlag.PERIPHERAL
    )


def test_missing_reference_is_not_assessable() -> None:
    assert (
        classify_pose_localization(_m("p1", None, 1.0, 1.0))
        is PoseLocalizationFlag.NOT_ASSESSABLE
    )


def test_sensitivity_subset_is_localized_only_and_activity_independent() -> None:
    measurements = (
        _m("p2", 5.1, 0.9, 0.9),
        _m("p1", 1.0, 1.0, 1.0),
        _m("p3", None, 1.0, 1.0),
    )
    assert sensitivity_pose_ids(measurements) == ("p1",)


def test_policy_rejects_invalid_thresholds() -> None:
    with pytest.raises(ValueError, match="at most 1.0"):
        PoseLocalizationPolicy(min_ligand_atom_coverage=1.1)
    with pytest.raises(ValueError, match="non-negative"):
        PoseLocalizationPolicy(max_centroid_distance=-1.0)
