"""Tests for matched complete-case availability and missingness policy."""

from __future__ import annotations

from typing import cast

import pytest

from pyedel.evaluation.completeness import (
    ExecutionObservation,
    MissingnessPolicy,
    ObservationStatus,
    build_complete_case_mask,
    build_matched_complete_case_mask,
)
from pyedel.receptors.execution import ChainExecutionKey


def _key(compound: str, chain: str, seed: int = 20261110) -> ChainExecutionKey:
    return ChainExecutionKey(compound_id=compound, chain_id=chain, seed=seed)


def _complete(*keys: ChainExecutionKey) -> tuple[ExecutionObservation, ...]:
    return tuple(
        ExecutionObservation(key=key, status=ObservationStatus.COMPLETE) for key in keys
    )


def test_failed_execution_is_missing_not_zero() -> None:
    keys = (_key("CMPD_000001", "4GCJA"), _key("CMPD_000002", "4GCJA"))
    observations = _complete(keys[0]) + (
        ExecutionObservation(key=keys[1], status=ObservationStatus.FAILED),
    )

    mask = build_complete_case_mask(
        configuration_id="A",
        observations=observations,
        required_keys=keys,
    )

    assert mask.complete_compound_ids == ("CMPD_000001",)
    assert mask.missing_compound_ids == ("CMPD_000002",)
    assert mask.missing_keys == (keys[1],)


def test_matched_mask_keeps_only_compounds_complete_in_every_configuration() -> None:
    keys = (
        _key("CMPD_000001", "4GCJA"),
        _key("CMPD_000002", "4GCJA"),
        _key("CMPD_000001", "3PY1A"),
        _key("CMPD_000002", "3PY1A"),
    )
    config_a = _complete(*keys)
    config_b = _complete(keys[0], keys[2], keys[3])  # missing key 1

    matched = build_matched_complete_case_mask(
        observations_by_configuration={"A": config_a, "B": config_b},
        required_keys=keys,
    )

    assert matched.compound_ids == ("CMPD_000001",)
    assert matched.dropped_compound_ids == ("CMPD_000002",)
    assert matched.missing_by_configuration["B"] == (keys[1],)


def test_matched_mask_requires_all_configurations_to_be_present() -> None:
    keys = (_key("CMPD_000001", "4GCJA"),)
    with pytest.raises(ValueError, match="mapping"):
        build_matched_complete_case_mask(
            observations_by_configuration={},
            required_keys=keys,
        )


def test_policy_rejects_imputation_and_failed_as_value() -> None:
    with pytest.raises(ValueError, match="imputation"):
        MissingnessPolicy(imputation=True)
    with pytest.raises(ValueError, match="failed_is_missing"):
        MissingnessPolicy(failed_is_missing=False)


def test_duplicate_observations_are_rejected() -> None:
    key = _key("CMPD_000001", "4GCJA")
    with pytest.raises(ValueError, match="duplicate"):
        build_complete_case_mask(
            configuration_id="A",
            observations=_complete(key) + _complete(key),
            required_keys=(key,),
        )


def test_matched_mask_drops_all_compounds_when_complete_sets_are_disjoint() -> None:
    keys = (_key("CMPD_000001", "4GCJA"), _key("CMPD_000002", "4GCJA"))
    matched = build_matched_complete_case_mask(
        observations_by_configuration={
            "A": _complete(keys[0]),
            "B": _complete(keys[1]),
        },
        required_keys=keys,
    )
    assert matched.compound_ids == ()
    assert matched.dropped_compound_ids == ("CMPD_000001", "CMPD_000002")


def test_execution_observation_rejects_untyped_status() -> None:
    with pytest.raises(ValueError, match="status must be an ObservationStatus"):
        ExecutionObservation(
            key=_key("CMPD_000001", "4GCJA"),
            status=cast(ObservationStatus, "complete"),
        )
