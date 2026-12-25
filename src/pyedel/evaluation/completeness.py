"""Matched complete-case availability for receptor-dependent evaluation.

Missing or failed executions are missing data. They are never converted to zero
and are never imputed. A compound enters a matched A/B/C/D comparison only when
every required ``(compound, chain, seed)`` execution is explicitly complete in
every configuration.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

from pyedel.evaluation._validation import is_of_type
from pyedel.receptors.execution import ChainExecutionKey


__all__ = [
    "CompleteCaseMask",
    "ExecutionObservation",
    "MatchedCompleteCaseMask",
    "MissingnessPolicy",
    "ObservationStatus",
    "build_complete_case_mask",
    "build_matched_complete_case_mask",
]


class ObservationStatus(StrEnum):
    """Observed availability state of one planned execution."""

    COMPLETE = "complete"
    FAILED = "failed"


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionObservation:
    """One explicit execution observation; absence means missing."""

    key: ChainExecutionKey
    status: ObservationStatus

    def __post_init__(self) -> None:
        """Validate the observation contract."""
        if not is_of_type(self.key, ChainExecutionKey):
            raise ValueError("key must be a ChainExecutionKey.")
        if not is_of_type(self.status, ObservationStatus):
            raise ValueError("status must be an ObservationStatus.")


@dataclass(frozen=True, slots=True, kw_only=True)
class MissingnessPolicy:
    """Frozen missing-data policy; imputation is not permitted."""

    policy_id: str = "matched_complete_case_v1"
    failed_is_missing: bool = True
    imputation: bool = False

    def __post_init__(self) -> None:
        """Reject policies that would silently convert missing data."""
        if not is_of_type(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id must be a non-empty string.")
        if self.failed_is_missing is not True:
            raise ValueError("failed_is_missing must be True.")
        if self.imputation is not False:
            raise ValueError("imputation must be False.")


def _validate_required_keys(
    required_keys: tuple[ChainExecutionKey, ...],
) -> tuple[ChainExecutionKey, ...]:
    """Validate and return a deterministic required-key tuple."""
    if not is_of_type(required_keys, tuple) or not required_keys:
        raise ValueError("required_keys must be a non-empty tuple.")
    if not all(is_of_type(key, ChainExecutionKey) for key in required_keys):
        raise ValueError("required_keys must contain ChainExecutionKey values.")
    if len(set(required_keys)) != len(required_keys):
        raise ValueError("required_keys must not contain duplicates.")
    return tuple(
        sorted(
            required_keys, key=lambda item: (item.compound_id, item.chain_id, item.seed)
        )
    )


def _observations_by_key(
    observations: tuple[ExecutionObservation, ...],
) -> dict[ChainExecutionKey, ObservationStatus]:
    """Index observations and reject duplicate/conflicting records."""
    indexed: dict[ChainExecutionKey, ObservationStatus] = {}
    if not is_of_type(observations, tuple):
        raise ValueError("observations must be a tuple.")
    for observation in observations:
        if not is_of_type(observation, ExecutionObservation):
            raise ValueError("observations must contain ExecutionObservation values.")
        if observation.key in indexed:
            raise ValueError(f"duplicate observation for {observation.key.key}.")
        indexed[observation.key] = observation.status
    return indexed


@dataclass(frozen=True, slots=True, kw_only=True)
class CompleteCaseMask:
    """Complete-case availability for one configuration."""

    configuration_id: str
    policy_id: str
    required_keys: tuple[ChainExecutionKey, ...]
    complete_compound_ids: tuple[str, ...]
    missing_compound_ids: tuple[str, ...]
    missing_keys: tuple[ChainExecutionKey, ...]

    def __post_init__(self) -> None:
        """Validate mask consistency without reinterpreting missingness."""
        if (
            not is_of_type(self.configuration_id, str)
            or not self.configuration_id.strip()
        ):
            raise ValueError("configuration_id must be a non-empty string.")
        if not is_of_type(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError("policy_id must be a non-empty string.")
        if not is_of_type(self.required_keys, tuple) or not self.required_keys:
            raise ValueError("required_keys must be a non-empty tuple.")
        if not is_of_type(self.complete_compound_ids, tuple):
            raise ValueError("complete_compound_ids must be a tuple.")
        if not is_of_type(self.missing_compound_ids, tuple):
            raise ValueError("missing_compound_ids must be a tuple.")
        if not is_of_type(self.missing_keys, tuple):
            raise ValueError("missing_keys must be a tuple.")
        if set(self.complete_compound_ids) & set(self.missing_compound_ids):
            raise ValueError("complete and missing compounds must be disjoint.")

    def record(self) -> dict[str, object]:
        """Return a deterministic serialization record."""
        return {
            "configuration_id": self.configuration_id,
            "policy_id": self.policy_id,
            "required_keys": [item.record() for item in self.required_keys],
            "complete_compound_ids": list(self.complete_compound_ids),
            "missing_compound_ids": list(self.missing_compound_ids),
            "missing_keys": [item.record() for item in self.missing_keys],
        }


def build_complete_case_mask(
    *,
    configuration_id: str,
    observations: tuple[ExecutionObservation, ...],
    required_keys: tuple[ChainExecutionKey, ...],
    policy: MissingnessPolicy | None = None,
) -> CompleteCaseMask:
    """Build one configuration's complete-case mask.

    A compound is complete only when every required key for that compound is
    present with status COMPLETE. A failed or absent key makes the compound
    missing; no value is fabricated.
    """
    policy = policy or MissingnessPolicy()
    if not is_of_type(policy, MissingnessPolicy):
        raise ValueError("policy must be a MissingnessPolicy.")
    keys = _validate_required_keys(required_keys)
    indexed = _observations_by_key(observations)
    compounds = tuple(sorted({key.compound_id for key in keys}))
    complete: list[str] = []
    missing: list[str] = []
    missing_keys: list[ChainExecutionKey] = []
    for compound_id in compounds:
        compound_keys = tuple(key for key in keys if key.compound_id == compound_id)
        absent = tuple(
            key
            for key in compound_keys
            if indexed.get(key) is not ObservationStatus.COMPLETE
        )
        if absent:
            missing.append(compound_id)
            missing_keys.extend(absent)
        else:
            complete.append(compound_id)
    return CompleteCaseMask(
        configuration_id=configuration_id,
        policy_id=policy.policy_id,
        required_keys=keys,
        complete_compound_ids=tuple(complete),
        missing_compound_ids=tuple(missing),
        missing_keys=tuple(missing_keys),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class MatchedCompleteCaseMask:
    """Intersection of complete compounds across configurations A/B/C/D."""

    policy_id: str
    configurations: tuple[str, ...]
    required_keys: tuple[ChainExecutionKey, ...]
    compound_ids: tuple[str, ...]
    dropped_compound_ids: tuple[str, ...]
    missing_by_configuration: Mapping[str, tuple[ChainExecutionKey, ...]]

    def __post_init__(self) -> None:
        """Validate the matched mask and its per-configuration gaps."""
        if not is_of_type(self.configurations, tuple) or not self.configurations:
            raise ValueError("configurations must be a non-empty tuple.")
        if len(set(self.configurations)) != len(self.configurations):
            raise ValueError("configurations must not contain duplicates.")
        if set(self.compound_ids) & set(self.dropped_compound_ids):
            raise ValueError("matched and dropped compounds must be disjoint.")
        if set(self.missing_by_configuration) != set(self.configurations):
            raise ValueError("missing_by_configuration must cover every configuration.")

    def record(self) -> dict[str, object]:
        """Return a deterministic serialization record."""
        return {
            "policy_id": self.policy_id,
            "configurations": list(self.configurations),
            "compound_ids": list(self.compound_ids),
            "dropped_compound_ids": list(self.dropped_compound_ids),
            "missing_by_configuration": {
                configuration: [item.record() for item in keys]
                for configuration, keys in sorted(self.missing_by_configuration.items())
            },
        }


def build_matched_complete_case_mask(
    *,
    observations_by_configuration: Mapping[str, tuple[ExecutionObservation, ...]],
    required_keys: tuple[ChainExecutionKey, ...],
    policy: MissingnessPolicy | None = None,
) -> MatchedCompleteCaseMask:
    """Intersect complete-case compounds across all configurations.

    This is the matched A/B/C/D decision. A compound is retained only if it is
    complete in every configuration. Dropped compounds and their missing keys
    remain explicit; no imputation or configuration-specific row selection is
    performed.
    """
    policy = policy or MissingnessPolicy()
    if not is_of_type(policy, MissingnessPolicy):
        raise ValueError("policy must be a MissingnessPolicy.")
    if (
        not is_of_type(observations_by_configuration, Mapping)
        or not observations_by_configuration
    ):
        raise ValueError("observations_by_configuration must be a non-empty mapping.")
    keys = _validate_required_keys(required_keys)
    configurations = tuple(sorted(observations_by_configuration))
    if any(not is_of_type(name, str) or not name.strip() for name in configurations):
        raise ValueError("configuration identifiers must be non-empty strings.")
    masks = {
        name: build_complete_case_mask(
            configuration_id=name,
            observations=observations_by_configuration[name],
            required_keys=keys,
            policy=policy,
        )
        for name in configurations
    }
    complete_sets = [set(mask.complete_compound_ids) for mask in masks.values()]
    matched = tuple(sorted(complete_sets[0].intersection(*complete_sets[1:])))
    universe = tuple(sorted({key.compound_id for key in keys}))
    dropped = tuple(compound for compound in universe if compound not in set(matched))
    return MatchedCompleteCaseMask(
        policy_id=policy.policy_id,
        configurations=configurations,
        required_keys=keys,
        compound_ids=matched,
        dropped_compound_ids=dropped,
        missing_by_configuration={
            name: masks[name].missing_keys for name in configurations
        },
    )
