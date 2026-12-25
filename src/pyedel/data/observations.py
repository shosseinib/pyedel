"""Experimental observation contracts."""

import re
from dataclasses import dataclass, field

from pyedel._validation import is_of_type
from pyedel.data.assays import AssayIdentity
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.endpoints import (
    ConcentrationEndpoint,
    EndpointValue,
    ExperimentalDeltaG,
)
from pyedel.data.targets import ExternalIdentifier, TargetIdentity


__all__ = [
    "ExperimentalMeasurement",
    "ExperimentalObservation",
]


_OBSERVATION_ID_PATTERN = re.compile(r"OBS_[0-9]{6}")


def _validate_external_identifiers(
    field_name: str,
    identifiers: tuple[ExternalIdentifier, ...],
) -> None:
    """Validate immutable source-record identifiers without rewriting them."""
    if not is_of_type(identifiers, tuple):
        raise ValueError(f"{field_name} must be a tuple.")

    if not all(
        map(
            lambda identifier: is_of_type(
                identifier,
                ExternalIdentifier,
            ),
            identifiers,
        )
    ):
        raise ValueError(f"Every {field_name} item must be an ExternalIdentifier.")

    keys = tuple(
        map(
            lambda identifier: (
                identifier.namespace.casefold(),
                identifier.value,
            ),
            identifiers,
        )
    )

    if len(set(keys)) != len(keys):
        raise ValueError(f"{field_name} must not contain duplicates.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentalMeasurement:
    """One source-preserved experimental measurement within an observation."""

    assay: AssayIdentity
    endpoint: EndpointValue
    source_record_identifiers: tuple[ExternalIdentifier, ...] = ()

    def __post_init__(self) -> None:
        """Validate assay, endpoint, and source-record provenance."""
        if not is_of_type(self.assay, AssayIdentity):
            raise ValueError("assay must be an AssayIdentity.")

        if not is_of_type(
            self.endpoint,
            (ConcentrationEndpoint, ExperimentalDeltaG),
        ):
            raise ValueError("endpoint must be an EndpointValue.")

        _validate_external_identifiers(
            "source_record_identifiers",
            self.source_record_identifiers,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentalObservation:
    """Stable compound-target observation preserving experimental repeats."""

    observation_id: str
    target: TargetIdentity = field(compare=False)
    compound: CompoundIdentity = field(compare=False)
    measurements: tuple[ExperimentalMeasurement, ...] = field(compare=False)

    def __post_init__(self) -> None:
        """Validate observation identity and biological composition."""
        if not is_of_type(self.observation_id, str):
            raise ValueError("observation_id must be a string.")

        if not self.observation_id:
            raise ValueError("observation_id must not be empty.")

        if self.observation_id != self.observation_id.strip():
            raise ValueError("observation_id must not contain surrounding whitespace.")

        if _OBSERVATION_ID_PATTERN.fullmatch(self.observation_id) is None:
            raise ValueError("observation_id must use the form OBS_<six_digit_serial>.")

        if self.observation_id.endswith("_000000"):
            raise ValueError("observation_id serial must be between 000001 and 999999.")

        if not is_of_type(self.target, TargetIdentity):
            raise ValueError("target must be a TargetIdentity.")

        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")

        if not is_of_type(self.measurements, tuple):
            raise ValueError("measurements must be a tuple.")

        if not self.measurements:
            raise ValueError("measurements must not be empty.")

        if not all(
            map(
                lambda measurement: is_of_type(
                    measurement,
                    ExperimentalMeasurement,
                ),
                self.measurements,
            )
        ):
            raise ValueError(
                "Every measurements item must be an ExperimentalMeasurement."
            )
