"""Operational label materialization from source experimental observations.

The scientific prediction unit is one curated compound. One compatible
quantitative, uncensored source measurement contributes its own reported
affinity. Several compatible measurements of the same compound contribute one
label defined as their unweighted arithmetic mean in pKi space; they never
become independent training rows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import StrEnum

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.endpoints import (
    ConcentrationEndpoint,
    ConcentrationEndpointKind,
    ConcentrationUnit,
    EndpointRelation,
    is_censored,
)
from pyedel.data.observations import ExperimentalMeasurement, ExperimentalObservation
from pyedel.evaluation._validation import is_of_type
from pyedel.modeling.contracts import RegressionTarget


__all__ = [
    "LabelAggregation",
    "LabelCompatibilityError",
    "OperationalLabelSet",
    "PredictionLabel",
    "build_operational_labels",
    "pki_from_concentration",
]


LABEL_UNIT = "pKi"
AGGREGATION_RULE = "conditional_arithmetic_mean_in_pki_space"
SERIES_ID = "pki_affinity"

_NANOMOLAR_PER_UNIT: dict[ConcentrationUnit, float] = {
    ConcentrationUnit.M: 1e9,
    ConcentrationUnit.MM: 1e6,
    ConcentrationUnit.UM: 1e3,
    ConcentrationUnit.NM: 1.0,
    ConcentrationUnit.PM: 1e-3,
    ConcentrationUnit.FM: 1e-6,
}


class LabelAggregation(StrEnum):
    """How compatible source measurements become one prediction label."""

    SINGLE = "single"
    ARITHMETIC_MEAN = "arithmetic_mean"


class LabelCompatibilityError(ValueError):
    """Raised when source evidence cannot form one compatible label."""

    def __init__(
        self,
        *,
        compound_id: str,
        reason: str,
        evidence: tuple[str, ...] = (),
    ) -> None:
        """Build a failure message that names the member and its evidence."""
        detail = "; ".join(evidence) if evidence else "no additional evidence"
        self.compound_id = compound_id
        self.reason = reason
        self.evidence = evidence
        super().__init__(f"{compound_id}: {reason} [{detail}]")


def pki_from_concentration(endpoint: ConcentrationEndpoint) -> float:
    """Return pKi for one uncensored Ki concentration endpoint.

    Parameters
    ----------
    endpoint : ConcentrationEndpoint
        Experimental Ki with an equality relation and explicit concentration
        unit. Other endpoint kinds and censored observations are not accepted.

    Returns
    -------
    float
        Dimensionless pKi, calculated without rounding or clamping.

    Raises
    ------
    ValueError
        If the input is not a concentration endpoint, is not uncensored Ki,
        or the converted concentration is not finite and positive.

    Notes
    -----
    pKi is defined as ``-log10(Ki / 1 M)``. This is a unit conversion and
    transformation of an experimental endpoint, not a docking-score mapping.
    """
    if not is_of_type(endpoint, ConcentrationEndpoint):
        raise ValueError("endpoint must be a ConcentrationEndpoint.")
    if endpoint.kind is not ConcentrationEndpointKind.KI:
        raise ValueError(
            f"pKi is defined only for a Ki endpoint; got {endpoint.kind.value}."
        )
    if endpoint.relation is not EndpointRelation.EQ or is_censored(endpoint):
        raise ValueError("pKi requires an uncensored endpoint relation.")

    nanomolar = endpoint.value * _NANOMOLAR_PER_UNIT[endpoint.unit]
    if not math.isfinite(nanomolar) or nanomolar <= 0.0:
        raise ValueError("converted concentration must be finite and positive.")
    return 9.0 - math.log10(nanomolar)


def _record_keys(
    measurements: tuple[ExperimentalMeasurement, ...],
) -> tuple[tuple[str, str], ...]:
    """Return every source-record key of one compound's measurements."""
    return tuple(
        (identifier.namespace, identifier.value)
        for measurement in measurements
        for identifier in measurement.source_record_identifiers
    )


def _mean(values: tuple[float, ...]) -> float:
    """Return the unweighted arithmetic mean."""
    return math.fsum(values) / len(values)


def _population_standard_deviation(values: tuple[float, ...]) -> float:
    """Return the population standard deviation of one label's source values."""
    if len(values) < 2:
        return 0.0
    mean = _mean(values)
    variance = math.fsum((value - mean) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


@dataclass(frozen=True, slots=True, kw_only=True)
class PredictionLabel:
    """One operational pKi label for one compound under one aggregation rule."""

    compound: CompoundIdentity
    value: float
    aggregation: LabelAggregation
    source_observation_ids: tuple[str, ...]
    source_record_keys: tuple[tuple[str, str], ...]
    dispersion: float = 0.0
    independence_established: bool = False

    def __post_init__(self) -> None:
        """Validate identity, finiteness, provenance, and dispersion semantics."""
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")
        for field_name, value in (
            ("value", self.value),
            ("dispersion", self.dispersion),
        ):
            if (
                not is_of_type(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{field_name} must be a finite number.")
        if self.dispersion < 0.0:
            raise ValueError("dispersion must not be negative.")
        if not is_of_type(self.aggregation, LabelAggregation):
            raise ValueError("aggregation must be a LabelAggregation.")

        if (
            not is_of_type(self.source_observation_ids, tuple)
            or not self.source_observation_ids
        ):
            raise ValueError("source_observation_ids must be a non-empty tuple.")
        if len(set(self.source_observation_ids)) != len(self.source_observation_ids):
            raise ValueError("source_observation_ids must not contain duplicates.")
        if self.aggregation is LabelAggregation.SINGLE and (
            len(self.source_observation_ids) != 1
        ):
            raise ValueError(
                "a single-measurement label must name exactly one observation."
            )
        if self.aggregation is LabelAggregation.ARITHMETIC_MEAN and (
            len(self.source_observation_ids) < 2
        ):
            raise ValueError("an averaged label must name at least two observations.")

        if not is_of_type(self.source_record_keys, tuple):
            raise ValueError("source_record_keys must be a tuple.")
        for key in self.source_record_keys:
            if (
                not is_of_type(key, tuple)
                or len(key) != 2
                or not all(is_of_type(part, str) and part for part in key)
            ):
                raise ValueError(
                    "every source_record_keys item must be a non-empty "
                    "(namespace, value) pair."
                )

        if not is_of_type(self.independence_established, bool):
            raise ValueError("independence_established must be a bool.")

    @property
    def compound_id(self) -> str:
        """Return the stable compound identifier of this label."""
        return self.compound.compound_id

    @property
    def source_count(self) -> int:
        """Return the number of source measurements behind this label."""
        return len(self.source_observation_ids)


@dataclass(frozen=True, slots=True, kw_only=True)
class OperationalLabelSet:
    """Ordered, provenance-backed pKi label vector for one target cohort."""

    target_id: str
    endpoint_kind: ConcentrationEndpointKind
    labels: tuple[PredictionLabel, ...]
    aggregation_rule: str = AGGREGATION_RULE
    series_id: str = SERIES_ID

    def __post_init__(self) -> None:
        """Validate target identity, ordering, uniqueness, and rule provenance."""
        if not is_of_type(self.target_id, str) or not self.target_id.strip():
            raise ValueError("target_id must be a non-empty string.")
        if not is_of_type(self.endpoint_kind, ConcentrationEndpointKind):
            raise ValueError("endpoint_kind must be a ConcentrationEndpointKind.")
        if not is_of_type(self.labels, tuple) or not self.labels:
            raise ValueError("labels must be a non-empty tuple.")
        if not all(map(lambda label: is_of_type(label, PredictionLabel), self.labels)):
            raise ValueError("Every labels item must be a PredictionLabel.")

        compound_ids = tuple(map(lambda label: label.compound_id, self.labels))
        if len(set(compound_ids)) != len(compound_ids):
            raise ValueError("labels must not contain duplicate compounds.")
        if compound_ids != tuple(sorted(compound_ids)):
            raise ValueError("labels must be ordered by compound identifier.")
        if self.aggregation_rule != AGGREGATION_RULE:
            raise ValueError(f"aggregation_rule must be {AGGREGATION_RULE!r}.")
        if self.series_id != SERIES_ID:
            raise ValueError(f"series_id must be {SERIES_ID!r}.")

    def __len__(self) -> int:
        """Return the number of prediction units."""
        return len(self.labels)

    @property
    def unit(self) -> str:
        """Return the label unit."""
        return LABEL_UNIT

    @property
    def total_source_measurements(self) -> int:
        """Return the number of source measurements across all labels."""
        return sum(label.source_count for label in self.labels)

    @property
    def max_dispersion(self) -> float:
        """Return the largest within-member source spread in pKi space."""
        return max(label.dispersion for label in self.labels)

    def regression_target(self) -> RegressionTarget:
        """Return the ordered label vector as a modeling regression target.

        The modeling series identifier is the label series, not the biological
        target: ``RegressionTarget`` validates a lowercase endpoint series name.
        """
        return RegressionTarget(
            target_id=self.series_id,
            compounds=tuple(map(lambda label: label.compound, self.labels)),
            values=tuple(float(label.value) for label in self.labels),
            unit=LABEL_UNIT,
            description=(
                "Operational pKi labels: per compound, the unweighted "
                "arithmetic mean of compatible uncensored quantitative Ki "
                "source measurements in pKi space."
            ),
        )


def build_operational_labels(
    *,
    target_id: str,
    observations: tuple[ExperimentalObservation, ...],
) -> OperationalLabelSet:
    """Materialize one label per compound from compatible source observations."""
    if not is_of_type(observations, tuple) or not observations:
        raise ValueError("observations must be a non-empty tuple.")
    if not all(
        map(lambda item: is_of_type(item, ExperimentalObservation), observations)
    ):
        raise ValueError("Every observations item must be an ExperimentalObservation.")

    observation_ids = tuple(map(lambda item: item.observation_id, observations))
    if len(set(observation_ids)) != len(observation_ids):
        raise ValueError("observations must not contain duplicate observation IDs.")

    by_compound: dict[str, list[ExperimentalObservation]] = {}
    for observation in observations:
        by_compound.setdefault(observation.compound.compound_id, []).append(observation)

    labels: list[PredictionLabel] = []
    for compound_id in sorted(by_compound):
        group = by_compound[compound_id]
        labels.append(
            _build_label(
                compound_id=compound_id,
                target_id=target_id,
                observations=tuple(group),
            )
        )
    return OperationalLabelSet(
        target_id=target_id,
        endpoint_kind=ConcentrationEndpointKind.KI,
        labels=tuple(labels),
    )


def _build_label(
    *,
    compound_id: str,
    target_id: str,
    observations: tuple[ExperimentalObservation, ...],
) -> PredictionLabel:
    """Build and validate one compound's label, failing closed on conflict."""
    reference = observations[0]
    assay_ids: list[str] = []
    endpoints: list[ConcentrationEndpoint] = []
    values: list[float] = []
    record_keys: list[tuple[str, str]] = []

    for observation in observations:
        if observation.target.target_id != target_id:
            raise LabelCompatibilityError(
                compound_id=compound_id,
                reason="observation target differs from the cohort target",
                evidence=(
                    f"{observation.observation_id} -> {observation.target.target_id}",
                ),
            )
        if observation.compound.compound_id != compound_id:
            raise LabelCompatibilityError(
                compound_id=compound_id,
                reason="observation carries a different compound identity",
                evidence=(observation.observation_id,),
            )
        for measurement in observation.measurements:
            endpoint = measurement.endpoint
            if not isinstance(endpoint, ConcentrationEndpoint):
                raise LabelCompatibilityError(
                    compound_id=compound_id,
                    reason="measurement endpoint is not a concentration endpoint",
                    evidence=(observation.observation_id,),
                )
            if endpoint.kind is not ConcentrationEndpointKind.KI:
                raise LabelCompatibilityError(
                    compound_id=compound_id,
                    reason=f"incompatible endpoint kind {endpoint.kind.value}",
                    evidence=(observation.observation_id,),
                )
            if endpoint.relation is not EndpointRelation.EQ or is_censored(endpoint):
                raise LabelCompatibilityError(
                    compound_id=compound_id,
                    reason=(
                        f"censored or bounded relation {endpoint.relation.value} "
                        "cannot be averaged"
                    ),
                    evidence=(observation.observation_id,),
                )
            assay_ids.append(measurement.assay.assay_id)
            endpoints.append(endpoint)
            values.append(pki_from_concentration(endpoint))
            record_keys.extend(_record_keys((measurement,)))

    if not values:
        raise LabelCompatibilityError(
            compound_id=compound_id,
            reason="compound carries no source measurement",
        )

    units = {endpoint.unit for endpoint in endpoints}
    if len(units) != 1:
        raise LabelCompatibilityError(
            compound_id=compound_id,
            reason="source measurements mix concentration units",
            evidence=tuple(sorted(unit.value for unit in units)),
        )
    if len(set(assay_ids)) != 1:
        raise LabelCompatibilityError(
            compound_id=compound_id,
            reason="source measurements come from different assays",
            evidence=tuple(sorted(set(assay_ids))),
        )
    if len(set(record_keys)) != len(record_keys):
        raise LabelCompatibilityError(
            compound_id=compound_id,
            reason="duplicated source-record identifiers inside one label",
            evidence=tuple(sorted(f"{key[0]}:{key[1]}" for key in set(record_keys))),
        )
    if len(values) != len(observations):
        raise LabelCompatibilityError(
            compound_id=compound_id,
            reason=(
                "observations provide more than one measurement each; the "
                "approved rule aggregates one reported value per observation"
            ),
            evidence=tuple(
                observation.observation_id
                for observation in observations
                if len(observation.measurements) != 1
            ),
        )

    # Compound identity must be stable across the merged observations.
    if any(observation.compound != reference.compound for observation in observations):
        raise LabelCompatibilityError(
            compound_id=compound_id,
            reason="merged observations disagree about compound identity",
            evidence=tuple(map(lambda item: item.observation_id, observations)),
        )

    single = len(values) == 1
    return PredictionLabel(
        compound=reference.compound,
        value=values[0] if single else _mean(tuple(values)),
        aggregation=(
            LabelAggregation.SINGLE if single else LabelAggregation.ARITHMETIC_MEAN
        ),
        source_observation_ids=tuple(
            sorted(observation.observation_id for observation in observations)
        ),
        source_record_keys=tuple(sorted(record_keys)),
        dispersion=_population_standard_deviation(tuple(values)),
        independence_established=False,
    )
