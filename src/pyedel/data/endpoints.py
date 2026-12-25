"""Experimental endpoint value contracts."""

import math
from dataclasses import dataclass
from enum import StrEnum
from numbers import Real

from pyedel._validation import is_of_type


__all__ = [
    "ConcentrationEndpoint",
    "ConcentrationEndpointKind",
    "ConcentrationUnit",
    "EndpointRelation",
    "EndpointValue",
    "EnergyUnit",
    "ExperimentalDeltaG",
    "is_censored",
]


class EndpointRelation(StrEnum):
    """Relation between a reported endpoint value and its numerical bound."""

    EQ = "="
    LT = "<"
    LE = "<="
    GT = ">"
    GE = ">="


class ConcentrationEndpointKind(StrEnum):
    """Supported concentration-valued experimental endpoint kinds."""

    KI = "Ki"
    KD = "Kd"
    IC50 = "IC50"


class ConcentrationUnit(StrEnum):
    """Canonical concentration units for experimental endpoints."""

    M = "M"
    MM = "mM"
    UM = "uM"
    NM = "nM"
    PM = "pM"
    FM = "fM"


class EnergyUnit(StrEnum):
    """Canonical molar-energy units for experimental free energy."""

    KCAL_PER_MOL = "kcal/mol"
    KJ_PER_MOL = "kJ/mol"


def _finite_float(field_name: str, value: object) -> float:
    """Return a finite float without accepting booleans or non-real values."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{field_name} must be a real number.")

    normalized = float(value)

    if not math.isfinite(normalized):
        raise ValueError(f"{field_name} must be finite.")

    return normalized


@dataclass(frozen=True, slots=True, kw_only=True)
class ConcentrationEndpoint:
    """Experimental concentration-valued endpoint with explicit semantics."""

    kind: ConcentrationEndpointKind
    relation: EndpointRelation
    value: float
    unit: ConcentrationUnit

    def __post_init__(self) -> None:
        """Validate endpoint kind, censoring relation, value, and unit."""
        if not is_of_type(self.kind, ConcentrationEndpointKind):
            raise ValueError("kind must be a ConcentrationEndpointKind.")

        if not is_of_type(self.relation, EndpointRelation):
            raise ValueError("relation must be an EndpointRelation.")

        if not is_of_type(self.unit, ConcentrationUnit):
            raise ValueError("unit must be a ConcentrationUnit.")

        normalized = _finite_float("value", self.value)

        if normalized <= 0.0:
            raise ValueError("Concentration endpoint value must be greater than zero.")

        object.__setattr__(self, "value", normalized)


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentalDeltaG:
    """Experimental Gibbs free-energy value with explicit units."""

    relation: EndpointRelation
    value: float
    unit: EnergyUnit

    def __post_init__(self) -> None:
        """Validate censoring relation, numerical value, and energy unit."""
        if not is_of_type(self.relation, EndpointRelation):
            raise ValueError("relation must be an EndpointRelation.")

        if not is_of_type(self.unit, EnergyUnit):
            raise ValueError("unit must be an EnergyUnit.")

        normalized = _finite_float("value", self.value)
        object.__setattr__(self, "value", normalized)


type EndpointValue = ConcentrationEndpoint | ExperimentalDeltaG


def is_censored(endpoint: EndpointValue) -> bool:
    """Return whether an endpoint is reported as an inequality."""
    return endpoint.relation is not EndpointRelation.EQ
