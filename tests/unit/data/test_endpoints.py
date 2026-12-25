"""Unit tests for experimental endpoint value contracts."""

from dataclasses import FrozenInstanceError
from typing import cast

import pytest

from pyedel.data.endpoints import (
    ConcentrationEndpoint,
    ConcentrationEndpointKind,
    ConcentrationUnit,
    EndpointRelation,
    EnergyUnit,
    ExperimentalDeltaG,
    is_censored,
)


def test_exact_ki_preserves_kind_value_and_unit() -> None:
    endpoint = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KI,
        relation=EndpointRelation.EQ,
        value=62.0,
        unit=ConcentrationUnit.NM,
    )

    assert endpoint.kind is ConcentrationEndpointKind.KI
    assert endpoint.relation is EndpointRelation.EQ
    assert endpoint.value == 62.0
    assert endpoint.unit is ConcentrationUnit.NM


def test_censored_kd_preserves_relation_operator() -> None:
    endpoint = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KD,
        relation=EndpointRelation.GT,
        value=10.0,
        unit=ConcentrationUnit.UM,
    )

    assert endpoint.relation is EndpointRelation.GT
    assert is_censored(endpoint)


def test_exact_endpoint_is_not_censored() -> None:
    endpoint = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.IC50,
        relation=EndpointRelation.EQ,
        value=150.0,
        unit=ConcentrationUnit.NM,
    )

    assert not is_censored(endpoint)


def test_endpoint_kind_is_part_of_value_semantics() -> None:
    ki = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KI,
        relation=EndpointRelation.EQ,
        value=10.0,
        unit=ConcentrationUnit.NM,
    )
    kd = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KD,
        relation=EndpointRelation.EQ,
        value=10.0,
        unit=ConcentrationUnit.NM,
    )

    assert ki != kd


def test_equivalent_concentrations_are_not_silently_converted() -> None:
    nanomolar = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KD,
        relation=EndpointRelation.EQ,
        value=10.0,
        unit=ConcentrationUnit.NM,
    )
    micromolar = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KD,
        relation=EndpointRelation.EQ,
        value=0.01,
        unit=ConcentrationUnit.UM,
    )

    assert nanomolar != micromolar


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_concentration_endpoint_rejects_nonpositive_values(
    value: float,
) -> None:
    with pytest.raises(ValueError):
        ConcentrationEndpoint(
            kind=ConcentrationEndpointKind.KI,
            relation=EndpointRelation.EQ,
            value=value,
            unit=ConcentrationUnit.NM,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_concentration_endpoint_rejects_nonfinite_values(
    value: float,
) -> None:
    with pytest.raises(ValueError):
        ConcentrationEndpoint(
            kind=ConcentrationEndpointKind.KD,
            relation=EndpointRelation.EQ,
            value=value,
            unit=ConcentrationUnit.NM,
        )


def test_concentration_endpoint_rejects_boolean_value() -> None:
    with pytest.raises(ValueError):
        ConcentrationEndpoint(
            kind=ConcentrationEndpointKind.IC50,
            relation=EndpointRelation.EQ,
            value=cast(float, True),
            unit=ConcentrationUnit.NM,
        )


def test_concentration_endpoint_rejects_raw_string_kind() -> None:
    with pytest.raises(ValueError):
        ConcentrationEndpoint(
            kind=cast(ConcentrationEndpointKind, "Ki"),
            relation=EndpointRelation.EQ,
            value=10.0,
            unit=ConcentrationUnit.NM,
        )


def test_concentration_endpoint_rejects_raw_string_relation() -> None:
    with pytest.raises(ValueError):
        ConcentrationEndpoint(
            kind=ConcentrationEndpointKind.KI,
            relation=cast(EndpointRelation, "="),
            value=10.0,
            unit=ConcentrationUnit.NM,
        )


def test_concentration_endpoint_rejects_energy_unit() -> None:
    with pytest.raises(ValueError):
        ConcentrationEndpoint(
            kind=ConcentrationEndpointKind.KD,
            relation=EndpointRelation.EQ,
            value=10.0,
            unit=cast(
                ConcentrationUnit,
                EnergyUnit.KCAL_PER_MOL,
            ),
        )


def test_experimental_delta_g_accepts_negative_energy() -> None:
    endpoint = ExperimentalDeltaG(
        relation=EndpointRelation.EQ,
        value=-9.827,
        unit=EnergyUnit.KCAL_PER_MOL,
    )

    assert endpoint.value == -9.827
    assert endpoint.unit is EnergyUnit.KCAL_PER_MOL
    assert not is_censored(endpoint)


@pytest.mark.parametrize(
    "value",
    [
        float("inf"),
        float("-inf"),
        float("nan"),
    ],
)
def test_experimental_delta_g_rejects_nonfinite_values(
    value: float,
) -> None:
    with pytest.raises(ValueError):
        ExperimentalDeltaG(
            relation=EndpointRelation.EQ,
            value=value,
            unit=EnergyUnit.KCAL_PER_MOL,
        )


def test_experimental_delta_g_rejects_concentration_unit() -> None:
    with pytest.raises(ValueError):
        ExperimentalDeltaG(
            relation=EndpointRelation.EQ,
            value=-8.5,
            unit=cast(
                EnergyUnit,
                ConcentrationUnit.NM,
            ),
        )


def test_endpoint_values_are_immutable() -> None:
    endpoint = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KI,
        relation=EndpointRelation.EQ,
        value=62.0,
        unit=ConcentrationUnit.NM,
    )

    with pytest.raises(FrozenInstanceError):
        endpoint.value = 63.0  # type: ignore[misc]
