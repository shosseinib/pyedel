"""Unit tests for experimental observation contracts."""

from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from pyedel.data.assays import AssayIdentity
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.endpoints import (
    ConcentrationEndpoint,
    ConcentrationEndpointKind,
    ConcentrationUnit,
    EndpointRelation,
)
from pyedel.data.observations import (
    ExperimentalMeasurement,
    ExperimentalObservation,
)
from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)


def _target() -> TargetIdentity:
    return TargetIdentity(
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


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="Example compound",
    )


def _assay(serial: int = 1) -> AssayIdentity:
    return AssayIdentity(
        assay_id=f"ASSAY_{serial:06d}",
        source_database="BindingDB",
        source_identifiers=(
            ExternalIdentifier(
                namespace="BindingDB assay",
                value=str(serial),
            ),
        ),
    )


def _endpoint(value: float = 10.0) -> ConcentrationEndpoint:
    return ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KI,
        relation=EndpointRelation.EQ,
        value=value,
        unit=ConcentrationUnit.NM,
    )


def _measurement(
    *,
    assay_serial: int = 1,
    value: float = 10.0,
    record_value: str | None = None,
) -> ExperimentalMeasurement:
    identifiers = (
        ()
        if record_value is None
        else (
            ExternalIdentifier(
                namespace="BindingDB measurement",
                value=record_value,
            ),
        )
    )

    return ExperimentalMeasurement(
        assay=_assay(assay_serial),
        endpoint=_endpoint(value),
        source_record_identifiers=identifiers,
    )


def test_measurement_preserves_assay_endpoint_and_source_record() -> None:
    record_identifier = ExternalIdentifier(
        namespace="BindingDB measurement",
        value="12345",
    )
    measurement = ExperimentalMeasurement(
        assay=_assay(),
        endpoint=_endpoint(),
        source_record_identifiers=(record_identifier,),
    )

    assert measurement.assay == _assay()
    assert measurement.endpoint == _endpoint()
    assert measurement.source_record_identifiers == (record_identifier,)


def test_measurement_allows_missing_source_record_identifier() -> None:
    measurement = _measurement()

    assert measurement.source_record_identifiers == ()


def test_measurement_rejects_non_assay() -> None:
    with pytest.raises(ValueError):
        ExperimentalMeasurement(
            assay=cast(AssayIdentity, "ASSAY_000001"),
            endpoint=_endpoint(),
        )


def test_measurement_rejects_non_endpoint() -> None:
    with pytest.raises(ValueError):
        ExperimentalMeasurement(
            assay=_assay(),
            endpoint=cast(ConcentrationEndpoint, "10 nM"),
        )


def test_measurement_requires_source_record_identifier_tuple() -> None:
    identifier = ExternalIdentifier(
        namespace="BindingDB measurement",
        value="12345",
    )

    with pytest.raises(ValueError):
        ExperimentalMeasurement(
            assay=_assay(),
            endpoint=_endpoint(),
            source_record_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                [identifier],
            ),
        )


def test_measurement_rejects_invalid_source_record_identifier_item() -> None:
    with pytest.raises(ValueError):
        ExperimentalMeasurement(
            assay=_assay(),
            endpoint=_endpoint(),
            source_record_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                ("12345",),
            ),
        )


def test_measurement_rejects_duplicate_source_record_identifiers() -> None:
    first = ExternalIdentifier(
        namespace="BindingDB measurement",
        value="12345",
    )
    second = ExternalIdentifier(
        namespace="bindingdb measurement",
        value="12345",
    )

    with pytest.raises(ValueError):
        ExperimentalMeasurement(
            assay=_assay(),
            endpoint=_endpoint(),
            source_record_identifiers=(first, second),
        )


def test_measurement_is_immutable() -> None:
    measurement = _measurement()

    with pytest.raises(FrozenInstanceError):
        setattr(measurement, "endpoint", _endpoint(20.0))


def test_observation_accepts_one_measurement() -> None:
    measurement = _measurement(record_value="1")
    observation = ExperimentalObservation(
        observation_id="OBS_000001",
        target=_target(),
        compound=_compound(),
        measurements=(measurement,),
    )

    assert observation.target == _target()
    assert observation.compound == _compound()
    assert observation.measurements == (measurement,)


def test_observation_preserves_repeated_measurements() -> None:
    first = _measurement(value=10.0, record_value="1")
    second = _measurement(value=12.0, record_value="2")
    observation = ExperimentalObservation(
        observation_id="OBS_000002",
        target=_target(),
        compound=_compound(),
        measurements=(first, second),
    )

    assert observation.measurements == (first, second)


def test_observation_does_not_deduplicate_equal_repeats() -> None:
    repeated = _measurement(value=10.0)
    observation = ExperimentalObservation(
        observation_id="OBS_000003",
        target=_target(),
        compound=_compound(),
        measurements=(repeated, repeated),
    )

    assert len(observation.measurements) == 2


def test_observation_supports_measurements_from_multiple_assays() -> None:
    first = _measurement(assay_serial=1, value=10.0)
    second = _measurement(assay_serial=2, value=11.0)
    observation = ExperimentalObservation(
        observation_id="OBS_000004",
        target=_target(),
        compound=_compound(),
        measurements=(first, second),
    )

    assert tuple(
        map(
            lambda measurement: measurement.assay.assay_id,
            observation.measurements,
        )
    ) == ("ASSAY_000001", "ASSAY_000002")


def test_observation_equality_depends_only_on_observation_id() -> None:
    first = ExperimentalObservation(
        observation_id="OBS_000005",
        target=_target(),
        compound=_compound(),
        measurements=(_measurement(value=10.0),),
    )
    second = ExperimentalObservation(
        observation_id="OBS_000005",
        target=_target(),
        compound=_compound(),
        measurements=(_measurement(value=50.0),),
    )

    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize(
    "observation_id",
    [
        "OBS_000000",
        "OBS_00001",
        "obs_000001",
        "OTHER_000001",
        "OBS_000001 ",
    ],
)
def test_observation_rejects_invalid_internal_ids(
    observation_id: str,
) -> None:
    with pytest.raises(ValueError):
        ExperimentalObservation(
            observation_id=observation_id,
            target=_target(),
            compound=_compound(),
            measurements=(_measurement(),),
        )


def test_observation_rejects_non_target() -> None:
    with pytest.raises(ValueError):
        ExperimentalObservation(
            observation_id="OBS_000006",
            target=cast(TargetIdentity, "CDK2"),
            compound=_compound(),
            measurements=(_measurement(),),
        )


def test_observation_rejects_non_compound() -> None:
    with pytest.raises(ValueError):
        ExperimentalObservation(
            observation_id="OBS_000007",
            target=_target(),
            compound=cast(CompoundIdentity, "CMPD_000001"),
            measurements=(_measurement(),),
        )


def test_observation_requires_measurement_tuple() -> None:
    with pytest.raises(ValueError):
        ExperimentalObservation(
            observation_id="OBS_000008",
            target=_target(),
            compound=_compound(),
            measurements=cast(
                tuple[ExperimentalMeasurement, ...],
                [_measurement()],
            ),
        )


def test_observation_requires_at_least_one_measurement() -> None:
    with pytest.raises(ValueError):
        ExperimentalObservation(
            observation_id="OBS_000009",
            target=_target(),
            compound=_compound(),
            measurements=(),
        )


def test_observation_rejects_invalid_measurement_item() -> None:
    with pytest.raises(ValueError):
        ExperimentalObservation(
            observation_id="OBS_000010",
            target=_target(),
            compound=_compound(),
            measurements=cast(
                tuple[ExperimentalMeasurement, ...],
                ("measurement",),
            ),
        )


def test_observation_is_immutable() -> None:
    observation = ExperimentalObservation(
        observation_id="OBS_000011",
        target=_target(),
        compound=_compound(),
        measurements=(_measurement(),),
    )

    with pytest.raises(FrozenInstanceError):
        setattr(observation, "compound", _compound())


def test_observation_contains_only_current_scope_fields() -> None:
    assert {item.name for item in fields(ExperimentalObservation)} == {
        "observation_id",
        "target",
        "compound",
        "measurements",
    }
