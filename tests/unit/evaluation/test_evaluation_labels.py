"""Unit tests for operational pKi label materialization."""

import math

import pytest

from tools.testing import approx

from pyedel.data.assays import AssayIdentity
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.endpoints import (
    ConcentrationEndpoint,
    ConcentrationEndpointKind,
    ConcentrationUnit,
    EndpointRelation,
)
from pyedel.data.observations import ExperimentalMeasurement, ExperimentalObservation
from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.evaluation.labels import (
    LabelAggregation,
    LabelCompatibilityError,
    build_operational_labels,
    pki_from_concentration,
)


TARGET_ID = "CDK2_P24941_000001"


def _target() -> TargetIdentity:
    return TargetIdentity(
        target_id=TARGET_ID,
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(
            taxonomy_id=9606,
            scientific_name="Homo sapiens",
        ),
        preferred_external_identifier=ExternalIdentifier(
            namespace="uniprot",
            value="P24941",
        ),
    )


def _assay(assay_id: str = "ASSAY_000001") -> AssayIdentity:
    return AssayIdentity(
        assay_id=assay_id,
        source_database="chembl",
        source_identifiers=(ExternalIdentifier(namespace="chembl", value="CHEMBL1"),),
    )


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _measurement(
    *,
    nanomolar: float,
    unit: ConcentrationUnit = ConcentrationUnit.NM,
    relation: EndpointRelation = EndpointRelation.EQ,
    kind: ConcentrationEndpointKind = ConcentrationEndpointKind.KI,
    assay_id: str = "ASSAY_000001",
    record: str = "1",
) -> ExperimentalMeasurement:
    return ExperimentalMeasurement(
        assay=_assay(assay_id),
        endpoint=ConcentrationEndpoint(
            kind=kind,
            relation=relation,
            value=nanomolar,
            unit=unit,
        ),
        source_record_identifiers=(
            ExternalIdentifier(namespace="chembl_activity", value=record),
        ),
    )


def _observation(
    serial: int,
    observation_serial: int,
    measurement: ExperimentalMeasurement,
    *,
    target: TargetIdentity | None = None,
) -> ExperimentalObservation:
    return ExperimentalObservation(
        observation_id=f"OBS_{observation_serial:06d}",
        target=target or _target(),
        compound=_compound(serial),
        measurements=(measurement,),
    )


def test_pki_is_derived_from_nanomolar_ki() -> None:
    """pKi must follow -log10(Ki / 1 M) for an uncensored Ki endpoint."""
    endpoint = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KI,
        relation=EndpointRelation.EQ,
        value=10.0,
        unit=ConcentrationUnit.NM,
    )

    assert pki_from_concentration(endpoint) == approx(8.0)


def test_pki_rejects_censored_and_non_ki_endpoints() -> None:
    """Bounded or non-Ki endpoints cannot define a pKi label."""
    censored = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.KI,
        relation=EndpointRelation.GT,
        value=10.0,
        unit=ConcentrationUnit.NM,
    )
    ic50 = ConcentrationEndpoint(
        kind=ConcentrationEndpointKind.IC50,
        relation=EndpointRelation.EQ,
        value=10.0,
        unit=ConcentrationUnit.NM,
    )

    with pytest.raises(ValueError, match="uncensored"):
        pki_from_concentration(censored)
    with pytest.raises(ValueError, match="only for a Ki endpoint"):
        pki_from_concentration(ic50)


def test_single_observation_becomes_one_single_label() -> None:
    """One compatible observation yields one label and preserves provenance."""
    label_set = build_operational_labels(
        target_id=TARGET_ID,
        observations=(_observation(1, 1, _measurement(nanomolar=10.0)),),
    )

    label = label_set.labels[0]
    assert len(label_set) == 1
    assert label.value == approx(8.0)
    assert label.aggregation is LabelAggregation.SINGLE
    assert label.source_observation_ids == ("OBS_000001",)
    assert label.dispersion == 0.0
    assert label.independence_established is False
    assert label_set.regression_target().values == (8.0,)


def test_compatible_duplicates_are_averaged_in_pki_space() -> None:
    """Two compatible records of one member become one mean label, not two rows."""
    label_set = build_operational_labels(
        target_id=TARGET_ID,
        observations=(
            _observation(1, 1, _measurement(nanomolar=100.0, record="1")),
            _observation(1, 2, _measurement(nanomolar=10.0, record="2")),
        ),
    )

    label = label_set.labels[0]
    assert len(label_set) == 1
    assert label.aggregation is LabelAggregation.ARITHMETIC_MEAN
    assert label.value == approx(7.5)
    assert label.dispersion == approx(0.5)
    assert label.source_count == 2
    assert label_set.total_source_measurements == 2
    assert label_set.max_dispersion == approx(0.5)


def test_mean_is_equal_when_source_values_are_equal() -> None:
    """Equal source values average to themselves without inventing spread."""
    label_set = build_operational_labels(
        target_id=TARGET_ID,
        observations=(
            _observation(1, 1, _measurement(nanomolar=10.0, record="1")),
            _observation(1, 2, _measurement(nanomolar=10.0, record="2")),
        ),
    )

    label = label_set.labels[0]
    assert label.value == approx(8.0)
    assert label.dispersion == 0.0


def test_mixed_assays_fail_closed() -> None:
    """Compatibility requires one assay; a conflict names the member."""

    with pytest.raises(LabelCompatibilityError) as error:
        build_operational_labels(
            target_id=TARGET_ID,
            observations=(
                _observation(
                    1, 1, _measurement(nanomolar=10.0, assay_id="ASSAY_000001")
                ),
                _observation(
                    1, 2, _measurement(nanomolar=20.0, assay_id="ASSAY_000002")
                ),
            ),
        )

    assert error.value.compound_id == "CMPD_000001"
    assert "different assays" in str(error.value)


def test_mixed_units_fail_closed() -> None:
    """A unit conflict must not be silently converted into a mean."""

    with pytest.raises(LabelCompatibilityError, match="mix concentration units"):
        build_operational_labels(
            target_id=TARGET_ID,
            observations=(
                _observation(
                    1, 1, _measurement(nanomolar=10.0, unit=ConcentrationUnit.NM)
                ),
                _observation(
                    1, 2, _measurement(nanomolar=0.01, unit=ConcentrationUnit.UM)
                ),
            ),
        )


def test_censored_observation_fails_closed() -> None:
    """A censored record cannot enter an arithmetic mean."""

    with pytest.raises(LabelCompatibilityError, match="censored"):
        build_operational_labels(
            target_id=TARGET_ID,
            observations=(
                _observation(
                    1,
                    1,
                    _measurement(nanomolar=10.0, relation=EndpointRelation.GT),
                ),
            ),
        )


def test_target_mismatch_fails_closed() -> None:
    """A label set cannot silently mix two targets."""
    other = TargetIdentity(
        target_id="FABP4_000002",
        canonical_name="FABP4",
        protein_name="Fatty acid-binding protein 4",
        organism=OrganismIdentity(
            taxonomy_id=9606,
            scientific_name="Homo sapiens",
        ),
    )

    with pytest.raises(LabelCompatibilityError, match="target differs"):
        build_operational_labels(
            target_id=TARGET_ID,
            observations=(
                _observation(1, 1, _measurement(nanomolar=10.0), target=other),
            ),
        )


def test_labels_are_ordered_and_target_identity_is_validated() -> None:
    """Labels are ordered by compound identifier and reuse RegressionTarget."""
    label_set = build_operational_labels(
        target_id=TARGET_ID,
        observations=(
            _observation(2, 1, _measurement(nanomolar=10.0)),
            _observation(1, 2, _measurement(nanomolar=100.0)),
        ),
    )

    assert tuple(label.compound_id for label in label_set.labels) == (
        "CMPD_000001",
        "CMPD_000002",
    )
    regression_target = label_set.regression_target()
    assert regression_target.unit == "pKi"
    assert regression_target.target_id == "pki_affinity"
    assert label_set.target_id == TARGET_ID
    assert tuple(compound.compound_id for compound in regression_target.compounds) == (
        "CMPD_000001",
        "CMPD_000002",
    )
    assert math.isfinite(regression_target.values[0])


def test_duplicate_observation_ids_are_rejected() -> None:
    """Observation identity must be unique before aggregation."""
    observation = _observation(1, 1, _measurement(nanomolar=10.0))

    with pytest.raises(ValueError, match="duplicate observation IDs"):
        build_operational_labels(
            target_id=TARGET_ID,
            observations=(observation, observation),
        )


def test_multi_measurement_observation_is_rejected() -> None:
    """The approved rule needs one reported value per source observation."""
    measurement = _measurement(nanomolar=10.0)
    observation = ExperimentalObservation(
        observation_id="OBS_000001",
        target=_target(),
        compound=_compound(1),
        measurements=(measurement, measurement),
    )

    with pytest.raises(ValueError):
        build_operational_labels(
            target_id=TARGET_ID,
            observations=(observation,),
        )
