"""Unit tests for compound identity contracts."""

from typing import cast

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.targets import ExternalIdentifier


def test_compound_identity_accepts_preferred_name() -> None:
    compound = CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="Imatinib",
    )

    assert compound.compound_id == "CMPD_000001"
    assert compound.preferred_name == "Imatinib"


def test_compound_identity_accepts_preferred_external_identifier() -> None:
    chembl = ExternalIdentifier(
        namespace="chembl",
        value="CHEMBL941",
    )

    compound = CompoundIdentity(
        compound_id="CMPD_000002",
        preferred_external_identifier=chembl,
    )

    assert compound.all_external_identifiers == (chembl,)


def test_compound_identity_combines_external_identifiers() -> None:
    chembl = ExternalIdentifier(
        namespace="chembl",
        value="CHEMBL941",
    )
    bindingdb = ExternalIdentifier(
        namespace="bindingdb",
        value="50123",
    )

    compound = CompoundIdentity(
        compound_id="CMPD_000003",
        preferred_external_identifier=chembl,
        external_identifiers=(bindingdb,),
    )

    assert compound.all_external_identifiers == (
        chembl,
        bindingdb,
    )


def test_compound_identity_equality_depends_only_on_compound_id() -> None:
    first = CompoundIdentity(
        compound_id="CMPD_000004",
        preferred_name="Source name A",
    )
    second = CompoundIdentity(
        compound_id="CMPD_000004",
        preferred_name="Source name B",
    )

    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize(
    "compound_id",
    [
        "CMPD_000000",
        "CMPD_00001",
        "cmpd_000001",
        "OTHER_000001",
        "CMPD_000001 ",
    ],
)
def test_compound_identity_rejects_invalid_internal_ids(
    compound_id: str,
) -> None:
    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id=compound_id,
            preferred_name="Example",
        )


def test_compound_identity_requires_researcher_resolvable_annotation() -> None:
    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id="CMPD_000005",
        )


def test_compound_identity_rejects_non_string_preferred_name() -> None:
    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id="CMPD_000006",
            preferred_name=cast(str, 42),
        )


@pytest.mark.parametrize(
    "preferred_name",
    [
        "",
        " Example",
        "Example ",
    ],
)
def test_compound_identity_rejects_invalid_preferred_name(
    preferred_name: str,
) -> None:
    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id="CMPD_000007",
            preferred_name=preferred_name,
        )


def test_compound_identity_requires_external_identifier_tuple() -> None:
    identifier = ExternalIdentifier(
        namespace="chembl",
        value="CHEMBL941",
    )

    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id="CMPD_000008",
            preferred_name="Example",
            external_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                [identifier],
            ),
        )


def test_compound_identity_rejects_invalid_external_identifier_item() -> None:
    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id="CMPD_000009",
            preferred_name="Example",
            external_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                ("CHEMBL941",),
            ),
        )


def test_compound_identity_rejects_duplicate_external_identifiers() -> None:
    first = ExternalIdentifier(
        namespace="ChEMBL",
        value="CHEMBL941",
    )
    second = ExternalIdentifier(
        namespace="chembl",
        value="CHEMBL941",
    )

    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id="CMPD_000010",
            preferred_name="Example",
            external_identifiers=(
                first,
                second,
            ),
        )


def test_compound_identity_rejects_repeated_preferred_identifier() -> None:
    identifier = ExternalIdentifier(
        namespace="chembl",
        value="CHEMBL941",
    )

    with pytest.raises(ValueError):
        CompoundIdentity(
            compound_id="CMPD_000011",
            preferred_external_identifier=identifier,
            external_identifiers=(identifier,),
        )
