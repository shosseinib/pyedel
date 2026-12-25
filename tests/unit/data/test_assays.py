"""Unit tests for assay identity and provenance contracts."""

from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from pyedel.data.assays import AssayIdentity
from pyedel.data.targets import ExternalIdentifier


def _source_identifier(
    *,
    namespace: str = "BindingDB assay",
    value: str = "12345",
) -> ExternalIdentifier:
    return ExternalIdentifier(
        namespace=namespace,
        value=value,
    )


def _publication_identifier(
    *,
    namespace: str = "DOI",
    value: str = "10.1000/example",
) -> ExternalIdentifier:
    return ExternalIdentifier(
        namespace=namespace,
        value=value,
    )


def _assay(
    *,
    assay_id: str = "ASSAY_000001",
    source_database: str = "BindingDB",
    source_identifiers: tuple[ExternalIdentifier, ...] | None = None,
    source_assay_type: str | None = "binding",
    source_description: str | None = "Radioligand binding assay",
    publication_identifiers: tuple[ExternalIdentifier, ...] = (),
) -> AssayIdentity:
    return AssayIdentity(
        assay_id=assay_id,
        source_database=source_database,
        source_identifiers=(
            (_source_identifier(),)
            if source_identifiers is None
            else source_identifiers
        ),
        source_assay_type=source_assay_type,
        source_description=source_description,
        publication_identifiers=publication_identifiers,
    )


def test_assay_preserves_source_faithful_provenance() -> None:
    source_identifier = _source_identifier(
        namespace="ChEMBL assay",
        value="CHEMBL1234567",
    )
    publication_identifier = _publication_identifier()
    assay = _assay(
        source_database="ChEMBL",
        source_identifiers=(source_identifier,),
        source_assay_type="B",
        source_description="Binding affinity reported by source",
        publication_identifiers=(publication_identifier,),
    )

    assert assay.source_database == "ChEMBL"
    assert assay.source_identifiers == (source_identifier,)
    assert assay.source_assay_type == "B"
    assert assay.source_description == "Binding affinity reported by source"
    assert assay.publication_identifiers == (publication_identifier,)


def test_assay_allows_optional_metadata_to_be_absent() -> None:
    assay = _assay(
        source_assay_type=None,
        source_description=None,
    )

    assert assay.source_assay_type is None
    assert assay.source_description is None
    assert assay.publication_identifiers == ()


def test_assay_equality_and_hash_depend_only_on_assay_id() -> None:
    first = _assay()
    second = _assay(
        source_database="ChEMBL",
        source_identifiers=(
            _source_identifier(
                namespace="ChEMBL assay",
                value="CHEMBL7654321",
            ),
        ),
        source_assay_type="F",
        source_description="Different source-faithful annotation",
        publication_identifiers=(
            _publication_identifier(
                namespace="PMID",
                value="12345678",
            ),
        ),
    )

    assert first == second
    assert hash(first) == hash(second)


@pytest.mark.parametrize(
    "assay_id",
    [
        "ASSAY_000000",
        "ASSAY_00001",
        "ASSAY_1000000",
        "assay_000001",
        "OTHER_000001",
        "ASSAY_000001 ",
    ],
)
def test_assay_rejects_invalid_internal_ids(
    assay_id: str,
) -> None:
    with pytest.raises(ValueError):
        _assay(assay_id=assay_id)


@pytest.mark.parametrize(
    "source_database",
    [
        "",
        " BindingDB",
        "BindingDB ",
    ],
)
def test_assay_rejects_invalid_source_database_text(
    source_database: str,
) -> None:
    with pytest.raises(ValueError):
        _assay(source_database=source_database)


def test_assay_rejects_non_string_source_database() -> None:
    with pytest.raises(ValueError):
        _assay(source_database=cast(str, 123))


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("source_assay_type", ""),
        ("source_assay_type", " binding"),
        ("source_assay_type", "binding "),
        ("source_description", ""),
        ("source_description", " description"),
        ("source_description", "description "),
    ],
)
def test_assay_rejects_invalid_optional_text(
    field_name: str,
    value: str,
) -> None:
    kwargs: dict[str, str | None] = {
        "source_assay_type": "binding",
        "source_description": "description",
    }
    kwargs[field_name] = value

    with pytest.raises(ValueError):
        _assay(
            source_assay_type=kwargs["source_assay_type"],
            source_description=kwargs["source_description"],
        )


def test_assay_requires_source_identifier_tuple() -> None:
    identifier = _source_identifier()

    with pytest.raises(ValueError):
        _assay(
            source_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                [identifier],
            ),
        )


def test_assay_requires_at_least_one_source_identifier() -> None:
    with pytest.raises(ValueError):
        _assay(source_identifiers=())


def test_assay_rejects_invalid_source_identifier_item() -> None:
    with pytest.raises(ValueError):
        _assay(
            source_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                ("BindingDB:12345",),
            ),
        )


def test_assay_rejects_duplicate_source_identifiers() -> None:
    first = _source_identifier(
        namespace="BindingDB assay",
        value="12345",
    )
    second = _source_identifier(
        namespace="bindingdb assay",
        value="12345",
    )

    with pytest.raises(ValueError):
        _assay(source_identifiers=(first, second))


def test_assay_requires_publication_identifier_tuple() -> None:
    identifier = _publication_identifier()

    with pytest.raises(ValueError):
        _assay(
            publication_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                [identifier],
            ),
        )


def test_assay_rejects_invalid_publication_identifier_item() -> None:
    with pytest.raises(ValueError):
        _assay(
            publication_identifiers=cast(
                tuple[ExternalIdentifier, ...],
                ("10.1000/example",),
            ),
        )


def test_assay_rejects_duplicate_publication_identifiers() -> None:
    first = _publication_identifier(
        namespace="DOI",
        value="10.1000/example",
    )
    second = _publication_identifier(
        namespace="doi",
        value="10.1000/example",
    )

    with pytest.raises(ValueError):
        _assay(publication_identifiers=(first, second))


def test_assay_is_immutable() -> None:
    assay = _assay()

    with pytest.raises(FrozenInstanceError):
        setattr(assay, "source_database", "ChEMBL")


def test_assay_contains_only_current_scope_fields() -> None:
    assert {item.name for item in fields(AssayIdentity)} == {
        "assay_id",
        "source_database",
        "source_identifiers",
        "source_assay_type",
        "source_description",
        "publication_identifiers",
    }
