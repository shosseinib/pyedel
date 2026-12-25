"""Assay identity and provenance contracts."""

import re
from dataclasses import dataclass, field

from pyedel._validation import is_of_type
from pyedel.data.targets import ExternalIdentifier


__all__ = [
    "AssayIdentity",
]


_ASSAY_ID_PATTERN = re.compile(r"ASSAY_[0-9]{6}")


def _require_clean_text(field_name: str, value: str) -> str:
    """Return required source-faithful text after contract validation."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")

    return value


def _optional_clean_text(
    field_name: str,
    value: str | None,
) -> str | None:
    """Return optional source-faithful text after contract validation."""
    if value is None:
        return None

    return _require_clean_text(field_name, value)


def _identifier_key(
    identifier: ExternalIdentifier,
) -> tuple[str, str]:
    """Return a duplicate-detection key without rewriting stored data."""
    return (
        identifier.namespace.casefold(),
        identifier.value,
    )


def _validate_identifier_tuple(
    field_name: str,
    identifiers: tuple[ExternalIdentifier, ...],
    *,
    required: bool,
) -> None:
    """Validate an immutable collection of external identifiers."""
    if not is_of_type(identifiers, tuple):
        raise ValueError(f"{field_name} must be a tuple.")

    if required and not identifiers:
        raise ValueError(f"{field_name} must not be empty.")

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

    keys = tuple(map(_identifier_key, identifiers))

    if len(set(keys)) != len(keys):
        raise ValueError(f"{field_name} must not contain duplicates.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AssayIdentity:
    """Stable internal identity with source-faithful assay provenance."""

    assay_id: str
    source_database: str = field(compare=False)
    source_identifiers: tuple[ExternalIdentifier, ...] = field(
        compare=False,
    )
    source_assay_type: str | None = field(
        default=None,
        compare=False,
    )
    source_description: str | None = field(
        default=None,
        compare=False,
    )
    publication_identifiers: tuple[ExternalIdentifier, ...] = field(
        default=(),
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate assay identity and source-provenance invariants."""
        _require_clean_text("assay_id", self.assay_id)

        if _ASSAY_ID_PATTERN.fullmatch(self.assay_id) is None:
            raise ValueError("assay_id must use the form ASSAY_<six_digit_serial>.")

        if self.assay_id.endswith("_000000"):
            raise ValueError("assay_id serial must be between 000001 and 999999.")

        _require_clean_text(
            "source_database",
            self.source_database,
        )
        _optional_clean_text(
            "source_assay_type",
            self.source_assay_type,
        )
        _optional_clean_text(
            "source_description",
            self.source_description,
        )

        _validate_identifier_tuple(
            "source_identifiers",
            self.source_identifiers,
            required=True,
        )
        _validate_identifier_tuple(
            "publication_identifiers",
            self.publication_identifiers,
            required=False,
        )
