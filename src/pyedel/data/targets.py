"""Biological target identity contracts."""

import re
from dataclasses import dataclass, field

from pyedel._validation import is_of_type


__all__ = [
    "ExternalIdentifier",
    "OrganismIdentity",
    "TargetIdentity",
]


_TARGET_ID_PATTERN = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*_[0-9]{6}")
_UNIPROT_NAMESPACE = "uniprot"


def _require_clean_text(field_name: str, value: str) -> None:
    """Validate required text without rewriting source-faithful content."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _target_serial(target_id: str) -> str:
    """Validate an internal target identifier and return its serial."""
    _require_clean_text("target_id", target_id)

    if _TARGET_ID_PATTERN.fullmatch(target_id) is None:
        raise ValueError(
            "target_id must end with a six-digit serial and contain only "
            "letters, digits, underscores, or permitted hyphens."
        )

    serial = target_id.rsplit("_", maxsplit=1)[1]

    if serial == "000000":
        raise ValueError("target_id serial must be between 000001 and 999999.")

    return serial


@dataclass(frozen=True, slots=True, kw_only=True)
class ExternalIdentifier:
    """Source-faithful identifier issued by an external namespace."""

    namespace: str
    value: str

    def __post_init__(self) -> None:
        """Validate the identifier without normalizing its stored value."""
        _require_clean_text("namespace", self.namespace)
        _require_clean_text("value", self.value)


@dataclass(frozen=True, slots=True, kw_only=True)
class OrganismIdentity:
    """Authoritative organism identity for a biological target."""

    taxonomy_id: int
    scientific_name: str

    def __post_init__(self) -> None:
        """Validate taxonomy identity and source-faithful scientific name."""
        if (
            isinstance(self.taxonomy_id, bool)
            or not is_of_type(self.taxonomy_id, int)
            or self.taxonomy_id <= 0
        ):
            raise ValueError("taxonomy_id must be a positive integer.")

        _require_clean_text("scientific_name", self.scientific_name)


@dataclass(frozen=True, slots=True, kw_only=True)
class TargetIdentity:
    """Stable internal identity of a biological target."""

    target_id: str
    canonical_name: str = field(compare=False)
    protein_name: str = field(compare=False)
    organism: OrganismIdentity = field(compare=False)
    preferred_external_identifier: ExternalIdentifier | None = field(
        default=None,
        compare=False,
    )
    external_identifiers: tuple[ExternalIdentifier, ...] = field(
        default=(),
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate target identity and its local cross-field invariants."""
        serial = _target_serial(self.target_id)

        _require_clean_text("canonical_name", self.canonical_name)
        _require_clean_text("protein_name", self.protein_name)

        if not is_of_type(self.organism, OrganismIdentity):
            raise ValueError("organism must be an OrganismIdentity.")

        preferred = self.preferred_external_identifier
        preferred_uniprot_value: str | None = None

        if preferred is not None:
            if not is_of_type(preferred, ExternalIdentifier):
                raise ValueError(
                    "preferred_external_identifier must be an "
                    "ExternalIdentifier or None."
                )

            if preferred.namespace.casefold() == _UNIPROT_NAMESPACE:
                preferred_uniprot_value = preferred.value

        if not is_of_type(self.external_identifiers, tuple):
            raise ValueError("external_identifiers must be a tuple.")

        for identifier in self.external_identifiers:
            if not is_of_type(identifier, ExternalIdentifier):
                raise ValueError(
                    "Every additional external identifier must be an "
                    "ExternalIdentifier."
                )

        identifier_keys = [
            (identifier.namespace.casefold(), identifier.value)
            for identifier in self.external_identifiers
        ]

        if len(set(identifier_keys)) != len(identifier_keys):
            raise ValueError("external_identifiers must not contain duplicates.")

        if preferred is not None:
            preferred_key = (
                preferred.namespace.casefold(),
                preferred.value,
            )

            if preferred_key in identifier_keys:
                raise ValueError(
                    "preferred_external_identifier must not be repeated "
                    "in external_identifiers."
                )

        additional_uniprot_exists = any(
            identifier.namespace.casefold() == _UNIPROT_NAMESPACE
            for identifier in self.external_identifiers
        )

        if additional_uniprot_exists and preferred_uniprot_value is None:
            raise ValueError("A UniProt identifier must be preferred when present.")

        if preferred_uniprot_value is None:
            expected_target_id = f"{self.canonical_name}_{serial}"
        else:
            expected_target_id = (
                f"{self.canonical_name}_{preferred_uniprot_value}_{serial}"
            )

        if self.target_id != expected_target_id:
            raise ValueError(
                "target_id is inconsistent with canonical_name and the "
                "preferred UniProt identifier."
            )
