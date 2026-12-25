"""Chemical compound identity contracts."""

import re
from dataclasses import dataclass, field

from pyedel._validation import is_of_type
from pyedel.data.targets import ExternalIdentifier


__all__ = [
    "CompoundIdentity",
]


_COMPOUND_ID_PATTERN = re.compile(r"CMPD_[0-9]{6}")


@dataclass(frozen=True, slots=True, kw_only=True)
class CompoundIdentity:
    """Stable internal identity of a curated compound.

    Parameters
    ----------
    compound_id : str
        Internal identifier of the form ``CMPD_`` followed by six digits,
        with serial 000001 through 999999.
    preferred_name : str or None, optional
        Researcher-resolvable name, without surrounding whitespace.
    preferred_external_identifier : ExternalIdentifier or None, optional
        Preferred identifier in an external namespace.
    external_identifiers : tuple of ExternalIdentifier, optional
        Additional identifiers, without duplicate namespace/value pairs or
        repetition of the preferred identifier.

    Raises
    ------
    ValueError
        If the identifier or metadata violates the identity contract, or
        neither a name nor an external identifier is supplied.

    Notes
    -----
    Equality uses the internal compound ID. Names and external identifiers
    are not equality keys. Constructing this record does not establish
    chemical equivalence, stereochemistry, or authentic source provenance.
    """

    compound_id: str
    preferred_name: str | None = field(
        default=None,
        compare=False,
    )
    preferred_external_identifier: ExternalIdentifier | None = field(
        default=None,
        compare=False,
    )
    external_identifiers: tuple[ExternalIdentifier, ...] = field(
        default=(),
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate compound identity and its local invariants."""
        if not is_of_type(self.compound_id, str):
            raise ValueError("compound_id must be a string.")

        if not self.compound_id:
            raise ValueError("compound_id must not be empty.")

        if self.compound_id != self.compound_id.strip():
            raise ValueError("compound_id must not contain surrounding whitespace.")

        if _COMPOUND_ID_PATTERN.fullmatch(self.compound_id) is None:
            raise ValueError("compound_id must use the form CMPD_<six_digit_serial>.")

        if self.compound_id.endswith("_000000"):
            raise ValueError("compound_id serial must be between 000001 and 999999.")

        if self.preferred_name is not None:
            if not is_of_type(self.preferred_name, str):
                raise ValueError("preferred_name must be a string or None.")

            if not self.preferred_name:
                raise ValueError("preferred_name must not be empty when provided.")

            if self.preferred_name != self.preferred_name.strip():
                raise ValueError(
                    "preferred_name must not contain surrounding whitespace."
                )

        preferred = self.preferred_external_identifier

        if preferred is not None and not is_of_type(
            preferred,
            ExternalIdentifier,
        ):
            raise ValueError(
                "preferred_external_identifier must be an ExternalIdentifier or None."
            )

        if not is_of_type(self.external_identifiers, tuple):
            raise ValueError("external_identifiers must be a tuple.")

        for identifier in self.external_identifiers:
            if not is_of_type(identifier, ExternalIdentifier):
                raise ValueError(
                    "Every additional external identifier must be an "
                    "ExternalIdentifier."
                )

        identifier_keys = tuple(
            (
                identifier.namespace.casefold(),
                identifier.value,
            )
            for identifier in self.external_identifiers
        )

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

        if (
            self.preferred_name is None
            and preferred is None
            and not self.external_identifiers
        ):
            raise ValueError(
                "CompoundIdentity must include at least one "
                "researcher-resolvable name or external identifier."
            )

    @property
    def all_external_identifiers(
        self,
    ) -> tuple[ExternalIdentifier, ...]:
        """Return all external identifiers with the preferred one first."""
        preferred = self.preferred_external_identifier

        if preferred is None:
            return self.external_identifiers

        return (
            preferred,
            *self.external_identifiers,
        )
