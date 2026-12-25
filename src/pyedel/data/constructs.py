"""Protein construct identity contracts."""

import re
from dataclasses import dataclass, field
from enum import StrEnum

from pyedel._validation import is_of_type
from pyedel.data.targets import TargetIdentity


__all__ = [
    "AminoAcidSubstitution",
    "ConstructExtent",
    "ConstructIdentity",
    "ConstructVariantState",
    "TargetSequenceSegment",
]


_CONSTRUCT_ID_PATTERN = re.compile(r"CONSTRUCT_[0-9]{6}")
_AMINO_ACID_CODES = frozenset("ACDEFGHIKLMNPQRSTVWYOU")


class ConstructExtent(StrEnum):
    """Relationship between a construct and its canonical target sequence."""

    FULL_LENGTH = "full_length"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class ConstructVariantState(StrEnum):
    """Known mutation state of a protein construct."""

    WILD_TYPE = "wild_type"
    MUTANT = "mutant"
    UNKNOWN = "unknown"


def _positive_integer(field_name: str, value: int) -> None:
    """Validate a positive integer coordinate."""
    if isinstance(value, bool) or not is_of_type(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _amino_acid_code(field_name: str, value: str) -> None:
    """Validate an exact one-letter amino-acid code."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if len(value) != 1 or value not in _AMINO_ACID_CODES:
        raise ValueError(
            f"{field_name} must be an uppercase one-letter amino-acid code."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class TargetSequenceSegment:
    """Inclusive segment in canonical target-sequence coordinates."""

    start: int
    end: int

    def __post_init__(self) -> None:
        """Validate positive inclusive sequence boundaries."""
        _positive_integer("start", self.start)
        _positive_integer("end", self.end)

        if self.start > self.end:
            raise ValueError("start must be less than or equal to end.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AminoAcidSubstitution:
    """Exact substitution in canonical target-sequence coordinates."""

    position: int
    reference_residue: str
    alternate_residue: str

    def __post_init__(self) -> None:
        """Validate mutation position and residue identities."""
        _positive_integer("position", self.position)
        _amino_acid_code(
            "reference_residue",
            self.reference_residue,
        )
        _amino_acid_code(
            "alternate_residue",
            self.alternate_residue,
        )

        if self.reference_residue == self.alternate_residue:
            raise ValueError("reference_residue and alternate_residue must differ.")


def _position_in_segments(
    position: int,
    segments: tuple[TargetSequenceSegment, ...],
) -> bool:
    """Return whether a canonical position is retained by a construct."""
    return any(
        map(
            lambda segment: segment.start <= position <= segment.end,
            segments,
        )
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ConstructIdentity:
    """Stable identity of a target-linked protein construct."""

    construct_id: str
    target: TargetIdentity = field(compare=False)
    extent: ConstructExtent = field(compare=False)
    variant_state: ConstructVariantState = field(compare=False)
    sequence_segments: tuple[TargetSequenceSegment, ...] = field(
        default=(),
        compare=False,
    )
    mutations: tuple[AminoAcidSubstitution, ...] = field(
        default=(),
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate construct identity and sequence-level invariants."""
        if not is_of_type(self.construct_id, str):
            raise ValueError("construct_id must be a string.")

        if not self.construct_id:
            raise ValueError("construct_id must not be empty.")

        if self.construct_id != self.construct_id.strip():
            raise ValueError("construct_id must not contain surrounding whitespace.")

        if _CONSTRUCT_ID_PATTERN.fullmatch(self.construct_id) is None:
            raise ValueError(
                "construct_id must use the form CONSTRUCT_<six_digit_serial>."
            )

        if self.construct_id.endswith("_000000"):
            raise ValueError("construct_id serial must be between 000001 and 999999.")

        if not is_of_type(self.target, TargetIdentity):
            raise ValueError("target must be a TargetIdentity.")

        if not is_of_type(self.extent, ConstructExtent):
            raise ValueError("extent must be a ConstructExtent.")

        if not is_of_type(
            self.variant_state,
            ConstructVariantState,
        ):
            raise ValueError("variant_state must be a ConstructVariantState.")

        if not is_of_type(self.sequence_segments, tuple):
            raise ValueError("sequence_segments must be a tuple.")

        if not all(
            map(
                lambda segment: is_of_type(
                    segment,
                    TargetSequenceSegment,
                ),
                self.sequence_segments,
            )
        ):
            raise ValueError(
                "Every sequence_segments item must be a TargetSequenceSegment."
            )

        if self.sequence_segments and self.extent is not ConstructExtent.PARTIAL:
            raise ValueError(
                "sequence_segments may be specified only for a partial construct."
            )

        starts = tuple(
            map(
                lambda segment: segment.start,
                self.sequence_segments,
            )
        )

        if starts != tuple(sorted(starts)):
            raise ValueError("sequence_segments must be ordered by start.")

        segment_pairs = tuple(
            zip(
                self.sequence_segments,
                self.sequence_segments[1:],
            )
        )

        if any(
            map(
                lambda pair: pair[0].end >= pair[1].start,
                segment_pairs,
            )
        ):
            raise ValueError("sequence_segments must not overlap.")

        if not is_of_type(self.mutations, tuple):
            raise ValueError("mutations must be a tuple.")

        if not all(
            map(
                lambda mutation: is_of_type(
                    mutation,
                    AminoAcidSubstitution,
                ),
                self.mutations,
            )
        ):
            raise ValueError("Every mutations item must be an AminoAcidSubstitution.")

        if self.mutations and self.variant_state is not ConstructVariantState.MUTANT:
            raise ValueError("Explicit mutations require variant_state=mutant.")

        mutation_positions = tuple(
            map(
                lambda mutation: mutation.position,
                self.mutations,
            )
        )

        if len(set(mutation_positions)) != len(mutation_positions):
            raise ValueError(
                "A construct must not contain multiple "
                "substitutions at the same canonical position."
            )

        if self.sequence_segments and not all(
            map(
                lambda mutation: _position_in_segments(
                    mutation.position,
                    self.sequence_segments,
                ),
                self.mutations,
            )
        ):
            raise ValueError(
                "Every explicit mutation must fall within a "
                "retained target-sequence segment."
            )
