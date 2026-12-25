"""Receptor-state identity contracts."""

import re
from dataclasses import dataclass, field
from enum import StrEnum
from itertools import pairwise

from pyedel.data.constructs import ConstructIdentity, TargetSequenceSegment
from pyedel.data.targets import ExternalIdentifier
from pyedel.receptors._validation import is_of_type


__all__ = [
    "BoundComponent",
    "BoundComponentRole",
    "ModificationState",
    "ReceptorStateAnnotation",
    "ReceptorStateIdentity",
    "ResidueModification",
    "StructureChainReference",
    "StructureCompleteness",
    "StructureReference",
]


_RECEPTOR_STATE_ID_PATTERN = re.compile(r"RSTATE_[0-9]{6}")
_AMINO_ACID_CODES = frozenset("ACDEFGHIKLMNPQRSTVWYOU")


class StructureCompleteness(StrEnum):
    """Known coordinate completeness of a receptor structure."""

    COMPLETE = "complete"
    INCOMPLETE = "incomplete"
    UNKNOWN = "unknown"


class ModificationState(StrEnum):
    """Known post-translational modification state of a receptor."""

    UNMODIFIED = "unmodified"
    MODIFIED = "modified"
    UNKNOWN = "unknown"


class BoundComponentRole(StrEnum):
    """Scientific role assigned to a state-defining bound component."""

    LIGAND = "ligand"
    COFACTOR = "cofactor"
    NUCLEOTIDE = "nucleotide"
    METAL = "metal"
    ION = "ion"
    WATER = "water"
    OTHER = "other"


def _clean_text(field_name: str, value: str) -> str:
    """Return source-faithful text after local contract validation."""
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
    """Return optional source-faithful text after validation."""
    if value is None:
        return None

    return _clean_text(field_name, value)


def _positive_integer(field_name: str, value: int) -> None:
    """Validate a positive integer."""
    if isinstance(value, bool) or not is_of_type(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _amino_acid_code(field_name: str, value: str) -> None:
    """Validate an exact uppercase one-letter amino-acid code."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if len(value) != 1 or value not in _AMINO_ACID_CODES:
        raise ValueError(
            f"{field_name} must be an uppercase one-letter amino-acid code."
        )


def _position_within_known_construct(
    construct: ConstructIdentity,
    position: int,
) -> bool:
    """Return whether a position is compatible with known construct bounds."""
    if not construct.sequence_segments:
        return True

    return any(
        map(
            lambda segment: segment.start <= position <= segment.end,
            construct.sequence_segments,
        )
    )


def _segment_within_known_construct(
    construct: ConstructIdentity,
    segment: TargetSequenceSegment,
) -> bool:
    """Return whether a segment is compatible with known construct bounds."""
    if not construct.sequence_segments:
        return True

    return any(
        map(
            lambda retained: (
                retained.start <= segment.start and segment.end <= retained.end
            ),
            construct.sequence_segments,
        )
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class StructureChainReference:
    """Source-faithful chain identifiers for one structural chain."""

    label_asym_id: str | None = None
    auth_asym_id: str | None = None

    def __post_init__(self) -> None:
        """Require at least one usable chain identifier."""
        _optional_clean_text(
            "label_asym_id",
            self.label_asym_id,
        )
        _optional_clean_text(
            "auth_asym_id",
            self.auth_asym_id,
        )

        if self.label_asym_id is None and self.auth_asym_id is None:
            raise ValueError("At least one chain identifier must be provided.")


@dataclass(frozen=True, slots=True, kw_only=True)
class StructureReference:
    """Reference to the source structure and receptor-chain context."""

    structure_identifier: ExternalIdentifier
    chains: tuple[StructureChainReference, ...]
    version: str | None = None

    def __post_init__(self) -> None:
        """Validate structure identity, chain context, and optional version."""
        if not is_of_type(
            self.structure_identifier,
            ExternalIdentifier,
        ):
            raise ValueError("structure_identifier must be an ExternalIdentifier.")

        if not is_of_type(self.chains, tuple):
            raise ValueError("chains must be a tuple.")

        if not self.chains:
            raise ValueError("chains must not be empty.")

        if not all(
            map(
                lambda chain: is_of_type(
                    chain,
                    StructureChainReference,
                ),
                self.chains,
            )
        ):
            raise ValueError("Every chains item must be a StructureChainReference.")

        if len(set(self.chains)) != len(self.chains):
            raise ValueError("chains must not contain duplicates.")

        _optional_clean_text("version", self.version)


@dataclass(frozen=True, slots=True, kw_only=True)
class ResidueModification:
    """Exact post-translational modification at a canonical target position."""

    position: int
    residue: str
    modification: str

    def __post_init__(self) -> None:
        """Validate position, residue identity, and modification label."""
        _positive_integer("position", self.position)
        _amino_acid_code("residue", self.residue)
        _clean_text("modification", self.modification)


@dataclass(frozen=True, slots=True, kw_only=True)
class BoundComponent:
    """State-defining non-polymer component associated with a receptor."""

    component_identifier: ExternalIdentifier
    role: BoundComponentRole
    instance_count: int | None = None

    def __post_init__(self) -> None:
        """Validate component identity, role, and optional multiplicity."""
        if not is_of_type(
            self.component_identifier,
            ExternalIdentifier,
        ):
            raise ValueError("component_identifier must be an ExternalIdentifier.")

        if not is_of_type(self.role, BoundComponentRole):
            raise ValueError("role must be a BoundComponentRole.")

        if self.instance_count is not None:
            _positive_integer(
                "instance_count",
                self.instance_count,
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorStateAnnotation:
    """Extensible target-specific structural-state annotation."""

    dimension: str
    value: str

    def __post_init__(self) -> None:
        """Validate source-faithful annotation text."""
        _clean_text("dimension", self.dimension)
        _clean_text("value", self.value)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorStateIdentity:
    """Stable identity of a construct-linked structural receptor state."""

    receptor_state_id: str
    construct: ConstructIdentity = field(compare=False)
    structure_reference: StructureReference = field(compare=False)
    completeness: StructureCompleteness = field(compare=False)
    modification_state: ModificationState = field(compare=False)
    unresolved_segments: tuple[TargetSequenceSegment, ...] = field(
        default=(),
        compare=False,
    )
    residue_modifications: tuple[ResidueModification, ...] = field(
        default=(),
        compare=False,
    )
    bound_components: tuple[BoundComponent, ...] = field(
        default=(),
        compare=False,
    )
    state_annotations: tuple[ReceptorStateAnnotation, ...] = field(
        default=(),
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate receptor-state identity and structural-state invariants."""
        _clean_text(
            "receptor_state_id",
            self.receptor_state_id,
        )

        if _RECEPTOR_STATE_ID_PATTERN.fullmatch(self.receptor_state_id) is None:
            raise ValueError(
                "receptor_state_id must use the form RSTATE_<six_digit_serial>."
            )

        if self.receptor_state_id.endswith("_000000"):
            raise ValueError(
                "receptor_state_id serial must be between 000001 and 999999."
            )

        if not is_of_type(
            self.construct,
            ConstructIdentity,
        ):
            raise ValueError("construct must be a ConstructIdentity.")

        if not is_of_type(
            self.structure_reference,
            StructureReference,
        ):
            raise ValueError("structure_reference must be a StructureReference.")

        if not is_of_type(
            self.completeness,
            StructureCompleteness,
        ):
            raise ValueError("completeness must be a StructureCompleteness.")

        if not is_of_type(
            self.modification_state,
            ModificationState,
        ):
            raise ValueError("modification_state must be a ModificationState.")

        if not is_of_type(
            self.unresolved_segments,
            tuple,
        ):
            raise ValueError("unresolved_segments must be a tuple.")

        if not all(
            map(
                lambda segment: is_of_type(
                    segment,
                    TargetSequenceSegment,
                ),
                self.unresolved_segments,
            )
        ):
            raise ValueError(
                "Every unresolved_segments item must be a TargetSequenceSegment."
            )

        if (
            self.unresolved_segments
            and self.completeness is not StructureCompleteness.INCOMPLETE
        ):
            raise ValueError(
                "Explicit unresolved segments require completeness=incomplete."
            )

        starts = tuple(
            map(
                lambda segment: segment.start,
                self.unresolved_segments,
            )
        )

        if starts != tuple(sorted(starts)):
            raise ValueError("unresolved_segments must be ordered by start.")

        if any(
            map(
                lambda pair: pair[0].end >= pair[1].start,
                pairwise(self.unresolved_segments),
            )
        ):
            raise ValueError("unresolved_segments must not overlap.")

        if not all(
            map(
                lambda segment: _segment_within_known_construct(
                    self.construct,
                    segment,
                ),
                self.unresolved_segments,
            )
        ):
            raise ValueError(
                "Every unresolved segment must fall within known construct boundaries."
            )

        if not is_of_type(
            self.residue_modifications,
            tuple,
        ):
            raise ValueError("residue_modifications must be a tuple.")

        if not all(
            map(
                lambda modification: is_of_type(
                    modification,
                    ResidueModification,
                ),
                self.residue_modifications,
            )
        ):
            raise ValueError(
                "Every residue_modifications item must be a ResidueModification."
            )

        if (
            self.residue_modifications
            and self.modification_state is not ModificationState.MODIFIED
        ):
            raise ValueError(
                "Explicit residue modifications require modification_state=modified."
            )

        modification_positions = tuple(
            map(
                lambda modification: modification.position,
                self.residue_modifications,
            )
        )

        if len(set(modification_positions)) != len(modification_positions):
            raise ValueError(
                "A receptor state must not contain multiple "
                "residue modifications at the same canonical position."
            )

        if not all(
            map(
                lambda modification: _position_within_known_construct(
                    self.construct,
                    modification.position,
                ),
                self.residue_modifications,
            )
        ):
            raise ValueError(
                "Every residue modification must fall within "
                "known construct boundaries."
            )

        if not is_of_type(
            self.bound_components,
            tuple,
        ):
            raise ValueError("bound_components must be a tuple.")

        if not all(
            map(
                lambda component: is_of_type(
                    component,
                    BoundComponent,
                ),
                self.bound_components,
            )
        ):
            raise ValueError("Every bound_components item must be a BoundComponent.")

        component_keys = tuple(
            map(
                lambda component: (
                    component.role,
                    component.component_identifier.namespace.casefold(),
                    component.component_identifier.value,
                    component.instance_count,
                ),
                self.bound_components,
            )
        )

        if len(set(component_keys)) != len(component_keys):
            raise ValueError("bound_components must not contain exact duplicates.")

        if not is_of_type(
            self.state_annotations,
            tuple,
        ):
            raise ValueError("state_annotations must be a tuple.")

        if not all(
            map(
                lambda annotation: is_of_type(
                    annotation,
                    ReceptorStateAnnotation,
                ),
                self.state_annotations,
            )
        ):
            raise ValueError(
                "Every state_annotations item must be a ReceptorStateAnnotation."
            )

        annotation_keys = tuple(
            map(
                lambda annotation: (
                    annotation.dimension.casefold(),
                    annotation.value,
                ),
                self.state_annotations,
            )
        )

        if len(set(annotation_keys)) != len(annotation_keys):
            raise ValueError("state_annotations must not contain exact duplicates.")
