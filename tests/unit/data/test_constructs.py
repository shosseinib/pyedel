"""Unit tests for protein construct identity contracts."""

from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from pyedel.data.constructs import (
    AminoAcidSubstitution,
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
    TargetSequenceSegment,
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


def test_target_sequence_segment_accepts_valid_interval() -> None:
    segment = TargetSequenceSegment(
        start=10,
        end=200,
    )

    assert segment.start == 10
    assert segment.end == 200


@pytest.mark.parametrize(
    ("start", "end"),
    [
        (0, 10),
        (-1, 10),
        (10, 0),
        (20, 10),
    ],
)
def test_target_sequence_segment_rejects_invalid_interval(
    start: int,
    end: int,
) -> None:
    with pytest.raises(ValueError):
        TargetSequenceSegment(
            start=start,
            end=end,
        )


def test_target_sequence_segment_rejects_bool_coordinate() -> None:
    with pytest.raises(ValueError):
        TargetSequenceSegment(
            start=cast(int, True),
            end=10,
        )


def test_amino_acid_substitution_accepts_exact_change() -> None:
    mutation = AminoAcidSubstitution(
        position=162,
        reference_residue="A",
        alternate_residue="V",
    )

    assert mutation.position == 162
    assert mutation.reference_residue == "A"
    assert mutation.alternate_residue == "V"


@pytest.mark.parametrize(
    ("reference_residue", "alternate_residue"),
    [
        ("a", "V"),
        ("A", "v"),
        ("X", "V"),
        ("AA", "V"),
        ("A", "A"),
    ],
)
def test_amino_acid_substitution_rejects_invalid_change(
    reference_residue: str,
    alternate_residue: str,
) -> None:
    with pytest.raises(ValueError):
        AminoAcidSubstitution(
            position=162,
            reference_residue=reference_residue,
            alternate_residue=alternate_residue,
        )


def test_construct_accepts_full_length_wild_type() -> None:
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )

    assert construct.extent is ConstructExtent.FULL_LENGTH
    assert construct.variant_state is ConstructVariantState.WILD_TYPE
    assert construct.sequence_segments == ()
    assert construct.mutations == ()


def test_construct_accepts_partial_construct_with_boundaries() -> None:
    segment = TargetSequenceSegment(
        start=20,
        end=298,
    )
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000002",
        target=_target(),
        extent=ConstructExtent.PARTIAL,
        variant_state=ConstructVariantState.WILD_TYPE,
        sequence_segments=(segment,),
    )

    assert construct.sequence_segments == (segment,)


def test_construct_accepts_partial_construct_with_unknown_boundaries() -> None:
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000003",
        target=_target(),
        extent=ConstructExtent.PARTIAL,
        variant_state=ConstructVariantState.UNKNOWN,
    )

    assert construct.sequence_segments == ()


def test_construct_accepts_known_mutant_without_exact_substitution() -> None:
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000004",
        target=_target(),
        extent=ConstructExtent.UNKNOWN,
        variant_state=ConstructVariantState.MUTANT,
    )

    assert construct.mutations == ()


def test_construct_accepts_explicit_mutation() -> None:
    mutation = AminoAcidSubstitution(
        position=162,
        reference_residue="A",
        alternate_residue="V",
    )
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000005",
        target=_target(),
        extent=ConstructExtent.PARTIAL,
        variant_state=ConstructVariantState.MUTANT,
        sequence_segments=(
            TargetSequenceSegment(
                start=20,
                end=298,
            ),
        ),
        mutations=(mutation,),
    )

    assert construct.mutations == (mutation,)


@pytest.mark.parametrize(
    "construct_id",
    [
        "CONSTRUCT_000000",
        "CONSTRUCT_00001",
        "construct_000001",
        "CSTR_000001",
        "CONSTRUCT_000001 ",
    ],
)
def test_construct_rejects_invalid_internal_id(
    construct_id: str,
) -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id=construct_id,
            target=_target(),
            extent=ConstructExtent.UNKNOWN,
            variant_state=ConstructVariantState.UNKNOWN,
        )


def test_construct_rejects_non_target() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000006",
            target=cast(TargetIdentity, "CDK2"),
            extent=ConstructExtent.UNKNOWN,
            variant_state=ConstructVariantState.UNKNOWN,
        )


def test_construct_rejects_raw_extent_string() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000007",
            target=_target(),
            extent=cast(
                ConstructExtent,
                "partial",
            ),
            variant_state=ConstructVariantState.UNKNOWN,
        )


def test_construct_rejects_raw_variant_state_string() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000008",
            target=_target(),
            extent=ConstructExtent.UNKNOWN,
            variant_state=cast(
                ConstructVariantState,
                "mutant",
            ),
        )


def test_construct_requires_sequence_segment_tuple() -> None:
    segment = TargetSequenceSegment(
        start=20,
        end=298,
    )

    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000009",
            target=_target(),
            extent=ConstructExtent.PARTIAL,
            variant_state=ConstructVariantState.UNKNOWN,
            sequence_segments=cast(
                tuple[TargetSequenceSegment, ...],
                [segment],
            ),
        )


def test_construct_rejects_invalid_sequence_segment_item() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000010",
            target=_target(),
            extent=ConstructExtent.PARTIAL,
            variant_state=ConstructVariantState.UNKNOWN,
            sequence_segments=cast(
                tuple[TargetSequenceSegment, ...],
                ("20-298",),
            ),
        )


def test_construct_rejects_segments_for_non_partial_extent() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000011",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
            sequence_segments=(
                TargetSequenceSegment(
                    start=1,
                    end=298,
                ),
            ),
        )


def test_construct_requires_ordered_segments() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000012",
            target=_target(),
            extent=ConstructExtent.PARTIAL,
            variant_state=ConstructVariantState.UNKNOWN,
            sequence_segments=(
                TargetSequenceSegment(
                    start=200,
                    end=250,
                ),
                TargetSequenceSegment(
                    start=20,
                    end=100,
                ),
            ),
        )


def test_construct_rejects_overlapping_segments() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000013",
            target=_target(),
            extent=ConstructExtent.PARTIAL,
            variant_state=ConstructVariantState.UNKNOWN,
            sequence_segments=(
                TargetSequenceSegment(
                    start=20,
                    end=100,
                ),
                TargetSequenceSegment(
                    start=100,
                    end=200,
                ),
            ),
        )


def test_construct_requires_mutation_tuple() -> None:
    mutation = AminoAcidSubstitution(
        position=162,
        reference_residue="A",
        alternate_residue="V",
    )

    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000014",
            target=_target(),
            extent=ConstructExtent.UNKNOWN,
            variant_state=ConstructVariantState.MUTANT,
            mutations=cast(
                tuple[AminoAcidSubstitution, ...],
                [mutation],
            ),
        )


@pytest.mark.parametrize(
    "variant_state",
    [
        ConstructVariantState.WILD_TYPE,
        ConstructVariantState.UNKNOWN,
    ],
)
def test_construct_explicit_mutation_requires_mutant_state(
    variant_state: ConstructVariantState,
) -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000015",
            target=_target(),
            extent=ConstructExtent.UNKNOWN,
            variant_state=variant_state,
            mutations=(
                AminoAcidSubstitution(
                    position=162,
                    reference_residue="A",
                    alternate_residue="V",
                ),
            ),
        )


def test_construct_rejects_multiple_substitutions_at_same_position() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000016",
            target=_target(),
            extent=ConstructExtent.UNKNOWN,
            variant_state=ConstructVariantState.MUTANT,
            mutations=(
                AminoAcidSubstitution(
                    position=162,
                    reference_residue="A",
                    alternate_residue="V",
                ),
                AminoAcidSubstitution(
                    position=162,
                    reference_residue="A",
                    alternate_residue="G",
                ),
            ),
        )


def test_construct_rejects_mutation_outside_retained_segments() -> None:
    with pytest.raises(ValueError):
        ConstructIdentity(
            construct_id="CONSTRUCT_000017",
            target=_target(),
            extent=ConstructExtent.PARTIAL,
            variant_state=ConstructVariantState.MUTANT,
            sequence_segments=(
                TargetSequenceSegment(
                    start=20,
                    end=100,
                ),
            ),
            mutations=(
                AminoAcidSubstitution(
                    position=162,
                    reference_residue="A",
                    alternate_residue="V",
                ),
            ),
        )


def test_construct_equality_depends_only_on_construct_id() -> None:
    first = ConstructIdentity(
        construct_id="CONSTRUCT_000018",
        target=_target(),
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    second = ConstructIdentity(
        construct_id="CONSTRUCT_000018",
        target=_target(),
        extent=ConstructExtent.UNKNOWN,
        variant_state=ConstructVariantState.UNKNOWN,
    )

    assert first == second
    assert hash(first) == hash(second)


def test_construct_is_immutable() -> None:
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000019",
        target=_target(),
        extent=ConstructExtent.UNKNOWN,
        variant_state=ConstructVariantState.UNKNOWN,
    )

    with pytest.raises(FrozenInstanceError):
        setattr(
            construct,
            "variant_state",
            ConstructVariantState.MUTANT,
        )


def test_construct_contains_only_current_scope_fields() -> None:
    assert {item.name for item in fields(ConstructIdentity)} == {
        "construct_id",
        "target",
        "extent",
        "variant_state",
        "sequence_segments",
        "mutations",
    }
