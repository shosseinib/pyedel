"""Unit tests for receptor-state identity contracts."""

from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from pyedel.data.constructs import (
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
from pyedel.receptors.states import (
    BoundComponent,
    BoundComponentRole,
    ModificationState,
    ReceptorStateAnnotation,
    ReceptorStateIdentity,
    ResidueModification,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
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


def _construct(
    *,
    partial: bool = False,
) -> ConstructIdentity:
    return ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=(ConstructExtent.PARTIAL if partial else ConstructExtent.FULL_LENGTH),
        variant_state=ConstructVariantState.WILD_TYPE,
        sequence_segments=(
            (TargetSequenceSegment(start=20, end=298),) if partial else ()
        ),
    )


def _structure_reference() -> StructureReference:
    return StructureReference(
        structure_identifier=ExternalIdentifier(
            namespace="PDB",
            value="1HCK",
        ),
        chains=(
            StructureChainReference(
                label_asym_id="A",
                auth_asym_id="A",
            ),
        ),
        version="1",
    )


def _receptor_state(
    *,
    construct: ConstructIdentity | None = None,
    completeness: StructureCompleteness = StructureCompleteness.UNKNOWN,
    modification_state: ModificationState = ModificationState.UNKNOWN,
    unresolved_segments: tuple[TargetSequenceSegment, ...] = (),
    residue_modifications: tuple[ResidueModification, ...] = (),
    bound_components: tuple[BoundComponent, ...] = (),
    state_annotations: tuple[ReceptorStateAnnotation, ...] = (),
) -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=_construct() if construct is None else construct,
        structure_reference=_structure_reference(),
        completeness=completeness,
        modification_state=modification_state,
        unresolved_segments=unresolved_segments,
        residue_modifications=residue_modifications,
        bound_components=bound_components,
        state_annotations=state_annotations,
    )


def test_chain_reference_accepts_label_identifier_only() -> None:
    chain = StructureChainReference(
        label_asym_id="A",
    )

    assert chain.label_asym_id == "A"
    assert chain.auth_asym_id is None


def test_chain_reference_accepts_author_identifier_only() -> None:
    chain = StructureChainReference(
        auth_asym_id="A",
    )

    assert chain.label_asym_id is None
    assert chain.auth_asym_id == "A"


def test_chain_reference_preserves_distinct_label_and_author_ids() -> None:
    chain = StructureChainReference(
        label_asym_id="A",
        auth_asym_id="1",
    )

    assert chain.label_asym_id == "A"
    assert chain.auth_asym_id == "1"


def test_chain_reference_requires_at_least_one_identifier() -> None:
    with pytest.raises(ValueError):
        StructureChainReference()


@pytest.mark.parametrize(
    "value",
    ["", " A", "A "],
)
def test_chain_reference_rejects_invalid_label_text(
    value: str,
) -> None:
    with pytest.raises(ValueError):
        StructureChainReference(
            label_asym_id=value,
        )


def test_structure_reference_accepts_source_chain_context() -> None:
    reference = _structure_reference()

    assert reference.structure_identifier == ExternalIdentifier(
        namespace="PDB",
        value="1HCK",
    )
    assert reference.version == "1"
    assert len(reference.chains) == 1


def test_structure_reference_requires_external_identifier() -> None:
    with pytest.raises(ValueError):
        StructureReference(
            structure_identifier=cast(
                ExternalIdentifier,
                "1HCK",
            ),
            chains=(StructureChainReference(label_asym_id="A"),),
        )


def test_structure_reference_requires_chain_tuple() -> None:
    chain = StructureChainReference(label_asym_id="A")

    with pytest.raises(ValueError):
        StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=cast(
                tuple[StructureChainReference, ...],
                [chain],
            ),
        )


def test_structure_reference_requires_at_least_one_chain() -> None:
    with pytest.raises(ValueError):
        StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=(),
        )


def test_structure_reference_rejects_invalid_chain_item() -> None:
    with pytest.raises(ValueError):
        StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=cast(
                tuple[StructureChainReference, ...],
                ("A",),
            ),
        )


def test_structure_reference_rejects_duplicate_chains() -> None:
    chain = StructureChainReference(
        label_asym_id="A",
        auth_asym_id="A",
    )

    with pytest.raises(ValueError):
        StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=(chain, chain),
        )


@pytest.mark.parametrize(
    "version",
    ["", " 1", "1 "],
)
def test_structure_reference_rejects_invalid_version(
    version: str,
) -> None:
    with pytest.raises(ValueError):
        StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=(StructureChainReference(label_asym_id="A"),),
            version=version,
        )


def test_residue_modification_accepts_exact_ptm() -> None:
    modification = ResidueModification(
        position=160,
        residue="S",
        modification="phosphorylation",
    )

    assert modification.position == 160
    assert modification.residue == "S"
    assert modification.modification == "phosphorylation"


@pytest.mark.parametrize(
    ("position", "residue", "modification"),
    [
        (0, "S", "phosphorylation"),
        (-1, "S", "phosphorylation"),
        (160, "s", "phosphorylation"),
        (160, "X", "phosphorylation"),
        (160, "S", ""),
        (160, "S", " phosphorylation"),
    ],
)
def test_residue_modification_rejects_invalid_values(
    position: int,
    residue: str,
    modification: str,
) -> None:
    with pytest.raises(ValueError):
        ResidueModification(
            position=position,
            residue=residue,
            modification=modification,
        )


def test_bound_component_accepts_typed_component() -> None:
    component = BoundComponent(
        component_identifier=ExternalIdentifier(
            namespace="PDB CCD",
            value="ATP",
        ),
        role=BoundComponentRole.NUCLEOTIDE,
        instance_count=1,
    )

    assert component.role is BoundComponentRole.NUCLEOTIDE
    assert component.instance_count == 1


def test_bound_component_accepts_unknown_multiplicity() -> None:
    component = BoundComponent(
        component_identifier=ExternalIdentifier(
            namespace="PDB CCD",
            value="ZN",
        ),
        role=BoundComponentRole.METAL,
    )

    assert component.instance_count is None


def test_bound_component_rejects_raw_role_string() -> None:
    with pytest.raises(ValueError):
        BoundComponent(
            component_identifier=ExternalIdentifier(
                namespace="PDB CCD",
                value="ATP",
            ),
            role=cast(
                BoundComponentRole,
                "nucleotide",
            ),
        )


@pytest.mark.parametrize(
    "instance_count",
    [0, -1, cast(int, True)],
)
def test_bound_component_rejects_invalid_instance_count(
    instance_count: int,
) -> None:
    with pytest.raises(ValueError):
        BoundComponent(
            component_identifier=ExternalIdentifier(
                namespace="PDB CCD",
                value="ATP",
            ),
            role=BoundComponentRole.NUCLEOTIDE,
            instance_count=instance_count,
        )


def test_state_annotation_accepts_extensible_dimension() -> None:
    annotation = ReceptorStateAnnotation(
        dimension="alpha_c_helix",
        value="in",
    )

    assert annotation.dimension == "alpha_c_helix"
    assert annotation.value == "in"


@pytest.mark.parametrize(
    ("dimension", "value"),
    [
        ("", "active"),
        ("global_conformation", ""),
        (" global_conformation", "active"),
        ("global_conformation", "active "),
    ],
)
def test_state_annotation_rejects_invalid_text(
    dimension: str,
    value: str,
) -> None:
    with pytest.raises(ValueError):
        ReceptorStateAnnotation(
            dimension=dimension,
            value=value,
        )


@pytest.mark.parametrize(
    "completeness",
    [
        StructureCompleteness.COMPLETE,
        StructureCompleteness.INCOMPLETE,
        StructureCompleteness.UNKNOWN,
    ],
)
def test_receptor_state_preserves_distinct_completeness_states(
    completeness: StructureCompleteness,
) -> None:
    state = _receptor_state(
        completeness=completeness,
    )

    assert state.completeness is completeness


def test_incomplete_state_may_lack_exact_unresolved_segments() -> None:
    state = _receptor_state(
        completeness=StructureCompleteness.INCOMPLETE,
    )

    assert state.unresolved_segments == ()


def test_explicit_unresolved_segment_requires_incomplete_state() -> None:
    segment = TargetSequenceSegment(start=45, end=52)

    with pytest.raises(ValueError):
        _receptor_state(
            completeness=StructureCompleteness.UNKNOWN,
            unresolved_segments=(segment,),
        )


def test_receptor_state_accepts_ordered_nonoverlapping_unresolved_segments() -> None:
    segments = (
        TargetSequenceSegment(start=45, end=52),
        TargetSequenceSegment(start=170, end=175),
    )

    state = _receptor_state(
        completeness=StructureCompleteness.INCOMPLETE,
        unresolved_segments=segments,
    )

    assert state.unresolved_segments == segments


def test_receptor_state_rejects_unordered_unresolved_segments() -> None:
    with pytest.raises(ValueError):
        _receptor_state(
            completeness=StructureCompleteness.INCOMPLETE,
            unresolved_segments=(
                TargetSequenceSegment(start=170, end=175),
                TargetSequenceSegment(start=45, end=52),
            ),
        )


def test_receptor_state_rejects_overlapping_unresolved_segments() -> None:
    with pytest.raises(ValueError):
        _receptor_state(
            completeness=StructureCompleteness.INCOMPLETE,
            unresolved_segments=(
                TargetSequenceSegment(start=45, end=52),
                TargetSequenceSegment(start=52, end=60),
            ),
        )


def test_receptor_state_rejects_unresolved_segment_outside_known_construct() -> None:
    with pytest.raises(ValueError):
        _receptor_state(
            construct=_construct(partial=True),
            completeness=StructureCompleteness.INCOMPLETE,
            unresolved_segments=(TargetSequenceSegment(start=300, end=305),),
        )


@pytest.mark.parametrize(
    "modification_state",
    [
        ModificationState.UNMODIFIED,
        ModificationState.MODIFIED,
        ModificationState.UNKNOWN,
    ],
)
def test_receptor_state_preserves_distinct_modification_states(
    modification_state: ModificationState,
) -> None:
    state = _receptor_state(
        modification_state=modification_state,
    )

    assert state.modification_state is modification_state


def test_modified_state_may_lack_exact_modification_sites() -> None:
    state = _receptor_state(
        modification_state=ModificationState.MODIFIED,
    )

    assert state.residue_modifications == ()


def test_explicit_ptm_requires_modified_state() -> None:
    modification = ResidueModification(
        position=160,
        residue="S",
        modification="phosphorylation",
    )

    with pytest.raises(ValueError):
        _receptor_state(
            modification_state=ModificationState.UNKNOWN,
            residue_modifications=(modification,),
        )


def test_receptor_state_accepts_exact_ptm_within_known_construct() -> None:
    modification = ResidueModification(
        position=160,
        residue="S",
        modification="phosphorylation",
    )

    state = _receptor_state(
        construct=_construct(partial=True),
        modification_state=ModificationState.MODIFIED,
        residue_modifications=(modification,),
    )

    assert state.residue_modifications == (modification,)


def test_receptor_state_rejects_ptm_outside_known_construct() -> None:
    modification = ResidueModification(
        position=350,
        residue="S",
        modification="phosphorylation",
    )

    with pytest.raises(ValueError):
        _receptor_state(
            construct=_construct(partial=True),
            modification_state=ModificationState.MODIFIED,
            residue_modifications=(modification,),
        )


def test_receptor_state_rejects_multiple_ptms_at_same_position() -> None:
    first = ResidueModification(
        position=160,
        residue="S",
        modification="phosphorylation",
    )
    second = ResidueModification(
        position=160,
        residue="S",
        modification="acetylation",
    )

    with pytest.raises(ValueError):
        _receptor_state(
            modification_state=ModificationState.MODIFIED,
            residue_modifications=(first, second),
        )


def test_receptor_state_accepts_bound_components() -> None:
    components = (
        BoundComponent(
            component_identifier=ExternalIdentifier(
                namespace="PDB CCD",
                value="ATP",
            ),
            role=BoundComponentRole.NUCLEOTIDE,
            instance_count=1,
        ),
        BoundComponent(
            component_identifier=ExternalIdentifier(
                namespace="PDB CCD",
                value="MG",
            ),
            role=BoundComponentRole.METAL,
            instance_count=1,
        ),
    )

    state = _receptor_state(
        bound_components=components,
    )

    assert state.bound_components == components


def test_receptor_state_rejects_duplicate_bound_components() -> None:
    component = BoundComponent(
        component_identifier=ExternalIdentifier(
            namespace="PDB CCD",
            value="ATP",
        ),
        role=BoundComponentRole.NUCLEOTIDE,
        instance_count=1,
    )

    with pytest.raises(ValueError):
        _receptor_state(
            bound_components=(component, component),
        )


def test_receptor_state_accepts_extensible_annotations() -> None:
    annotations = (
        ReceptorStateAnnotation(
            dimension="global_conformation",
            value="active",
        ),
        ReceptorStateAnnotation(
            dimension="alpha_c_helix",
            value="in",
        ),
    )

    state = _receptor_state(
        state_annotations=annotations,
    )

    assert state.state_annotations == annotations


def test_receptor_state_rejects_duplicate_annotations_case_insensitive_dimension() -> (
    None
):
    with pytest.raises(ValueError):
        _receptor_state(
            state_annotations=(
                ReceptorStateAnnotation(
                    dimension="Global_Conformation",
                    value="active",
                ),
                ReceptorStateAnnotation(
                    dimension="global_conformation",
                    value="active",
                ),
            ),
        )


def test_receptor_state_rejects_raw_completeness_string() -> None:
    with pytest.raises(ValueError):
        ReceptorStateIdentity(
            receptor_state_id="RSTATE_000001",
            construct=_construct(),
            structure_reference=_structure_reference(),
            completeness=cast(
                StructureCompleteness,
                "unknown",
            ),
            modification_state=ModificationState.UNKNOWN,
        )


def test_receptor_state_rejects_raw_modification_state_string() -> None:
    with pytest.raises(ValueError):
        ReceptorStateIdentity(
            receptor_state_id="RSTATE_000001",
            construct=_construct(),
            structure_reference=_structure_reference(),
            completeness=StructureCompleteness.UNKNOWN,
            modification_state=cast(
                ModificationState,
                "unknown",
            ),
        )


@pytest.mark.parametrize(
    "receptor_state_id",
    [
        "RSTATE_000000",
        "RSTATE_00001",
        "rstate_000001",
        "STATE_000001",
        "RSTATE_000001 ",
    ],
)
def test_receptor_state_rejects_invalid_internal_id(
    receptor_state_id: str,
) -> None:
    with pytest.raises(ValueError):
        ReceptorStateIdentity(
            receptor_state_id=receptor_state_id,
            construct=_construct(),
            structure_reference=_structure_reference(),
            completeness=StructureCompleteness.UNKNOWN,
            modification_state=ModificationState.UNKNOWN,
        )


def test_receptor_state_equality_depends_only_on_internal_id() -> None:
    first = ReceptorStateIdentity(
        receptor_state_id="RSTATE_000002",
        construct=_construct(),
        structure_reference=_structure_reference(),
        completeness=StructureCompleteness.COMPLETE,
        modification_state=ModificationState.UNMODIFIED,
    )
    second = ReceptorStateIdentity(
        receptor_state_id="RSTATE_000002",
        construct=_construct(),
        structure_reference=_structure_reference(),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )

    assert first == second
    assert hash(first) == hash(second)


def test_receptor_state_is_immutable() -> None:
    state = _receptor_state()

    with pytest.raises(FrozenInstanceError):
        setattr(
            state,
            "completeness",
            StructureCompleteness.COMPLETE,
        )


def test_receptor_state_contains_only_current_scope_fields() -> None:
    assert {item.name for item in fields(ReceptorStateIdentity)} == {
        "receptor_state_id",
        "construct",
        "structure_reference",
        "completeness",
        "modification_state",
        "unresolved_segments",
        "residue_modifications",
        "bound_components",
        "state_annotations",
    }
