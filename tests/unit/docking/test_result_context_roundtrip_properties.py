"""Generated round-trip tests for PyEDEL-owned docking context codecs."""

from hypothesis import given
from hypothesis import strategies as st

from pyedel.docking.autodock4_context import (
    AutoDock4LigandMappingProvenance,
    AutoDock4ResultContextManifest,
    parse_autodock4_result_context_manifest,
    render_autodock4_result_context_manifest,
)
from pyedel.docking.autodock4_results import (
    AutoDock4AuxiliaryAtomReference,
    AutoDock4CompoundAtomReference,
    AutoDock4LigandAtomMap,
)
from pyedel.docking.executions import InputArtifactDigest
from pyedel.docking.poses import CoordinateFrameIdentity
from pyedel.docking.vina_context import (
    VinaLigandMappingProvenance,
    VinaResultContextManifest,
    parse_vina_result_context_manifest,
    render_vina_result_context_manifest,
)
from pyedel.docking.vina_results import (
    VinaAuxiliaryAtomReference,
    VinaCompoundAtomReference,
    VinaLigandAtomMap,
)

_SAFE_TEXT = st.text(
    alphabet="abcXYZ012_-αβγ",
    min_size=1,
    max_size=12,
)
_SHA256 = st.binary(min_size=32, max_size=32).map(bytes.hex)
_SERIAL = st.integers(min_value=1, max_value=999_999)
_ATOMIC_NUMBERS = st.lists(
    st.integers(min_value=1, max_value=118),
    min_size=1,
    max_size=4,
)


def _serial_id(prefix: str, serial: int) -> str:
    return f"{prefix}_{serial:06d}"


@st.composite
def _vina_manifests(draw: st.DrawFn) -> VinaResultContextManifest:
    execution_serial = draw(_SERIAL)
    result_serial = draw(_SERIAL)
    pose_start = draw(st.integers(min_value=1, max_value=999_996))
    pose_count = draw(st.integers(min_value=1, max_value=4))
    frame_serial = draw(_SERIAL)
    atomic_numbers = draw(_ATOMIC_NUMBERS)
    include_auxiliary = draw(st.booleans())
    include_flex = draw(st.booleans())
    description = draw(st.one_of(st.none(), _SAFE_TEXT))

    artifacts = [
        InputArtifactDigest(role="receptor", sha256=draw(_SHA256)),
        InputArtifactDigest(role="ligand", sha256=draw(_SHA256)),
    ]
    if include_flex:
        artifacts.append(InputArtifactDigest(role="flex", sha256=draw(_SHA256)))
    input_artifacts = tuple(draw(st.permutations(tuple(artifacts))))

    compound_references = tuple(
        VinaCompoundAtomReference(
            pdbqt_serial=index,
            local_atom_index=index,
            atomic_number=atomic_number,
        )
        for index, atomic_number in enumerate(atomic_numbers, start=1)
    )
    references = (
        (
            *compound_references,
            VinaAuxiliaryAtomReference(
                pdbqt_serial=len(compound_references) + 1,
            ),
        )
        if include_auxiliary
        else compound_references
    )

    return VinaResultContextManifest(
        schema_version=1,
        execution_id=_serial_id("DEXEC", execution_serial),
        compound_id=draw(_SAFE_TEXT),
        receptor_state_id=draw(_SAFE_TEXT),
        input_artifacts=input_artifacts,
        result_id=_serial_id("DRESULT", result_serial),
        pose_id_pool=tuple(
            _serial_id("POSE", pose_start + offset) for offset in range(pose_count)
        ),
        coordinate_frame=CoordinateFrameIdentity(
            frame_id=_serial_id("CFRAME", frame_serial),
            description=description,
        ),
        ligand_atom_map=VinaLigandAtomMap(references=references),
        mapping_provenance=VinaLigandMappingProvenance(
            producer=draw(_SAFE_TEXT),
            producer_version=draw(st.one_of(st.none(), _SAFE_TEXT)),
            method=draw(_SAFE_TEXT),
            source_sha256=draw(_SHA256),
        ),
    )


@st.composite
def _autodock4_manifests(draw: st.DrawFn) -> AutoDock4ResultContextManifest:
    execution_serial = draw(_SERIAL)
    result_serial = draw(_SERIAL)
    pose_start = draw(st.integers(min_value=1, max_value=999_996))
    pose_count = draw(st.integers(min_value=1, max_value=4))
    frame_serial = draw(_SERIAL)
    atomic_numbers = draw(_ATOMIC_NUMBERS)
    include_auxiliary = draw(st.booleans())
    affinity_count = draw(st.integers(min_value=1, max_value=3))
    description = draw(st.one_of(st.none(), _SAFE_TEXT))

    roles = (
        "ligand",
        "grid_field",
        "electrostatic_map",
        "desolvation_map",
        "docking_parameter_file",
        *(
            f"affinity_map:{atom_type}"
            for atom_type in ("C", "OA", "N")[:affinity_count]
        ),
    )
    artifacts = tuple(
        InputArtifactDigest(role=role, sha256=draw(_SHA256)) for role in roles
    )
    input_artifacts = tuple(draw(st.permutations(artifacts)))

    compound_references = tuple(
        AutoDock4CompoundAtomReference(
            dlg_serial=index,
            local_atom_index=index,
            atomic_number=atomic_number,
        )
        for index, atomic_number in enumerate(atomic_numbers, start=1)
    )
    references = (
        (
            *compound_references,
            AutoDock4AuxiliaryAtomReference(
                dlg_serial=len(compound_references) + 1,
            ),
        )
        if include_auxiliary
        else compound_references
    )

    return AutoDock4ResultContextManifest(
        schema_version=1,
        execution_id=_serial_id("DEXEC", execution_serial),
        compound_id=draw(_SAFE_TEXT),
        receptor_state_id=draw(_SAFE_TEXT),
        input_artifacts=input_artifacts,
        result_id=_serial_id("DRESULT", result_serial),
        pose_id_pool=tuple(
            _serial_id("POSE", pose_start + offset) for offset in range(pose_count)
        ),
        coordinate_frame=CoordinateFrameIdentity(
            frame_id=_serial_id("CFRAME", frame_serial),
            description=description,
        ),
        ligand_atom_map=AutoDock4LigandAtomMap(references=references),
        mapping_provenance=AutoDock4LigandMappingProvenance(
            producer=draw(_SAFE_TEXT),
            producer_version=draw(st.one_of(st.none(), _SAFE_TEXT)),
            method=draw(_SAFE_TEXT),
            source_sha256=draw(_SHA256),
        ),
    )


@given(manifest=_vina_manifests())
def test_generated_vina_context_round_trip_preserves_semantics_and_text(
    manifest: VinaResultContextManifest,
) -> None:
    rendered = render_vina_result_context_manifest(manifest)

    reparsed = parse_vina_result_context_manifest(rendered)

    assert reparsed == manifest
    assert render_vina_result_context_manifest(reparsed) == rendered


@given(manifest=_autodock4_manifests())
def test_generated_autodock4_context_round_trip_preserves_semantics_and_text(
    manifest: AutoDock4ResultContextManifest,
) -> None:
    rendered = render_autodock4_result_context_manifest(manifest)

    reparsed = parse_autodock4_result_context_manifest(rendered)

    assert reparsed == manifest
    assert render_autodock4_result_context_manifest(reparsed) == rendered
