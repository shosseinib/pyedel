"""Unit tests for docking-pose semantic contracts."""

from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    CoordinateLengthUnit,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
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


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="example ligand",
    )


def _construct() -> ConstructIdentity:
    return ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )


def _receptor_state(
    *,
    receptor_state_id: str = "RSTATE_000001",
) -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id=receptor_state_id,
        construct=_construct(),
        structure_reference=StructureReference(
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
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _frame(
    *,
    frame_id: str = "CFRAME_000001",
) -> CoordinateFrameIdentity:
    return CoordinateFrameIdentity(
        frame_id=frame_id,
        description="shared aligned receptor frame",
    )


def _atoms() -> tuple[PoseAtomCoordinate, ...]:
    return (
        PoseAtomCoordinate(
            local_atom_index=1,
            atomic_number=6,
            x=1.25,
            y=-2.5,
            z=0.0,
        ),
        PoseAtomCoordinate(
            local_atom_index=2,
            atomic_number=8,
            x=2.0,
            y=-1.0,
            z=0.5,
        ),
    )


def _geometry() -> PoseGeometry:
    return PoseGeometry(
        coordinate_frame=_frame(),
        atoms=_atoms(),
        length_unit=CoordinateLengthUnit.ANGSTROM,
    )


def _pose(
    *,
    pose_id: str = "POSE_000001",
    receptor_state: ReceptorStateIdentity | None = None,
    geometry: PoseGeometry | None = None,
) -> PoseIdentity:
    return PoseIdentity(
        pose_id=pose_id,
        compound=_compound(),
        receptor_state=(
            _receptor_state() if receptor_state is None else receptor_state
        ),
        geometry=(_geometry() if geometry is None else geometry),
    )


def test_coordinate_frame_accepts_internal_identity() -> None:
    frame = _frame()

    assert frame.frame_id == "CFRAME_000001"
    assert frame.description == "shared aligned receptor frame"


@pytest.mark.parametrize(
    "frame_id",
    [
        "CFRAME_000000",
        "CFRAME_00001",
        "cframe_000001",
        "FRAME_000001",
        "CFRAME_000001 ",
    ],
)
def test_coordinate_frame_rejects_invalid_internal_id(
    frame_id: str,
) -> None:
    with pytest.raises(ValueError):
        CoordinateFrameIdentity(
            frame_id=frame_id,
        )


@pytest.mark.parametrize(
    "description",
    ["", " aligned", "aligned "],
)
def test_coordinate_frame_rejects_invalid_description(
    description: str,
) -> None:
    with pytest.raises(ValueError):
        CoordinateFrameIdentity(
            frame_id="CFRAME_000001",
            description=description,
        )


def test_coordinate_frame_equality_depends_only_on_internal_id() -> None:
    first = CoordinateFrameIdentity(
        frame_id="CFRAME_000002",
        description="native frame",
    )
    second = CoordinateFrameIdentity(
        frame_id="CFRAME_000002",
        description="aligned frame",
    )

    assert first == second
    assert hash(first) == hash(second)


def test_coordinate_frame_is_immutable() -> None:
    frame = _frame()

    with pytest.raises(FrozenInstanceError):
        setattr(frame, "description", "changed")


def test_pose_atom_accepts_standard_and_unusual_elements() -> None:
    carbon = PoseAtomCoordinate(
        local_atom_index=1,
        atomic_number=6,
        x=0.0,
        y=0.0,
        z=0.0,
    )
    selenium = PoseAtomCoordinate(
        local_atom_index=2,
        atomic_number=34,
        x=1.0,
        y=1.0,
        z=1.0,
    )

    assert carbon.atomic_number == 6
    assert selenium.atomic_number == 34


@pytest.mark.parametrize(
    "local_atom_index",
    [0, -1, cast(int, True)],
)
def test_pose_atom_rejects_invalid_local_atom_index(
    local_atom_index: int,
) -> None:
    with pytest.raises(ValueError):
        PoseAtomCoordinate(
            local_atom_index=local_atom_index,
            atomic_number=6,
            x=0.0,
            y=0.0,
            z=0.0,
        )


@pytest.mark.parametrize(
    "atomic_number",
    [0, -1, 119, cast(int, True)],
)
def test_pose_atom_rejects_invalid_atomic_number(
    atomic_number: int,
) -> None:
    with pytest.raises(ValueError):
        PoseAtomCoordinate(
            local_atom_index=1,
            atomic_number=atomic_number,
            x=0.0,
            y=0.0,
            z=0.0,
        )


@pytest.mark.parametrize(
    ("x", "y", "z"),
    [
        (float("nan"), 0.0, 0.0),
        (float("inf"), 0.0, 0.0),
        (0.0, float("-inf"), 0.0),
        (
            cast(float, "0.0"),
            0.0,
            0.0,
        ),
        (
            cast(float, True),
            0.0,
            0.0,
        ),
    ],
)
def test_pose_atom_rejects_nonfinite_or_nonnumeric_coordinates(
    x: float,
    y: float,
    z: float,
) -> None:
    with pytest.raises(ValueError):
        PoseAtomCoordinate(
            local_atom_index=1,
            atomic_number=6,
            x=x,
            y=y,
            z=z,
        )


def test_pose_geometry_accepts_explicit_angstrom_frame() -> None:
    geometry = _geometry()

    assert geometry.coordinate_frame == _frame()
    assert geometry.length_unit is CoordinateLengthUnit.ANGSTROM
    assert geometry.atoms == _atoms()


def test_pose_geometry_accepts_nonconsecutive_local_indices() -> None:
    geometry = PoseGeometry(
        coordinate_frame=_frame(),
        atoms=(
            PoseAtomCoordinate(
                local_atom_index=2,
                atomic_number=6,
                x=0.0,
                y=0.0,
                z=0.0,
            ),
            PoseAtomCoordinate(
                local_atom_index=7,
                atomic_number=8,
                x=1.0,
                y=0.0,
                z=0.0,
            ),
        ),
    )

    assert tuple(atom.local_atom_index for atom in geometry.atoms) == (2, 7)


def test_pose_geometry_requires_coordinate_frame() -> None:
    with pytest.raises(ValueError):
        PoseGeometry(
            coordinate_frame=cast(
                CoordinateFrameIdentity,
                "CFRAME_000001",
            ),
            atoms=_atoms(),
        )


def test_pose_geometry_requires_atom_tuple() -> None:
    with pytest.raises(ValueError):
        PoseGeometry(
            coordinate_frame=_frame(),
            atoms=cast(
                tuple[PoseAtomCoordinate, ...],
                list(_atoms()),
            ),
        )


def test_pose_geometry_requires_at_least_one_atom() -> None:
    with pytest.raises(ValueError):
        PoseGeometry(
            coordinate_frame=_frame(),
            atoms=(),
        )


def test_pose_geometry_rejects_invalid_atom_item() -> None:
    with pytest.raises(ValueError):
        PoseGeometry(
            coordinate_frame=_frame(),
            atoms=cast(
                tuple[PoseAtomCoordinate, ...],
                ("atom",),
            ),
        )


def test_pose_geometry_rejects_duplicate_local_atom_indices() -> None:
    with pytest.raises(ValueError):
        PoseGeometry(
            coordinate_frame=_frame(),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=0.0,
                    y=0.0,
                    z=0.0,
                ),
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=8,
                    x=1.0,
                    y=0.0,
                    z=0.0,
                ),
            ),
        )


def test_pose_geometry_rejects_unordered_local_atom_indices() -> None:
    with pytest.raises(ValueError):
        PoseGeometry(
            coordinate_frame=_frame(),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=2,
                    atomic_number=8,
                    x=1.0,
                    y=0.0,
                    z=0.0,
                ),
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=0.0,
                    y=0.0,
                    z=0.0,
                ),
            ),
        )


def test_pose_geometry_rejects_raw_unit_string() -> None:
    with pytest.raises(ValueError):
        PoseGeometry(
            coordinate_frame=_frame(),
            atoms=_atoms(),
            length_unit=cast(
                CoordinateLengthUnit,
                "angstrom",
            ),
        )


def test_pose_identity_links_compound_receptor_and_geometry() -> None:
    pose = _pose()

    assert pose.pose_id == "POSE_000001"
    assert pose.compound == _compound()
    assert pose.receptor_state == _receptor_state()
    assert pose.geometry == _geometry()


@pytest.mark.parametrize(
    "pose_id",
    [
        "POSE_000000",
        "POSE_00001",
        "pose_000001",
        "RSTATE_000001",
        "POSE_000001 ",
    ],
)
def test_pose_identity_rejects_invalid_internal_id(
    pose_id: str,
) -> None:
    with pytest.raises(ValueError):
        _pose(pose_id=pose_id)


def test_pose_identity_rejects_noncompound_reference() -> None:
    with pytest.raises(ValueError):
        PoseIdentity(
            pose_id="POSE_000001",
            compound=cast(
                CompoundIdentity,
                "CMPD_000001",
            ),
            receptor_state=_receptor_state(),
            geometry=_geometry(),
        )


def test_pose_identity_rejects_nonreceptor_reference() -> None:
    with pytest.raises(ValueError):
        PoseIdentity(
            pose_id="POSE_000001",
            compound=_compound(),
            receptor_state=cast(
                ReceptorStateIdentity,
                "RSTATE_000001",
            ),
            geometry=_geometry(),
        )


def test_pose_identity_rejects_nongeometry_reference() -> None:
    with pytest.raises(ValueError):
        PoseIdentity(
            pose_id="POSE_000001",
            compound=_compound(),
            receptor_state=_receptor_state(),
            geometry=cast(
                PoseGeometry,
                "geometry",
            ),
        )


def test_pose_identity_equality_depends_only_on_internal_id() -> None:
    first = PoseIdentity(
        pose_id="POSE_000002",
        compound=_compound(),
        receptor_state=_receptor_state(
            receptor_state_id="RSTATE_000001",
        ),
        geometry=_geometry(),
    )
    second = PoseIdentity(
        pose_id="POSE_000002",
        compound=CompoundIdentity(
            compound_id="CMPD_000002",
            preferred_name="other ligand",
        ),
        receptor_state=_receptor_state(
            receptor_state_id="RSTATE_000002",
        ),
        geometry=PoseGeometry(
            coordinate_frame=_frame(
                frame_id="CFRAME_000002",
            ),
            atoms=_atoms(),
        ),
    )

    assert first == second
    assert hash(first) == hash(second)


def test_pose_identity_is_immutable() -> None:
    pose = _pose()

    with pytest.raises(FrozenInstanceError):
        setattr(pose, "geometry", _geometry())


def test_pose_identity_contains_only_current_scope_fields() -> None:
    assert {item.name for item in fields(PoseIdentity)} == {
        "pose_id",
        "compound",
        "receptor_state",
        "geometry",
    }


def test_pose_geometry_contains_only_geometry_scope_fields() -> None:
    assert {item.name for item in fields(PoseGeometry)} == {
        "coordinate_frame",
        "atoms",
        "length_unit",
    }
