"""Tests for deterministic pose-quality geometry screening."""

from pathlib import Path

import pytest

from tools.testing import approx

from pyedel.docking import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    ReceptorAtom,
    bond_length_deviations,
    mode_spread,
    pose_localization,
    read_receptor_pdbqt_atoms,
    receptor_contacts,
    signed_tetrahedral_volume,
)


_FRAME = CoordinateFrameIdentity(frame_id="CFRAME_000001")


def _geometry(atoms: tuple[tuple[int, int, float, float, float], ...]) -> PoseGeometry:
    return PoseGeometry(
        coordinate_frame=_FRAME,
        atoms=tuple(
            PoseAtomCoordinate(
                local_atom_index=index,
                atomic_number=number,
                x=x,
                y=y,
                z=z,
            )
            for index, number, x, y, z in atoms
        ),
    )


def _receptor_atom(
    *,
    element: str = "C",
    residue_name: str = "LEU",
    residue_number: int = 83,
    x: float = 0.0,
    y: float = 0.0,
    z: float = 0.0,
) -> ReceptorAtom:
    return ReceptorAtom(
        element=element,
        residue_name=residue_name,
        chain_id="A",
        residue_number=residue_number,
        x=x,
        y=y,
        z=z,
    )


def _atom_line(
    *,
    serial: int,
    name: str,
    residue: str,
    number: int,
    x: float,
    y: float,
    z: float,
    atom_type: str,
) -> str:
    line = (
        f"ATOM  {serial:5d} {name:<4s}{residue:>4s} A{number:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00    -0.100 {atom_type}"
    )
    return line


def test_read_receptor_pdbqt_atoms_skips_hydrogen_and_maps_types(
    tmp_path: Path,
) -> None:
    path = tmp_path / "receptor.pdbqt"
    path.write_text(
        "\n".join(
            (
                _atom_line(
                    serial=1,
                    name="N",
                    residue="LEU",
                    number=83,
                    x=1.0,
                    y=2.0,
                    z=3.0,
                    atom_type="N",
                ),
                _atom_line(
                    serial=2,
                    name="CA",
                    residue="LEU",
                    number=83,
                    x=4.0,
                    y=5.0,
                    z=6.0,
                    atom_type="C",
                ),
                _atom_line(
                    serial=3,
                    name="H",
                    residue="LEU",
                    number=83,
                    x=7.0,
                    y=8.0,
                    z=9.0,
                    atom_type="HD",
                ),
                "TER",
            )
        ),
        encoding="utf-8",
    )

    atoms = read_receptor_pdbqt_atoms(path)

    assert [(atom.element, atom.residue_number) for atom in atoms] == [
        ("N", 83),
        ("C", 83),
    ]
    assert atoms[0].x == approx(1.0)


def test_receptor_contacts_reports_clash_contact_and_residue() -> None:
    pose = _geometry(((1, 6, 3.0, 0.0, 0.0),))
    receptor = (_receptor_atom(x=0.0), _receptor_atom(x=6.0, y=5.0))

    report = receptor_contacts(
        pose,
        receptor,
        clash_overlap=0.4,
        contact_cutoff=4.0,
    )

    assert report.min_distance == approx(3.0)
    assert report.clash_pair_count == 0
    assert report.contact_pair_count == 1
    assert report.contact_residues[0].residue_name == "LEU"
    assert report.contact_residues[0].pair_count == 1


def test_receptor_contacts_detects_severe_overlap() -> None:
    pose = _geometry(((1, 6, 2.50, 0.0, 0.0),))
    receptor = (_receptor_atom(x=0.0),)

    report = receptor_contacts(pose, receptor, clash_overlap=0.4)

    # C-C Bondi sums to 3.40 A, so a 2.50 A separation overlaps by 0.90 A.
    assert report.clash_pair_count == 1
    assert report.worst_clashes[0].overlap == approx(0.90)
    assert report.worst_clashes[0].ligand_local_index == 1


def test_receptor_contacts_uses_radii_and_fails_closed() -> None:
    pose = _geometry(((1, 6, 3.0, 0.0, 0.0),))
    oxygen = (_receptor_atom(element="O", x=0.0),)

    # C-O sums to 3.22 A, so a 3.00 A separation is a 0.22 A overlap.
    report = receptor_contacts(pose, oxygen, clash_overlap=0.2)
    assert report.clash_pair_count == 1


def test_pose_localization_inside_and_outside() -> None:
    inside = _geometry(((1, 6, 0.0, 0.0, 0.0), (2, 6, 2.0, 2.0, 2.0)))
    report = pose_localization(inside, center=(1.0, 1.0, 1.0), size=(4.0, 4.0, 4.0))
    assert report.centroid_inside is True
    assert report.inside_fraction == approx(1.0)
    assert report.max_outside == approx(0.0)

    outside = _geometry(((1, 6, 10.0, 0.0, 0.0),))
    report = pose_localization(outside, center=(0.0, 0.0, 0.0), size=(4.0, 4.0, 4.0))
    assert report.centroid_inside is False
    assert report.inside_fraction == approx(0.0)
    assert report.max_outside == approx(8.0)


def test_bond_length_deviations_pass_and_fail_closed() -> None:
    reference = {
        1: (0.0, 0.0, 0.0),
        2: (1.5, 0.0, 0.0),
    }
    same = _geometry(((1, 6, 0.0, 0.0, 0.0), (2, 6, 1.5, 0.0, 0.0)))
    report = bond_length_deviations(
        same,
        bonds=((1, 2),),
        reference=reference,
        tolerance=0.05,
    )
    assert report.max_deviation == approx(0.0)
    assert report.violations == ()

    stretched = _geometry(((1, 6, 0.0, 0.0, 0.0), (2, 6, 1.7, 0.0, 0.0)))
    report = bond_length_deviations(
        stretched,
        bonds=((1, 2),),
        reference=reference,
        tolerance=0.05,
    )
    assert report.max_deviation == approx(0.2)
    assert len(report.violations) == 1

    missing = _geometry(((1, 6, 0.0, 0.0, 0.0),))
    with pytest.raises(ValueError, match="unassessable"):
        bond_length_deviations(missing, bonds=((1, 2),), reference=reference)


def test_mode_spread_detects_translation_and_requires_matching_atoms() -> None:
    first = _geometry(((1, 6, 0.0, 0.0, 0.0), (2, 6, 1.0, 0.0, 0.0)))
    second = _geometry(((1, 6, 1.0, 0.0, 0.0), (2, 6, 2.0, 0.0, 0.0)))

    spread = mode_spread((first, second))

    assert spread.mode_count == 2
    assert spread.pair_count == 1
    assert spread.max_rmsd == approx(1.0)
    assert spread.max_centroid_distance == approx(1.0)

    with pytest.raises(ValueError, match="same heavy-atom"):
        mode_spread((first, _geometry(((1, 6, 0.0, 0.0, 0.0),))))


def test_signed_tetrahedral_volume_flips_on_mirror() -> None:
    center = (0.0, 0.0, 0.0)
    first = (1.0, 0.0, 0.0)
    second = (0.0, 1.0, 0.0)
    third = (0.0, 0.0, 1.0)

    original = signed_tetrahedral_volume(center, first, second, third)
    mirrored = signed_tetrahedral_volume(center, first, second, (0.0, 0.0, -1.0))

    assert original > 0
    assert mirrored < 0
    assert original == approx(-mirrored)


def test_receptor_contacts_rejects_empty_receptor() -> None:
    pose = _geometry(((1, 6, 0.0, 0.0, 0.0),))
    with pytest.raises(ValueError, match="receptor_atoms"):
        receptor_contacts(pose, ())


def test_pairwise_pose_rmsd_identity_and_symmetry_mapping() -> None:
    from pyedel.docking import pairwise_pose_rmsd, pose_centroid

    first = _geometry(((1, 6, 0.0, 0.0, 0.0), (2, 6, 1.0, 0.0, 0.0)))
    second = _geometry(((1, 6, 1.0, 0.0, 0.0), (2, 6, 0.0, 0.0, 0.0)))

    assert pairwise_pose_rmsd(first, second) == approx(1.0)
    assert pairwise_pose_rmsd(
        first, second, mappings=({1: 1, 2: 2}, {1: 2, 2: 1})
    ) == approx(0.0)
    assert pose_centroid(first) == approx((0.5, 0.0, 0.0))

    with pytest.raises(ValueError, match="cover every heavy atom"):
        pairwise_pose_rmsd(first, second, mappings=({1: 1},))

    other = _geometry(((1, 7, 0.0, 0.0, 0.0), (2, 6, 1.0, 0.0, 0.0)))
    with pytest.raises(ValueError, match="preserve the element"):
        pairwise_pose_rmsd(first, other, mappings=({1: 1, 2: 2},))
