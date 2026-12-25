"""Tests for descriptive ATP-pocket and polar-contact interpretation."""

from tools.testing import approx

from pyedel.docking import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    ReceptorAtom,
    assess_polar_contacts,
    assign_donor_hydrogens,
    contact_pairs,
    region_comparison,
    residues_within,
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


def _atom(
    *,
    element: str = "C",
    atom_name: str = "CA",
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
        atom_name=atom_name,
        x=x,
        y=y,
        z=z,
    )


def test_contact_pairs_returns_sorted_heavy_pairs_only() -> None:
    pose = _geometry(((1, 6, 0.0, 0.0, 0.0), (2, 1, 3.0, 0.0, 0.0)))
    receptor = (
        _atom(x=3.0, atom_name="CA"),
        _atom(element="O", atom_name="O", x=2.0),
        _atom(element="H", atom_name="H", x=0.5),
    )

    pairs = contact_pairs(pose, receptor, cutoff=4.0)

    assert [(pair.ligand_local_index, pair.receptor_atom_name) for pair in pairs] == [
        (1, "O"),
        (1, "CA"),
    ]
    assert pairs[0].distance == approx(2.0)


def test_residues_within_uses_heavy_atoms_and_residue_keys() -> None:
    receptor = (
        _atom(x=0.0, residue_number=83),
        _atom(x=10.0, residue_number=145, residue_name="ASP"),
        _atom(element="H", atom_name="H", x=0.0, residue_number=84),
    )
    residues = residues_within(receptor, ((1.0, 0.0, 0.0),), cutoff=4.0)
    assert residues == frozenset({("A", "LEU", 83)})


def test_region_comparison_measures_coverage_and_centroid() -> None:
    pose = _geometry(((1, 6, 0.0, 0.0, 0.0), (2, 6, 2.0, 0.0, 0.0)))
    reference = ((0.5, 0.0, 0.0), (1.5, 0.0, 0.0), (10.0, 0.0, 0.0))

    report = region_comparison(pose, reference, cutoff=4.0)

    assert report.ligand_atom_coverage == approx(1.0)
    assert report.reference_atom_coverage == approx(2 / 3)
    assert report.centroid_distance == approx(3.0)
    assert report.max_ligand_distance == approx(0.5)


def test_assign_donor_hydrogens_uses_nearest_polar_atom() -> None:
    receptor = (
        _atom(element="N", atom_name="N", x=0.0),
        _atom(element="H", atom_name="H", x=1.0),
        _atom(element="H", atom_name="H2", x=20.0),
    )
    assignment = assign_donor_hydrogens(receptor, max_bond=1.3)
    assert assignment == {("A", 83, "N"): (1.0, 0.0, 0.0)}


def test_polar_contact_ligand_donor_is_plausible() -> None:
    pose = _geometry(((1, 7, 0.0, 0.0, 0.0), (2, 1, 1.0, 0.0, 0.0)))
    receptor = (_atom(element="O", atom_name="OD1", x=2.8),)

    contacts = assess_polar_contacts(
        pose,
        receptor,
        ligand_donors=frozenset({1}),
        ligand_acceptors=frozenset(),
        ligand_hydrogens={1: (2,)},
    )

    assert len(contacts) == 1
    assert contacts[0].classification == "GEOMETRICALLY_PLAUSIBLE"
    assert contacts[0].donor_side == "ligand"
    assert contacts[0].hydrogen_source == "ligand_pose"
    assert contacts[0].donor_angle == approx(180.0, abs=1.0)


def test_polar_contact_bad_orientation_is_unfavorable() -> None:
    pose = _geometry(((1, 7, 0.0, 0.0, 0.0), (2, 1, -1.0, 0.0, 0.0)))
    receptor = (_atom(element="O", atom_name="OD1", x=2.8),)

    contacts = assess_polar_contacts(
        pose,
        receptor,
        ligand_donors=frozenset({1}),
        ligand_acceptors=frozenset(),
        ligand_hydrogens={1: (2,)},
    )

    assert contacts[0].classification == "ORIENTATION_UNFAVORABLE"


def test_polar_contact_without_donor_is_unassessable() -> None:
    pose = _geometry(((1, 7, 0.0, 0.0, 0.0),))
    receptor = (_atom(element="O", atom_name="OD1", x=3.0),)

    contacts = assess_polar_contacts(
        pose,
        receptor,
        ligand_donors=frozenset(),
        ligand_acceptors=frozenset({1}),
        ligand_hydrogens={},
    )

    assert contacts[0].classification == "DISTANCE_COMPATIBLE_ORIENTATION_UNASSESSABLE"
    assert contacts[0].donor_side is None


def test_receptor_donor_contact_records_model_hydrogen() -> None:
    pose = _geometry(((1, 8, 2.8, 0.0, 0.0),))
    receptor = (
        _atom(
            element="N", atom_name="NZ", x=0.0, residue_name="LYS", residue_number=33
        ),
        _atom(
            element="H", atom_name="HZ1", x=1.0, residue_name="LYS", residue_number=33
        ),
    )

    contacts = assess_polar_contacts(
        pose,
        receptor,
        ligand_donors=frozenset(),
        ligand_acceptors=frozenset({1}),
        ligand_hydrogens={},
    )

    assert contacts[0].classification == "GEOMETRICALLY_PLAUSIBLE"
    assert contacts[0].donor_side == "receptor"
    assert contacts[0].hydrogen_source == "receptor_model"
    assert contacts[0].protonation_uncertain is False


def test_polar_contact_marks_protonation_uncertainty() -> None:
    pose = _geometry(((1, 7, 0.0, 0.0, 0.0), (2, 1, 1.0, 0.0, 0.0)))
    receptor = (
        _atom(
            element="O",
            atom_name="OG1",
            x=2.8,
            residue_name="TPO",
            residue_number=160,
        ),
    )

    contacts = assess_polar_contacts(
        pose,
        receptor,
        ligand_donors=frozenset({1}),
        ligand_acceptors=frozenset(),
        ligand_hydrogens={1: (2,)},
        protonation_uncertain_ligand=frozenset({1}),
    )

    assert contacts[0].protonation_uncertain is True
