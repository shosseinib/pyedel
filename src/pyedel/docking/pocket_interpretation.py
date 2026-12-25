"""Descriptive ATP-pocket and polar-contact interpretation for docked poses.

The functions measure positions, residue contacts and donor/acceptor geometry.
They do not establish binding, affinity or mechanism, and a geometrically
plausible hydrogen bond is not a confirmed hydrogen bond.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from pyedel.docking.poses import PoseGeometry
from pyedel.docking.pose_quality import ReceptorAtom


__all__ = [
    "ContactPair",
    "PolarContact",
    "RegionComparison",
    "assess_polar_contacts",
    "assign_donor_hydrogens",
    "contact_pairs",
    "region_comparison",
    "residues_within",
]


_POLAR_ELEMENTS = frozenset({"N", "O"})


@dataclass(frozen=True, slots=True, kw_only=True)
class ContactPair:
    """One ligand-receptor heavy-atom pair within a contact cutoff."""

    ligand_local_index: int
    ligand_element: str
    receptor_atom_name: str
    receptor_element: str
    receptor_residue_name: str
    receptor_residue_number: int
    distance: float

    def __post_init__(self) -> None:
        if self.ligand_local_index <= 0:
            raise ValueError("ligand_local_index must be positive.")
        if not math.isfinite(self.distance) or self.distance < 0:
            raise ValueError("distance must be finite and non-negative.")


def contact_pairs(
    geometry: PoseGeometry,
    receptor_atoms: tuple[ReceptorAtom, ...],
    *,
    cutoff: float = 4.0,
) -> tuple[ContactPair, ...]:
    """Return every ligand-receptor heavy-atom pair within ``cutoff``."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive.")
    heavy_receptor = tuple(atom for atom in receptor_atoms if atom.element != "H")
    if not heavy_receptor:
        raise ValueError("receptor_atoms must contain heavy atoms.")
    ligand = tuple(atom for atom in geometry.atoms if atom.atomic_number > 1)
    if not ligand:
        raise ValueError("pose geometry contains no heavy atoms.")

    ligand_xyz = np.array([(a.x, a.y, a.z) for a in ligand], dtype=float)
    receptor_xyz = np.array([(a.x, a.y, a.z) for a in heavy_receptor], dtype=float)
    distances = np.linalg.norm(
        ligand_xyz[:, None, :] - receptor_xyz[None, :, :], axis=2
    )
    rows, columns = np.nonzero(distances <= cutoff)
    order = np.argsort(distances[rows, columns])
    return tuple(
        ContactPair(
            ligand_local_index=ligand[int(rows[position])].local_atom_index,
            ligand_element=_symbol(ligand[int(rows[position])].atomic_number),
            receptor_atom_name=heavy_receptor[int(columns[position])].atom_name,
            receptor_element=heavy_receptor[int(columns[position])].element,
            receptor_residue_name=heavy_receptor[int(columns[position])].residue_name,
            receptor_residue_number=heavy_receptor[
                int(columns[position])
            ].residue_number,
            distance=float(distances[rows[position], columns[position]]),
        )
        for position in order
    )


def residues_within(
    receptor_atoms: tuple[ReceptorAtom, ...],
    points: tuple[tuple[float, float, float], ...],
    *,
    cutoff: float,
) -> frozenset[tuple[str, str, int]]:
    """Return receptor residues with any heavy atom within ``cutoff`` of a point."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive.")
    if not points:
        raise ValueError("points must not be empty.")
    reference = np.array(points, dtype=float)
    residues: set[tuple[str, str, int]] = set()
    for atom in receptor_atoms:
        if atom.element == "H":
            continue
        distance = float(
            np.linalg.norm(reference - np.array((atom.x, atom.y, atom.z)), axis=1).min()
        )
        if distance <= cutoff:
            residues.add((atom.chain_id, atom.residue_name, atom.residue_number))
    return frozenset(residues)


@dataclass(frozen=True, slots=True, kw_only=True)
class RegionComparison:
    """Geometric comparison of one pose with a reference ligand region."""

    ligand_centroid: tuple[float, float, float]
    reference_centroid: tuple[float, float, float]
    centroid_distance: float
    ligand_atom_coverage: float
    reference_atom_coverage: float
    max_ligand_distance: float

    def __post_init__(self) -> None:
        for value in (self.ligand_atom_coverage, self.reference_atom_coverage):
            if not 0.0 <= value <= 1.0:
                raise ValueError("coverage values must be within [0, 1].")
        for value in (self.centroid_distance, self.max_ligand_distance):
            if not math.isfinite(value) or value < 0:
                raise ValueError("distances must be finite and non-negative.")


def region_comparison(
    geometry: PoseGeometry,
    reference_points: tuple[tuple[float, float, float], ...],
    *,
    cutoff: float = 4.0,
) -> RegionComparison:
    """Compare a pose with the heavy-atom region of a reference ligand."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive.")
    if not reference_points:
        raise ValueError("reference_points must not be empty.")
    ligand = tuple(atom for atom in geometry.atoms if atom.atomic_number > 1)
    if not ligand:
        raise ValueError("pose geometry contains no heavy atoms.")

    ligand_xyz = np.array([(a.x, a.y, a.z) for a in ligand], dtype=float)
    reference = np.array(reference_points, dtype=float)
    distances = np.linalg.norm(ligand_xyz[:, None, :] - reference[None, :, :], axis=2)
    nearest = distances.min(axis=1)
    lx, ly, lz = (float(value) for value in ligand_xyz.mean(axis=0))
    rx, ry, rz = (float(value) for value in reference.mean(axis=0))
    return RegionComparison(
        ligand_centroid=(lx, ly, lz),
        reference_centroid=(rx, ry, rz),
        centroid_distance=float(
            np.linalg.norm(ligand_xyz.mean(axis=0) - reference.mean(axis=0))
        ),
        ligand_atom_coverage=float((nearest <= cutoff).mean()),
        reference_atom_coverage=float((distances.min(axis=0) <= cutoff).mean()),
        max_ligand_distance=float(nearest.max()),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class PolarContact:
    """One N/O pair assessed for donor-acceptor geometry."""

    ligand_local_index: int
    ligand_element: str
    receptor_atom_name: str
    receptor_element: str
    receptor_residue_name: str
    receptor_residue_number: int
    distance: float
    donor_side: str | None
    hydrogen_source: str | None
    hydrogen_acceptor_distance: float | None
    donor_angle: float | None
    classification: str
    protonation_uncertain: bool

    def __post_init__(self) -> None:
        if self.classification not in {
            "GEOMETRICALLY_PLAUSIBLE",
            "ORIENTATION_UNFAVORABLE",
            "DISTANCE_COMPATIBLE_ORIENTATION_UNASSESSABLE",
        }:
            raise ValueError("unsupported polar classification.")
        if self.donor_side not in {None, "ligand", "receptor"}:
            raise ValueError("donor_side must be None, 'ligand' or 'receptor'.")
        if not math.isfinite(self.distance) or self.distance < 0:
            raise ValueError("distance must be finite and non-negative.")


def assign_donor_hydrogens(
    receptor_atoms: tuple[ReceptorAtom, ...],
    *,
    max_bond: float = 1.3,
) -> dict[tuple[str, int, str], tuple[float, float, float]]:
    """Assign each receptor hydrogen to its nearest N/O heavy atom.

    This is a geometric assignment. Receptor hydrogens are model-derived by
    the preparation backend and are not experimental observations.
    """
    if max_bond <= 0:
        raise ValueError("max_bond must be positive.")
    heavy = tuple(atom for atom in receptor_atoms if atom.element in _POLAR_ELEMENTS)
    hydrogens = tuple(atom for atom in receptor_atoms if atom.element == "H")
    assignment: dict[tuple[str, int, str], tuple[float, float, float]] = {}
    for hydrogen in hydrogens:
        best: tuple[float, ReceptorAtom] | None = None
        for atom in heavy:
            distance = math.dist(
                (hydrogen.x, hydrogen.y, hydrogen.z),
                (atom.x, atom.y, atom.z),
            )
            if best is None or distance < best[0]:
                best = (distance, atom)
        if best is not None and best[0] <= max_bond:
            key = (best[1].chain_id, best[1].residue_number, best[1].atom_name)
            assignment.setdefault(key, (hydrogen.x, hydrogen.y, hydrogen.z))
    return assignment


def _symbol(atomic_number: int) -> str:
    values = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F", 15: "P", 16: "S", 17: "Cl"}
    try:
        return values[atomic_number]
    except KeyError as error:
        raise ValueError(f"unsupported ligand atomic number {atomic_number}") from error


def _angle(at_hydrogen: np.ndarray, donor: np.ndarray, acceptor: np.ndarray) -> float:
    first = donor - at_hydrogen
    second = acceptor - at_hydrogen
    denominator = float(np.linalg.norm(first) * np.linalg.norm(second))
    if denominator == 0.0:
        return 0.0
    cosine = float(np.dot(first, second) / denominator)
    return math.degrees(math.acos(max(-1.0, min(1.0, cosine))))


def assess_polar_contacts(
    geometry: PoseGeometry,
    receptor_atoms: tuple[ReceptorAtom, ...],
    *,
    ligand_donors: frozenset[int],
    ligand_acceptors: frozenset[int],
    ligand_hydrogens: Mapping[int, tuple[int, ...]],
    protonation_uncertain_ligand: frozenset[int] = frozenset(),
    protonation_uncertain_residues: frozenset[tuple[str, int]] = frozenset(),
    max_distance: float = 3.5,
    max_h_distance: float = 2.5,
    min_angle: float = 120.0,
    max_bond: float = 1.3,
) -> tuple[PolarContact, ...]:
    """Assess N/O pairs for donor-acceptor geometry.

    A plausible result requires an explicit donor hydrogen, a short
    hydrogen-acceptor distance and a wide donor angle. It remains a geometric
    assessment of modeled hydrogens, not a confirmed hydrogen bond.
    """
    if max_distance <= 0 or max_h_distance <= 0:
        raise ValueError("distance limits must be positive.")
    if not 0.0 < min_angle < 180.0:
        raise ValueError("min_angle must be within (0, 180).")

    positions = {
        atom.local_atom_index: (atom.x, atom.y, atom.z) for atom in geometry.atoms
    }
    ligands = {
        atom.local_atom_index: atom
        for atom in geometry.atoms
        if atom.atomic_number > 1 and _symbol(atom.atomic_number) in _POLAR_ELEMENTS
    }
    receptor_heavy = tuple(
        atom for atom in receptor_atoms if atom.element in _POLAR_ELEMENTS
    )
    donor_hydrogens = assign_donor_hydrogens(receptor_atoms, max_bond=max_bond)

    results: list[PolarContact] = []
    for ligand_index, ligand_atom in ligands.items():
        ligand_position = np.array(positions[ligand_index], dtype=float)
        for receptor_atom in receptor_heavy:
            distance = float(
                np.linalg.norm(
                    ligand_position
                    - np.array((receptor_atom.x, receptor_atom.y, receptor_atom.z))
                )
            )
            if distance > max_distance:
                continue

            ligand_donor_hydrogens = tuple(
                positions[index]
                for index in ligand_hydrogens.get(ligand_index, ())
                if index in positions
            )
            receptor_key = (
                receptor_atom.chain_id,
                receptor_atom.residue_number,
                receptor_atom.atom_name,
            )
            receptor_hydrogen = donor_hydrogens.get(receptor_key)

            evaluations: list[tuple[str, str, float, float]] = []
            for hydrogen in ligand_donor_hydrogens:
                h_position = np.array(hydrogen, dtype=float)
                h_distance = float(
                    np.linalg.norm(
                        h_position
                        - np.array((receptor_atom.x, receptor_atom.y, receptor_atom.z))
                    )
                )
                angle = _angle(
                    h_position,
                    ligand_position,
                    np.array((receptor_atom.x, receptor_atom.y, receptor_atom.z)),
                )
                evaluations.append(("ligand", "ligand_pose", h_distance, angle))
            if receptor_hydrogen is not None:
                h_position = np.array(receptor_hydrogen, dtype=float)
                h_distance = float(np.linalg.norm(h_position - ligand_position))
                angle = _angle(
                    h_position,
                    np.array((receptor_atom.x, receptor_atom.y, receptor_atom.z)),
                    ligand_position,
                )
                evaluations.append(("receptor", "receptor_model", h_distance, angle))

            plausible = [
                item
                for item in evaluations
                if item[2] <= max_h_distance and item[3] >= min_angle
            ]
            if plausible:
                best = max(plausible, key=lambda item: item[3])
                classification = "GEOMETRICALLY_PLAUSIBLE"
            elif evaluations:
                best = max(evaluations, key=lambda item: item[3])
                classification = "ORIENTATION_UNFAVORABLE"
            else:
                best = ("", "", float("nan"), float("nan"))
                classification = "DISTANCE_COMPATIBLE_ORIENTATION_UNASSESSABLE"

            uncertain = (
                ligand_index in protonation_uncertain_ligand
                or (receptor_atom.chain_id, receptor_atom.residue_number)
                in protonation_uncertain_residues
                or receptor_atom.residue_name == "TPO"
            )
            results.append(
                PolarContact(
                    ligand_local_index=ligand_index,
                    ligand_element=_symbol(ligand_atom.atomic_number),
                    receptor_atom_name=receptor_atom.atom_name,
                    receptor_element=receptor_atom.element,
                    receptor_residue_name=receptor_atom.residue_name,
                    receptor_residue_number=receptor_atom.residue_number,
                    distance=distance,
                    donor_side=best[0] or None,
                    hydrogen_source=best[1] or None,
                    hydrogen_acceptor_distance=(
                        None if math.isnan(best[2]) else best[2]
                    ),
                    donor_angle=None if math.isnan(best[3]) else best[3],
                    classification=classification,
                    protonation_uncertain=uncertain,
                )
            )
    return tuple(
        sorted(
            results,
            key=lambda contact: (
                contact.distance,
                contact.ligand_local_index,
                contact.receptor_residue_number,
            ),
        )
    )
