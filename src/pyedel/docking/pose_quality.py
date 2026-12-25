"""Deterministic geometric screening for docked ligand poses.

The functions here are deliberately descriptive: they measure geometry and
receptor contacts. They do not claim that a pose is physically correct, that a
Vina score is an affinity, or that a Vina RMSD bound is a distance to a native
pose.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.poses import PoseGeometry
from pyedel.prep.elements import element_from_ad4_type


__all__ = [
    "BONDI_VDW_RADII",
    "BondDeviation",
    "BondDeviationReport",
    "ClashPair",
    "ContactResidue",
    "LocalizationReport",
    "ModeSpread",
    "ReceptorAtom",
    "ReceptorContactReport",
    "bond_length_deviations",
    "mode_spread",
    "pairwise_pose_rmsd",
    "pose_centroid",
    "pose_localization",
    "read_receptor_pdbqt_atoms",
    "receptor_contacts",
    "signed_tetrahedral_volume",
]


# Bondi (1964) van der Waals radii. The set covers the elements present in the
# pilot ligands and receptors. An unknown element fails closed.
BONDI_VDW_RADII: dict[int, float] = {
    1: 1.20,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    15: 1.80,
    16: 1.80,
    17: 1.75,
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorAtom:
    """One heavy receptor atom used for contact screening."""

    element: str
    residue_name: str
    chain_id: str
    residue_number: int
    x: float
    y: float
    z: float
    atom_name: str = ""

    def __post_init__(self) -> None:
        if not self.element:
            raise ValueError("element must not be empty.")
        if not self.residue_name:
            raise ValueError("residue_name must not be empty.")
        if isinstance(self.residue_number, bool) or not has_runtime_type(
            self.residue_number, int
        ):
            raise ValueError("residue_number must be an integer.")
        for value in (self.x, self.y, self.z):
            if not math.isfinite(value):
                raise ValueError("receptor coordinates must be finite.")


def read_receptor_pdbqt_atoms(
    path: Path,
    *,
    include_hydrogen: bool = False,
) -> tuple[ReceptorAtom, ...]:
    """Read heavy ATOM/HETATM records from one prepared receptor PDBQT.

    ``pyedel.prep.receptor`` has a private reader, but that module imports the
    optional preparation backend. This reader stays dependency-free and reuses
    the shared AutoDock-type to element mapping.
    """
    atoms: list[ReceptorAtom] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atom_type = line[77:].strip().split()[0]
        element = element_from_ad4_type(atom_type, line[12:16].strip())
        if element == "H" and not include_hydrogen:
            continue
        atoms.append(
            ReceptorAtom(
                element=element,
                residue_name=line[17:20].strip(),
                chain_id=line[21:22].strip(),
                residue_number=int(line[22:26]),
                atom_name=line[12:16].strip(),
                x=float(line[30:38]),
                y=float(line[38:46]),
                z=float(line[46:54]),
            )
        )
    if not atoms:
        raise ValueError(f"no receptor atoms parsed from {path}")
    return tuple(atoms)


def _radius(atomic_number: int) -> float:
    try:
        return BONDI_VDW_RADII[atomic_number]
    except KeyError as error:
        raise ValueError(
            f"no van der Waals radius for atomic number {atomic_number}"
        ) from error


def _heavy_atoms(
    geometry: PoseGeometry,
) -> tuple[tuple[int, int, float, float, float], ...]:
    """Return (local_index, atomic_number, x, y, z) for heavy pose atoms."""
    atoms = tuple(
        (
            atom.local_atom_index,
            atom.atomic_number,
            atom.x,
            atom.y,
            atom.z,
        )
        for atom in geometry.atoms
        if atom.atomic_number > 1
    )
    if not atoms:
        raise ValueError("pose geometry contains no heavy atoms.")
    return atoms


@dataclass(frozen=True, slots=True, kw_only=True)
class ClashPair:
    """One ligand-receptor pair whose van der Waals spheres overlap."""

    ligand_local_index: int
    receptor_chain_id: str
    receptor_residue_name: str
    receptor_residue_number: int
    distance: float
    overlap: float
    receptor_atom_name: str = ""
    receptor_element: str = ""

    def __post_init__(self) -> None:
        if self.ligand_local_index <= 0:
            raise ValueError("ligand_local_index must be positive.")
        if not math.isfinite(self.distance) or self.distance < 0:
            raise ValueError("distance must be finite and non-negative.")
        if not math.isfinite(self.overlap) or self.overlap < 0:
            raise ValueError("overlap must be finite and non-negative.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ContactResidue:
    """Aggregated ligand contacts with one receptor residue."""

    chain_id: str
    residue_name: str
    residue_number: int
    pair_count: int
    min_distance: float

    def __post_init__(self) -> None:
        if self.pair_count <= 0:
            raise ValueError("pair_count must be positive.")
        if not math.isfinite(self.min_distance) or self.min_distance < 0:
            raise ValueError("min_distance must be finite and non-negative.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorContactReport:
    """Clash and contact summary for one pose against one receptor."""

    min_distance: float
    clash_pair_count: int
    worst_clashes: tuple[ClashPair, ...]
    contact_pair_count: int
    contact_residues: tuple[ContactResidue, ...]

    def __post_init__(self) -> None:
        if not math.isfinite(self.min_distance) or self.min_distance < 0:
            raise ValueError("min_distance must be finite and non-negative.")
        if self.clash_pair_count < 0 or self.contact_pair_count < 0:
            raise ValueError("pair counts must be non-negative.")


def receptor_contacts(
    geometry: PoseGeometry,
    receptor_atoms: tuple[ReceptorAtom, ...],
    *,
    clash_overlap: float = 0.4,
    contact_cutoff: float = 4.0,
    max_reported_clashes: int = 20,
) -> ReceptorContactReport:
    """Measure heavy-atom overlaps and contacts between one pose and a receptor.

    ``clash_overlap`` is a screening convention (MolProbity uses 0.4 Å for an
    all-atom clash), not a thermodynamic criterion. ``contact_cutoff`` is a
    descriptive heavy-atom contact distance.
    """
    if clash_overlap < 0 or contact_cutoff <= 0:
        raise ValueError("cutoffs must be non-negative and positive.")
    if max_reported_clashes <= 0:
        raise ValueError("max_reported_clashes must be positive.")
    if not receptor_atoms:
        raise ValueError("receptor_atoms must not be empty.")

    ligand = _heavy_atoms(geometry)
    ligand_xyz = np.array([(a[2], a[3], a[4]) for a in ligand], dtype=float)
    ligand_radii = np.array([_radius(a[1]) for a in ligand], dtype=float)

    receptor_xyz = np.array([(a.x, a.y, a.z) for a in receptor_atoms], dtype=float)
    receptor_radii = np.array(
        [_radius(_atomic_number(a.element)) for a in receptor_atoms],
        dtype=float,
    )

    distances = np.linalg.norm(
        ligand_xyz[:, None, :] - receptor_xyz[None, :, :], axis=2
    )
    overlaps = ligand_radii[:, None] + receptor_radii[None, :] - distances

    clash_mask = overlaps >= clash_overlap
    contact_mask = distances <= contact_cutoff
    clash_rows, clash_columns = np.nonzero(clash_mask)
    order = np.argsort(overlaps[clash_rows, clash_columns])[::-1]

    worst: list[ClashPair] = []
    for position in order[:max_reported_clashes]:
        row = int(clash_rows[position])
        column = int(clash_columns[position])
        atom = receptor_atoms[column]
        worst.append(
            ClashPair(
                receptor_atom_name=atom.atom_name,
                receptor_element=atom.element,
                ligand_local_index=ligand[row][0],
                receptor_chain_id=atom.chain_id,
                receptor_residue_name=atom.residue_name,
                receptor_residue_number=atom.residue_number,
                distance=float(distances[row, column]),
                overlap=float(overlaps[row, column]),
            )
        )

    residue_counts: dict[tuple[str, str, int], list[int]] = {}
    for row, column in zip(*np.nonzero(contact_mask), strict=True):
        atom = receptor_atoms[int(column)]
        key = (atom.chain_id, atom.residue_name, atom.residue_number)
        entry = residue_counts.setdefault(key, [0, 10**9])
        entry[0] += 1
        entry[1] = min(entry[1], int(round(float(distances[row, column]) * 1000)))
    contact_residues = tuple(
        sorted(
            (
                ContactResidue(
                    chain_id=key[0],
                    residue_name=key[1],
                    residue_number=key[2],
                    pair_count=value[0],
                    min_distance=value[1] / 1000.0,
                )
                for key, value in residue_counts.items()
            ),
            key=lambda residue: (
                -residue.pair_count,
                residue.chain_id,
                residue.residue_number,
            ),
        )
    )

    return ReceptorContactReport(
        min_distance=float(distances.min()),
        clash_pair_count=int(clash_mask.sum()),
        worst_clashes=tuple(worst),
        contact_pair_count=int(contact_mask.sum()),
        contact_residues=contact_residues,
    )


_ELEMENT_ATOMIC_NUMBER = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "P": 15,
    "S": 16,
    "Cl": 17,
}


def _atomic_number(element: str) -> int:
    """Return the atomic number for the supported receptor elements."""
    try:
        return _ELEMENT_ATOMIC_NUMBER[element]
    except KeyError as error:
        raise ValueError(f"unsupported receptor element {element!r}") from error


@dataclass(frozen=True, slots=True, kw_only=True)
class LocalizationReport:
    """Where a pose sits relative to an explicit reference box."""

    centroid: tuple[float, float, float]
    centroid_offset: tuple[float, float, float]
    centroid_inside: bool
    inside_fraction: float
    max_outside: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.inside_fraction <= 1.0:
            raise ValueError("inside_fraction must be within [0, 1].")
        if self.max_outside < 0 or not math.isfinite(self.max_outside):
            raise ValueError("max_outside must be finite and non-negative.")


def pose_localization(
    geometry: PoseGeometry,
    *,
    center: tuple[float, float, float],
    size: tuple[float, float, float],
) -> LocalizationReport:
    """Measure the heavy-atom centroid relative to one recorded box."""
    ligand = _heavy_atoms(geometry)
    xyz = np.array([(a[2], a[3], a[4]) for a in ligand], dtype=float)
    centroid = xyz.mean(axis=0)
    centre = np.array(center, dtype=float)
    half = np.array(size, dtype=float) / 2.0
    offset = centroid - centre
    inside_mask = np.all(np.abs(xyz - centre) <= half, axis=1)
    outside = np.max(np.abs(xyz - centre) - half, axis=1)
    cx, cy, cz = (float(value) for value in centroid)
    ox, oy, oz = (float(value) for value in offset)
    return LocalizationReport(
        centroid=(cx, cy, cz),
        centroid_offset=(ox, oy, oz),
        centroid_inside=bool(np.all(np.abs(offset) <= half)),
        inside_fraction=float(inside_mask.mean()),
        max_outside=float(max(0.0, outside.max())),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class BondDeviation:
    """One heavy-atom bond whose length differs from the prepared reference."""

    first_local_index: int
    second_local_index: int
    reference_length: float
    pose_length: float
    deviation: float

    def __post_init__(self) -> None:
        if self.first_local_index <= 0 or self.second_local_index <= 0:
            raise ValueError("bond atom indices must be positive.")
        if not math.isfinite(self.deviation) or self.deviation < 0:
            raise ValueError("deviation must be finite and non-negative.")


@dataclass(frozen=True, slots=True, kw_only=True)
class BondDeviationReport:
    """Bond-length comparison of one pose against a prepared reference."""

    bonds_checked: int
    tolerance: float
    max_deviation: float
    violations: tuple[BondDeviation, ...]

    def __post_init__(self) -> None:
        if self.bonds_checked < 0:
            raise ValueError("bonds_checked must be non-negative.")
        if self.tolerance <= 0 or not math.isfinite(self.tolerance):
            raise ValueError("tolerance must be finite and positive.")
        if not math.isfinite(self.max_deviation) or self.max_deviation < 0:
            raise ValueError("max_deviation must be finite and non-negative.")


def bond_length_deviations(
    geometry: PoseGeometry,
    *,
    bonds: tuple[tuple[int, int], ...],
    reference: dict[int, tuple[float, float, float]],
    tolerance: float = 0.05,
) -> BondDeviationReport:
    """Compare prepared heavy-atom bond lengths with one pose.

    The prepared reference conformer supplies both the bond list and the
    reference coordinates, keyed by local atom index. Missing atoms fail
    closed so an unassessable bond cannot be reported as valid.
    """
    if tolerance <= 0 or not math.isfinite(tolerance):
        raise ValueError("tolerance must be finite and positive.")
    if not bonds:
        raise ValueError("bonds must not be empty.")

    positions = {
        atom.local_atom_index: (atom.x, atom.y, atom.z) for atom in geometry.atoms
    }
    violations: list[BondDeviation] = []
    maximum = 0.0
    for first, second in bonds:
        for index in (first, second):
            if index not in positions:
                raise ValueError(
                    f"pose is missing bond atom {index}; bond is unassessable"
                )
            if index not in reference:
                raise ValueError(
                    f"reference is missing bond atom {index}; bond is unassessable"
                )
        first_pose = positions[first]
        second_pose = positions[second]
        first_reference = reference[first]
        second_reference = reference[second]
        pose_length = math.dist(first_pose, second_pose)
        reference_length = math.dist(first_reference, second_reference)
        deviation = abs(pose_length - reference_length)
        maximum = max(maximum, deviation)
        if deviation > tolerance:
            violations.append(
                BondDeviation(
                    first_local_index=first,
                    second_local_index=second,
                    reference_length=reference_length,
                    pose_length=pose_length,
                    deviation=deviation,
                )
            )
    return BondDeviationReport(
        bonds_checked=len(bonds),
        tolerance=tolerance,
        max_deviation=maximum,
        violations=tuple(violations),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeSpread:
    """Pairwise geometry spread among the modes of one execution."""

    mode_count: int
    pair_count: int
    max_rmsd: float
    mean_rmsd: float
    max_centroid_distance: float

    def __post_init__(self) -> None:
        if self.mode_count <= 0:
            raise ValueError("mode_count must be positive.")
        for value in (self.max_rmsd, self.mean_rmsd, self.max_centroid_distance):
            if not math.isfinite(value) or value < 0:
                raise ValueError("spread values must be finite and non-negative.")


def mode_spread(geometries: tuple[PoseGeometry, ...]) -> ModeSpread:
    """Measure heavy-atom RMSD and centroid distances among modes.

    Atom correspondence uses ``local_atom_index`` and no superposition is
    applied, because all modes share one receptor coordinate frame. Values are
    descriptive spread measures, not distances to a native pose.
    """
    if not geometries:
        raise ValueError("geometries must not be empty.")

    coordinates: list[dict[int, tuple[float, float, float]]] = []
    for geometry in geometries:
        coordinates.append(
            {
                atom.local_atom_index: (atom.x, atom.y, atom.z)
                for atom in geometry.atoms
                if atom.atomic_number > 1
            }
        )

    indices = tuple(sorted(coordinates[0]))
    for geometry_map in coordinates[1:]:
        if tuple(sorted(geometry_map)) != indices:
            raise ValueError("all modes must contain the same heavy-atom local indices")

    centroids = [
        tuple(
            sum(geometry_map[index][axis] for index in indices) / len(indices)
            for axis in range(3)
        )
        for geometry_map in coordinates
    ]

    squared: list[float] = []
    centroid_distance: list[float] = []
    for left in range(len(coordinates)):
        for right in range(left + 1, len(coordinates)):
            total = sum(
                math.dist(coordinates[left][index], coordinates[right][index]) ** 2
                for index in indices
            )
            squared.append(total / len(indices))
            centroid_distance.append(math.dist(centroids[left], centroids[right]))

    return ModeSpread(
        mode_count=len(coordinates),
        pair_count=len(squared),
        max_rmsd=math.sqrt(max(squared)) if squared else 0.0,
        mean_rmsd=(
            sum(math.sqrt(value) for value in squared) / len(squared)
            if squared
            else 0.0
        ),
        max_centroid_distance=max(centroid_distance, default=0.0),
    )


def _heavy_positions(
    geometry: PoseGeometry,
) -> dict[int, tuple[int, float, float, float]]:
    """Return heavy atom (index, atomic number, x, y, z) keyed by index."""
    positions = {
        atom.local_atom_index: (
            atom.atomic_number,
            atom.x,
            atom.y,
            atom.z,
        )
        for atom in geometry.atoms
        if atom.atomic_number > 1
    }
    if not positions:
        raise ValueError("pose geometry contains no heavy atoms.")
    return positions


def pose_centroid(geometry: PoseGeometry) -> tuple[float, float, float]:
    """Return the heavy-atom centroid of one pose."""
    positions = _heavy_positions(geometry)
    count = len(positions)
    x, y, z = (
        sum(value[1 + axis] for value in positions.values()) / count
        for axis in range(3)
    )
    return x, y, z


def pairwise_pose_rmsd(
    first: PoseGeometry,
    second: PoseGeometry,
    *,
    mappings: tuple[Mapping[int, int], ...] | None = None,
) -> float:
    """Return heavy-atom RMSD between two poses in one coordinate frame.

    ``mappings`` supplies alternative first-to-second atom correspondences, for
    example heavy-atom graph automorphisms. The minimum RMSD over the supplied
    mappings is returned. Without mappings, local atom indices must match
    exactly. No superposition is applied because both poses share the receptor
    frame.
    """
    first_positions = _heavy_positions(first)
    second_positions = _heavy_positions(second)

    if mappings is None:
        if set(first_positions) != set(second_positions):
            raise ValueError("poses must contain the same heavy-atom local indices")
        candidates: tuple[Mapping[int, int], ...] = (
            {index: index for index in first_positions},
        )
    else:
        if not mappings:
            raise ValueError("mappings must not be empty when provided.")
        candidates = mappings

    values: list[float] = []
    for mapping in candidates:
        if set(mapping) != set(first_positions):
            raise ValueError("a mapping must cover every heavy atom of the first pose")
        total = 0.0
        for source, target in mapping.items():
            if target not in second_positions:
                raise ValueError(
                    f"mapping target {target} is absent from the second pose"
                )
            if first_positions[source][0] != second_positions[target][0]:
                raise ValueError(
                    f"mapping {source}->{target} does not preserve the element"
                )
            total += (
                (first_positions[source][1] - second_positions[target][1]) ** 2
                + (first_positions[source][2] - second_positions[target][2]) ** 2
                + (first_positions[source][3] - second_positions[target][3]) ** 2
            )
        values.append(math.sqrt(total / len(mapping)))
    return min(values)


def signed_tetrahedral_volume(
    center: tuple[float, float, float],
    first: tuple[float, float, float],
    second: tuple[float, float, float],
    third: tuple[float, float, float],
) -> float:
    """Return the signed volume of one tetrahedron.

    The sign encodes the orientation of three neighbours around the center.
    A sign change between a prepared conformer and a docked pose is a
    necessary condition for stereochemical inversion.
    """
    a = np.array(first, dtype=float) - np.array(center, dtype=float)
    b = np.array(second, dtype=float) - np.array(center, dtype=float)
    c = np.array(third, dtype=float) - np.array(center, dtype=float)
    volume = float(np.dot(a, np.cross(b, c)) / 6.0)
    if not math.isfinite(volume):
        raise ValueError("tetrahedral volume must be finite.")
    return volume
