"""Deterministic ATP-site distance and contact geometry.

The two descriptor families defined here are pure geometry: a minimum
heavy-atom distance and a heavy-atom contact-pair count between one docking
pose and one receptor residue set. No score, radius, hydrogen-bond or residue
aggregation is inferred. Receptor coordinates are read once from the prepared
receptor file and reused; the docking box center is never used as a proxy for
receptor coordinates.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyedel.docking.pose_quality import read_receptor_pdbqt_atoms
from pyedel.docking.poses import CoordinateFrameIdentity, PoseGeometry
from pyedel.features._validation import is_of_type


__all__ = [
    "ATP_SITE_RESIDUES",
    "CDK2_ATP_SITE_SELECTION",
    "DEFAULT_CONTACT_CUTOFF_ANGSTROM",
    "AtpSiteGeometryError",
    "HINGE_RESIDUES",
    "PoseSiteMeasurement",
    "ReceptorSiteGeometry",
    "SiteResidueSelection",
    "ResidueKey",
    "load_receptor_site_geometry",
    "measure_pose_site_geometry",
]


#: Approved heavy-atom contact cutoff in Angstrom.
DEFAULT_CONTACT_CUTOFF_ANGSTROM = 4.0

_HYDROGEN_ATOMIC_NUMBER = 1


class AtpSiteGeometryError(ValueError):
    """Receptor or pose geometry cannot support the approved descriptor."""


@dataclass(frozen=True, slots=True, kw_only=True)
class ResidueKey:
    """Identity of one receptor residue, independent of source serials."""

    residue_name: str
    residue_number: int

    def __post_init__(self) -> None:
        if not is_of_type(self.residue_name, str):
            raise ValueError("residue_name must be a string.")
        if not self.residue_name or self.residue_name != self.residue_name.strip():
            raise ValueError("residue_name must be non-empty and trimmed.")
        if self.residue_name != self.residue_name.upper():
            raise ValueError("residue_name must be uppercase.")
        if isinstance(self.residue_number, bool) or not is_of_type(
            self.residue_number, int
        ):
            raise ValueError("residue_number must be an integer.")

    @property
    def label(self) -> str:
        """Return the conventional ``NAME<number>`` residue label."""
        return f"{self.residue_name}{self.residue_number}"


#: Approved ATP-site residue set ``S`` (SPEC 44, owner-signed-off).
ATP_SITE_RESIDUES = (
    ResidueKey(residue_name="LYS", residue_number=33),
    ResidueKey(residue_name="GLU", residue_number=51),
    ResidueKey(residue_name="PHE", residue_number=80),
    ResidueKey(residue_name="PHE", residue_number=82),
    ResidueKey(residue_name="LEU", residue_number=83),
    ResidueKey(residue_name="ASP", residue_number=145),
)
#: Approved hinge residue set ``H`` (SPEC 44, owner-signed-off).
HINGE_RESIDUES = (
    ResidueKey(residue_name="GLU", residue_number=81),
    ResidueKey(residue_name="PHE", residue_number=82),
    ResidueKey(residue_name="LEU", residue_number=83),
    ResidueKey(residue_name="HIS", residue_number=84),
    ResidueKey(residue_name="GLN", residue_number=85),
    ResidueKey(residue_name="ASP", residue_number=86),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class SiteResidueSelection:
    """Two explicitly configured receptor-residue sets, independent of target."""

    site: tuple[ResidueKey, ...]
    hinge: tuple[ResidueKey, ...]

    def __post_init__(self) -> None:
        for name, residues in (("site", self.site), ("hinge", self.hinge)):
            if not is_of_type(residues, tuple) or not residues:
                raise ValueError(f"{name} must be a non-empty tuple.")
            if not all(is_of_type(residue, ResidueKey) for residue in residues):
                raise ValueError(f"{name} must contain ResidueKey values.")
            if len(set(residues)) != len(residues):
                raise ValueError(f"{name} residues must be unique.")


CDK2_ATP_SITE_SELECTION = SiteResidueSelection(
    site=ATP_SITE_RESIDUES,
    hinge=HINGE_RESIDUES,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ReceptorSiteGeometry:
    """Selected receptor heavy atoms in an explicitly identified chain."""

    receptor_id: str
    source_sha256: str
    chain_ids: tuple[str, ...]
    site_atom_count: int
    hinge_atom_count: int
    site_coordinates: NDArray[np.float64]
    hinge_coordinates: NDArray[np.float64]
    coordinate_frame: CoordinateFrameIdentity | None = None
    site_residues: tuple[ResidueKey, ...] = ATP_SITE_RESIDUES
    hinge_residues: tuple[ResidueKey, ...] = HINGE_RESIDUES

    def __post_init__(self) -> None:
        if not is_of_type(self.receptor_id, str) or not self.receptor_id:
            raise ValueError("receptor_id must be a non-empty string.")
        if not is_of_type(self.source_sha256, str) or not self.source_sha256:
            raise ValueError("source_sha256 must be a non-empty string.")
        if len(self.chain_ids) != 1 or not all(
            is_of_type(chain_id, str) and chain_id for chain_id in self.chain_ids
        ):
            raise ValueError("geometry must identify exactly one non-empty chain.")
        if self.coordinate_frame is not None and not is_of_type(
            self.coordinate_frame, CoordinateFrameIdentity
        ):
            raise ValueError(
                "coordinate_frame must be CoordinateFrameIdentity or None."
            )
        SiteResidueSelection(site=self.site_residues, hinge=self.hinge_residues)
        _validate_coordinate_block(
            "site_coordinates",
            self.site_coordinates,
            self.site_atom_count,
        )
        _validate_coordinate_block(
            "hinge_coordinates",
            self.hinge_coordinates,
            self.hinge_atom_count,
        )
        # Bytes-backed arrays cannot be switched back to writable. A merely
        # frozen dataclass otherwise permits mutation through ndarray fields.
        for name in ("site_coordinates", "hinge_coordinates"):
            values = getattr(self, name)
            immutable = np.frombuffer(values.tobytes(), dtype=np.float64).reshape(
                values.shape
            )
            object.__setattr__(self, name, immutable)


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseSiteMeasurement:
    """One pose's approved site and hinge geometry against one receptor."""

    d_min_site: float
    contact_pairs_site: int
    d_min_hinge: float
    contact_pairs_hinge: int
    ligand_heavy_atom_count: int
    receptor_site_atom_count: int
    receptor_hinge_atom_count: int
    contact_cutoff_angstrom: float

    def __post_init__(self) -> None:
        for field_name, value in (
            ("d_min_site", self.d_min_site),
            ("d_min_hinge", self.d_min_hinge),
        ):
            if isinstance(value, bool) or not is_of_type(value, (int, float)):
                raise ValueError(f"{field_name} must be a number.")
            if not math.isfinite(float(value)) or value < 0:
                raise ValueError(f"{field_name} must be finite and non-negative.")
        if (
            isinstance(self.contact_cutoff_angstrom, bool)
            or not is_of_type(self.contact_cutoff_angstrom, (int, float))
            or not math.isfinite(float(self.contact_cutoff_angstrom))
            or self.contact_cutoff_angstrom <= 0
        ):
            raise ValueError("contact_cutoff_angstrom must be positive and finite.")
        for field_name, count, limit in (
            (
                "contact_pairs_site",
                self.contact_pairs_site,
                self.ligand_heavy_atom_count * self.receptor_site_atom_count,
            ),
            (
                "contact_pairs_hinge",
                self.contact_pairs_hinge,
                self.ligand_heavy_atom_count * self.receptor_hinge_atom_count,
            ),
        ):
            if isinstance(count, bool) or not is_of_type(count, int) or count < 0:
                raise ValueError(f"{field_name} must be a non-negative integer.")
            if count > limit:
                raise ValueError(f"{field_name} must not exceed atom-pair capacity.")
        for field_name, count in (
            ("ligand_heavy_atom_count", self.ligand_heavy_atom_count),
            ("receptor_site_atom_count", self.receptor_site_atom_count),
            ("receptor_hinge_atom_count", self.receptor_hinge_atom_count),
        ):
            if isinstance(count, bool) or not is_of_type(count, int) or count <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")


def _validate_coordinate_block(
    field_name: str,
    values: NDArray[np.float64],
    expected_rows: int,
) -> None:
    """Validate one finite ``(n, 3)`` float64 coordinate block."""
    if not is_of_type(values, np.ndarray):
        raise ValueError(f"{field_name} must be a numpy array.")
    if values.dtype != np.float64:
        raise ValueError(f"{field_name} must use float64.")
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"{field_name} must have shape (n, 3).")
    if values.shape[0] != expected_rows:
        raise ValueError(f"{field_name} row count does not match its declaration.")
    if not np.isfinite(values).all():
        raise ValueError(f"{field_name} must contain only finite values.")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _residue_coordinates(
    atoms: tuple[tuple[str, str, int, float, float, float], ...],
    residues: tuple[ResidueKey, ...],
    *,
    set_name: str,
    chain_id: str,
) -> NDArray[np.float64]:
    """Select heavy-atom coordinates for exactly the requested residue identities."""
    wanted = {(residue.residue_name, residue.residue_number) for residue in residues}
    selected = [
        (x, y, z)
        for name, chain, number, x, y, z in atoms
        if chain == chain_id and (name, number) in wanted
    ]
    if not selected:
        raise AtpSiteGeometryError(
            f"no receptor heavy atoms found for residue set {set_name}."
        )
    return np.array(selected, dtype=np.float64)


def load_receptor_site_geometry(
    *,
    receptor_id: str,
    path: Path,
    expected_sha256: str | None = None,
    selection: SiteResidueSelection = CDK2_ATP_SITE_SELECTION,
    chain_id: str | None = None,
    coordinate_frame: CoordinateFrameIdentity | None = None,
) -> ReceptorSiteGeometry:
    """Read one prepared receptor using a declared residue selection and chain.

    Fails closed: a missing or mislabelled residue set, an unreadable file or a
    checksum mismatch raises instead of producing a partial geometry. Missing
    receptor input is therefore a precondition failure, never a per-value
    missingness state.
    """
    if not is_of_type(receptor_id, str) or not receptor_id:
        raise AtpSiteGeometryError("receptor_id must be a non-empty string.")
    if not is_of_type(selection, SiteResidueSelection):
        raise AtpSiteGeometryError("selection must be SiteResidueSelection.")
    if coordinate_frame is not None and not is_of_type(
        coordinate_frame, CoordinateFrameIdentity
    ):
        raise AtpSiteGeometryError("coordinate_frame must be CoordinateFrameIdentity.")
    if not is_of_type(path, Path):
        raise AtpSiteGeometryError("path must be a pathlib.Path.")
    if not path.is_file():
        raise AtpSiteGeometryError(f"receptor file does not exist: {path}")
    if expected_sha256 is not None:
        if (
            not is_of_type(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            raise AtpSiteGeometryError(
                "expected_sha256 must be a lowercase hexadecimal SHA-256 digest."
            )
        observed = _sha256_file(path)
        if observed != expected_sha256:
            raise AtpSiteGeometryError(
                f"receptor {receptor_id} checksum mismatch: {observed}."
            )

    try:
        atoms = read_receptor_pdbqt_atoms(path)
    except (ValueError, OSError) as error:
        raise AtpSiteGeometryError(
            f"receptor {receptor_id} could not be read: {error}"
        ) from error

    triples = tuple(
        (
            atom.residue_name.upper(),
            atom.chain_id,
            atom.residue_number,
            atom.x,
            atom.y,
            atom.z,
        )
        for atom in atoms
    )
    available_chains = {chain for _name, chain, _number, *_ in triples}
    if chain_id is None:
        if len(available_chains) != 1:
            raise AtpSiteGeometryError(
                "multi-chain receptor requires an explicit chain_id."
            )
        chain_id = next(iter(available_chains))
    if not chain_id or chain_id not in available_chains:
        raise AtpSiteGeometryError(
            f"declared chain_id {chain_id!r} is missing or empty."
        )
    present = {
        (name, number) for name, chain, number, *_ in triples if chain == chain_id
    }
    required = {*selection.site, *selection.hinge}
    missing = sorted(
        residue.label
        for residue in required
        if (residue.residue_name, residue.residue_number) not in present
    )
    if missing:
        raise AtpSiteGeometryError(
            f"receptor {receptor_id} is missing required residues: {', '.join(missing)}."
        )

    site_coordinates = _residue_coordinates(
        triples, selection.site, set_name="S", chain_id=chain_id
    )
    hinge_coordinates = _residue_coordinates(
        triples, selection.hinge, set_name="H", chain_id=chain_id
    )
    return ReceptorSiteGeometry(
        receptor_id=receptor_id,
        source_sha256=expected_sha256 or _sha256_file(path),
        chain_ids=(chain_id,),
        site_atom_count=int(site_coordinates.shape[0]),
        hinge_atom_count=int(hinge_coordinates.shape[0]),
        site_coordinates=site_coordinates,
        hinge_coordinates=hinge_coordinates,
        coordinate_frame=coordinate_frame,
        site_residues=selection.site,
        hinge_residues=selection.hinge,
    )


def _heavy_coordinates(geometry: PoseGeometry) -> NDArray[np.float64]:
    """Return pose heavy-atom coordinates in source order."""
    atoms = geometry.atoms
    if not atoms:
        raise AtpSiteGeometryError("pose geometry must contain atoms.")
    coordinates = np.array(
        [
            (atom.x, atom.y, atom.z)
            for atom in atoms
            if atom.atomic_number != _HYDROGEN_ATOMIC_NUMBER
        ],
        dtype=np.float64,
    )
    if coordinates.size == 0:
        raise AtpSiteGeometryError("pose geometry must contain heavy atoms.")
    if not np.isfinite(coordinates).all():
        raise AtpSiteGeometryError("pose coordinates must be finite.")
    return coordinates


def _distance_matrix(
    ligand: NDArray[np.float64],
    receptor: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return all Euclidean ligand-receptor heavy-atom distances."""
    return np.linalg.norm(
        ligand[:, None, :] - receptor[None, :, :],
        axis=2,
    )


def measure_pose_site_geometry(
    *,
    geometry: PoseGeometry,
    receptor: ReceptorSiteGeometry,
    contact_cutoff_angstrom: float = DEFAULT_CONTACT_CUTOFF_ANGSTROM,
) -> PoseSiteMeasurement:
    """Measure the approved descriptors for one pose against one receptor.

    ``d_min`` is the minimum heavy-atom Euclidean distance to the residue set.
    ``contact_pairs`` is the number of heavy-atom pairs within the cutoff; it is
    a pair count, not a residue, hydrogen-bond or unique-ligand-atom count.
    """
    if not is_of_type(geometry, PoseGeometry):
        raise AtpSiteGeometryError("geometry must be a PoseGeometry.")
    if not is_of_type(receptor, ReceptorSiteGeometry):
        raise AtpSiteGeometryError("receptor must be a ReceptorSiteGeometry.")
    if (
        receptor.coordinate_frame is not None
        and geometry.coordinate_frame != receptor.coordinate_frame
    ):
        raise AtpSiteGeometryError("pose and receptor coordinate frames differ.")
    if (
        isinstance(contact_cutoff_angstrom, bool)
        or not is_of_type(contact_cutoff_angstrom, (int, float))
        or not math.isfinite(float(contact_cutoff_angstrom))
        or contact_cutoff_angstrom <= 0
    ):
        raise AtpSiteGeometryError(
            "contact_cutoff_angstrom must be positive and finite."
        )

    ligand = _heavy_coordinates(geometry)
    site_distances = _distance_matrix(ligand, receptor.site_coordinates)
    hinge_distances = _distance_matrix(ligand, receptor.hinge_coordinates)
    cutoff = float(contact_cutoff_angstrom)
    return PoseSiteMeasurement(
        d_min_site=float(site_distances.min()),
        contact_pairs_site=int((site_distances <= cutoff).sum()),
        d_min_hinge=float(hinge_distances.min()),
        contact_pairs_hinge=int((hinge_distances <= cutoff).sum()),
        ligand_heavy_atom_count=int(ligand.shape[0]),
        receptor_site_atom_count=receptor.site_atom_count,
        receptor_hinge_atom_count=receptor.hinge_atom_count,
        contact_cutoff_angstrom=cutoff,
    )
