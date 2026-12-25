"""Docking-pose semantic contracts."""

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum

from pyedel.docking._validation import has_runtime_type
from pyedel.data.compounds import CompoundIdentity
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "CoordinateFrameIdentity",
    "CoordinateLengthUnit",
    "PoseAtomCoordinate",
    "PoseGeometry",
    "PoseIdentity",
]


_COORDINATE_FRAME_ID_PATTERN = re.compile(r"CFRAME_[0-9]{6}")
_POSE_ID_PATTERN = re.compile(r"POSE_[0-9]{6}")


class CoordinateLengthUnit(StrEnum):
    """Canonical length unit used by standardized pose coordinates."""

    ANGSTROM = "angstrom"


def _clean_text(field_name: str, value: str) -> None:
    """Validate required text without rewriting stored content."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _optional_clean_text(
    field_name: str,
    value: str | None,
) -> None:
    """Validate optional source-faithful text."""
    if value is not None:
        _clean_text(field_name, value)


def _positive_integer(field_name: str, value: int) -> None:
    """Validate a positive integer."""
    if isinstance(value, bool) or not has_runtime_type(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _finite_coordinate(field_name: str, value: float) -> None:
    """Validate a finite Cartesian coordinate."""
    if isinstance(value, bool) or not has_runtime_type(
        value,
        (int, float),
    ):
        raise ValueError(f"{field_name} must be a finite real number.")

    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be a finite real number.")


def _validate_serial_identifier(
    field_name: str,
    value: str,
    pattern: re.Pattern[str],
    form: str,
) -> None:
    """Validate an internal six-digit identity."""
    _clean_text(field_name, value)

    if pattern.fullmatch(value) is None:
        raise ValueError(f"{field_name} must use the form {form}.")

    if value.endswith("_000000"):
        raise ValueError(f"{field_name} serial must be between 000001 and 999999.")


def require_exact_atom_mapping_coverage(
    *,
    source_serials: tuple[int, ...],
    mapped_serials: tuple[int, ...],
    mapping_name: str,
    source_name: str,
) -> None:
    """Require one explicit mapping entry for every source atom serial."""
    missing = tuple(sorted(set(source_serials) - set(mapped_serials)))
    extra = tuple(sorted(set(mapped_serials) - set(source_serials)))
    if missing or extra:
        raise ValueError(
            f"{mapping_name} must exactly cover {source_name}; "
            f"missing={missing}, extra={extra}."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class CoordinateFrameIdentity:
    """Stable identity of a Cartesian coordinate frame."""

    frame_id: str
    description: str | None = field(
        default=None,
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate coordinate-frame identity."""
        _validate_serial_identifier(
            "frame_id",
            self.frame_id,
            _COORDINATE_FRAME_ID_PATTERN,
            "CFRAME_<six_digit_serial>",
        )
        _optional_clean_text(
            "description",
            self.description,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseAtomCoordinate:
    """One standardized ligand atom position in a pose."""

    local_atom_index: int
    atomic_number: int
    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        """Validate local atom identity and Cartesian coordinates."""
        _positive_integer(
            "local_atom_index",
            self.local_atom_index,
        )
        _positive_integer(
            "atomic_number",
            self.atomic_number,
        )

        if self.atomic_number > 118:
            raise ValueError("atomic_number must be between 1 and 118.")

        _finite_coordinate("x", self.x)
        _finite_coordinate("y", self.y)
        _finite_coordinate("z", self.z)


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseGeometry:
    """Engine-independent ligand coordinates in an explicit frame."""

    coordinate_frame: CoordinateFrameIdentity
    atoms: tuple[PoseAtomCoordinate, ...]
    length_unit: CoordinateLengthUnit = CoordinateLengthUnit.ANGSTROM

    def __post_init__(self) -> None:
        """Validate standardized pose geometry."""
        if not has_runtime_type(
            self.coordinate_frame,
            CoordinateFrameIdentity,
        ):
            raise ValueError("coordinate_frame must be a CoordinateFrameIdentity.")

        if not has_runtime_type(
            self.length_unit,
            CoordinateLengthUnit,
        ):
            raise ValueError("length_unit must be a CoordinateLengthUnit.")

        if not has_runtime_type(self.atoms, tuple):
            raise ValueError("atoms must be a tuple.")

        if not self.atoms:
            raise ValueError("atoms must not be empty.")

        if not all(
            map(
                lambda atom: has_runtime_type(
                    atom,
                    PoseAtomCoordinate,
                ),
                self.atoms,
            )
        ):
            raise ValueError("Every atoms item must be a PoseAtomCoordinate.")

        atom_indices = tuple(
            map(
                lambda atom: atom.local_atom_index,
                self.atoms,
            )
        )

        if len(set(atom_indices)) != len(atom_indices):
            raise ValueError(
                "atoms must not contain duplicate local_atom_index values."
            )

        if atom_indices != tuple(sorted(atom_indices)):
            raise ValueError("atoms must be ordered by local_atom_index.")


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseIdentity:
    """Stable identity of a ligand pose hypothesis."""

    pose_id: str
    compound: CompoundIdentity = field(compare=False)
    receptor_state: ReceptorStateIdentity = field(compare=False)
    geometry: PoseGeometry = field(compare=False)

    def __post_init__(self) -> None:
        """Validate pose identity and its semantic references."""
        _validate_serial_identifier(
            "pose_id",
            self.pose_id,
            _POSE_ID_PATTERN,
            "POSE_<six_digit_serial>",
        )

        if not has_runtime_type(
            self.compound,
            CompoundIdentity,
        ):
            raise ValueError("compound must be a CompoundIdentity.")

        if not has_runtime_type(
            self.receptor_state,
            ReceptorStateIdentity,
        ):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")

        if not has_runtime_type(
            self.geometry,
            PoseGeometry,
        ):
            raise ValueError("geometry must be a PoseGeometry.")
