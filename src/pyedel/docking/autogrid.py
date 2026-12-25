"""Pure planning and output contracts for rigid AutoGrid 4.2.6 grids."""

import math
import re
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal, InvalidOperation
from pathlib import Path
from typing import cast

__all__ = ["AutoGridGeometry", "AutoGridPlan", "pdbqt_atom_types"]


def _decimal3(value: float) -> Decimal:
    """Use the precision written into AutoGrid map and field headers."""
    if not math.isfinite(value) or isinstance(value, bool):
        raise ValueError("Grid coordinates and spacing must be finite numbers.")
    number = Decimal(str(value))
    try:
        quantized = number.quantize(Decimal("0.001"))
    except InvalidOperation as exc:
        raise ValueError("Grid value exceeds supported decimal precision.") from exc
    if number != quantized:
        raise ValueError("Grid geometry must be explicit to 0.001 angstrom.")
    return number


def _axis_tuple(value: object) -> None:
    if not isinstance(value, tuple) or len(cast(tuple[object, ...], value)) != 3:
        raise ValueError("Grid geometry requires an immutable three-axis tuple.")


def _valid_interval_count(value: object) -> bool:
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 2 <= value <= 1024
        and value % 2 == 0
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoGridGeometry:
    """Explicit interval counts, not counts of grid energy samples."""

    center: tuple[float, float, float]
    npts: tuple[int, int, int]
    spacing: float = 0.375

    def __post_init__(self) -> None:
        _axis_tuple(self.center)
        _axis_tuple(self.npts)
        for value in self.center:
            _decimal3(value)
        if _decimal3(self.spacing) <= 0:
            raise ValueError("Grid spacing must be positive.")
        for count in self.npts:
            if not _valid_interval_count(count):
                raise ValueError("Each npts must be even and between 2 and 1024.")

    @classmethod
    def covering_box(
        cls,
        *,
        center: tuple[float, float, float],
        size: tuple[float, float, float],
        spacing: float = 0.375,
    ) -> "AutoGridGeometry":
        """Cover a supplied Cartesian box, including center quantization shift."""
        step = _decimal3(spacing)
        if step <= 0 or len(center) != 3 or len(size) != 3:
            raise ValueError("A positive spacing and three axes are required.")
        rounded: list[float] = []
        counts: list[int] = []
        for coordinate, width in zip(center, size, strict=True):
            if (
                not math.isfinite(coordinate)
                or not math.isfinite(width)
                or width <= 0
                or isinstance(coordinate, bool)
                or isinstance(width, bool)
            ):
                raise ValueError("Box center and positive sizes must be finite.")
            original = Decimal(str(coordinate))
            try:
                quantized = original.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
            except InvalidOperation as exc:
                raise ValueError("Box center exceeds supported precision.") from exc
            radius = Decimal(str(width)) / 2 + abs(quantized - original)
            intervals = 2 * int(
                (radius / step).to_integral_value(rounding=ROUND_CEILING)
            )
            rounded.append(float(quantized))
            counts.append(intervals)
        return cls(
            center=(rounded[0], rounded[1], rounded[2]),
            npts=(counts[0], counts[1], counts[2]),
            spacing=spacing,
        )

    @property
    def sample_count(self) -> int:
        return math.prod(count + 1 for count in self.npts)

    @property
    def size(self) -> tuple[float, float, float]:
        x, y, z = self.npts
        return (x * self.spacing, y * self.spacing, z * self.spacing)


def _validate_types(types: tuple[str, ...], limit: int) -> None:
    if not types or len(types) > limit:
        raise ValueError("Invalid number of AutoGrid atom types.")
    if any(re.fullmatch(r"[A-Za-z][A-Za-z0-9]?", item) is None for item in types):
        raise ValueError(
            "Only one- or two-character AutoDock atom types are supported."
        )
    folded = tuple(map(str.casefold, types))
    if len(set(folded)) != len(types) or set(folded) & {"e", "d"}:
        raise ValueError("Duplicate or reserved AutoGrid map types.")


def pdbqt_atom_types(text: str, *, rigid: bool) -> tuple[str, ...]:
    """Extract exact AD4 type tokens, including hydrogens, from prepared input.

    This is a grid inventory, not a ligand/receptor preparation validator.
    Existing geometric readers project types to elements or omit hydrogens.
    """
    types: set[str] = set()
    for line in text.splitlines():
        record = line.split(maxsplit=1)[0] if line.strip() else ""
        if record in {"MODEL", "ENDMDL", "BEGIN_RES", "END_RES"} or (
            rigid and record in {"ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"}
        ):
            raise ValueError(
                "Only single-ligand and rigid-receptor inputs are supported."
            )
        if line[:6].strip() not in {"ATOM", "HETATM"}:
            continue
        atom_type = line[77:].strip()
        if re.fullmatch(r"[A-Za-z][A-Za-z0-9]?", atom_type) is None:
            raise ValueError("Missing or unsupported PDBQT atom type.")
        values = (line[30:38], line[38:46], line[46:54], line[70:76])
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("PDBQT coordinates and partial charges must be finite.")
        types.add(atom_type)
    result = tuple(sorted(types))
    _validate_types(result, 20 if rigid else 14)
    return result


def _legacy_path_token(path: Path) -> str:
    token = str(path)
    if (
        not path.is_absolute()
        or not token.isascii()
        or any(char.isspace() or char == "#" for char in token)
        or len(token) > 220
    ):
        raise ValueError("AutoGrid paths must be short absolute ASCII tokens.")
    return token


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoGridPlan:
    """Immutable pure plan for the default rigid AD4 parameter library."""

    directory: Path
    geometry: AutoGridGeometry
    receptor_types: tuple[str, ...]
    ligand_types: tuple[str, ...]
    relative_paths: bool = True

    def __post_init__(self) -> None:
        _validate_types(self.receptor_types, 20)
        _validate_types(self.ligand_types, 14)
        if not self.directory.is_absolute():
            raise ValueError("AutoGrid directory must be absolute.")
        if not isinstance(cast(object, self.relative_paths), bool):
            raise ValueError("AutoGrid relative_paths must be boolean.")
        if not self.relative_paths and "fld" in str(self.directory):
            raise ValueError("Legacy AutoGrid directory must not contain 'fld'.")
        for path in (self.gpf, self.receptor, self.ligand, *self.output_paths):
            self.native_reference(path)

    def native_reference(self, path: Path) -> str:
        """Exact native token, distinct from the absolute artifact location.

        Absolute mode is retained for read-only replay of historical plans.
        New engine executions use only the generated local basenames.
        """
        if path.parent != self.directory:
            raise ValueError("AutoGrid artifact must be inside its plan directory.")
        if not self.relative_paths:
            return _legacy_path_token(path)
        token = path.name
        # Conservative bound for native fixed-size filename storage. These
        # generated names are far shorter than the observed 128-byte boundary.
        if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,62}", token) is None:
            raise ValueError("AutoGrid requires a short ASCII local filename.")
        return token

    @property
    def receptor(self) -> Path:
        return self.directory / "receptor.pdbqt"

    @property
    def ligand(self) -> Path:
        return self.directory / "ligand.pdbqt"

    @property
    def gpf(self) -> Path:
        return self.directory / "grid.gpf"

    @property
    def glg(self) -> Path:
        return self.directory / "grid.glg"

    @property
    def field(self) -> Path:
        return self.directory / "grid.maps.fld"

    @property
    def xyz(self) -> Path:
        return self.directory / "grid.maps.xyz"

    @property
    def maps(self) -> tuple[tuple[str, Path], ...]:
        return (
            *(
                (f"affinity_map:{atom}", self.directory / f"grid.{atom}.map")
                for atom in self.ligand_types
            ),
            ("electrostatic_map", self.directory / "grid.e.map"),
            ("desolvation_map", self.directory / "grid.d.map"),
        )

    @property
    def output_paths(self) -> tuple[Path, ...]:
        return (self.glg, self.field, self.xyz, *(path for _, path in self.maps))

    @property
    def gpf_text(self) -> str:
        """Native GPF, using exactly the plan's filename representation."""
        g = self.geometry
        return "\n".join(
            (
                "npts " + " ".join(map(str, g.npts)),
                f"gridfld {self.native_reference(self.field)}",
                f"spacing {g.spacing:.3f}",
                "receptor_types " + " ".join(self.receptor_types),
                "ligand_types " + " ".join(self.ligand_types),
                f"receptor {self.native_reference(self.receptor)}",
                "gridcenter " + " ".join(f"{v:.3f}" for v in g.center),
                "smooth 0.5",
                *(f"map {self.native_reference(path)}" for _, path in self.maps[:-2]),
                f"elecmap {self.native_reference(self.maps[-2][1])}",
                f"dsolvmap {self.native_reference(self.maps[-1][1])}",
                "dielectric -0.1465",
                "",
            )
        )


def _expected_headers(plan: AutoGridPlan) -> dict[str, tuple[str, ...]]:
    g = plan.geometry
    return {
        "GRID_PARAMETER_FILE": (plan.native_reference(plan.gpf),),
        "GRID_DATA_FILE": (plan.native_reference(plan.field),),
        "MACROMOLECULE": (plan.native_reference(plan.receptor),),
        "SPACING": (f"{g.spacing:.3f}",),
        "NELEMENTS": tuple(map(str, g.npts)),
        "CENTER": tuple(f"{v:.3f}" for v in g.center),
    }


def _check_header(tokens: list[str], key: str, expected: tuple[str, ...]) -> None:
    if not tokens or tokens[0] != key or tuple(tokens[1:]) != expected:
        raise ValueError(f"Invalid AutoGrid {key} header: {tokens!r}.")


def validate_autogrid_map(path: Path, plan: AutoGridPlan) -> None:
    """Validate the six native headers and every float32-representable energy."""
    with path.open(encoding="ascii") as stream:
        for key, expected in _expected_headers(plan).items():
            _check_header(stream.readline().split(), key, expected)
        count = 0
        expected_count = plan.geometry.sample_count
        for line in stream:
            fields = line.split()
            if len(fields) != 1:
                raise ValueError(f"Invalid energy row in {path.name}.")
            energy = float(fields[0])
            if not math.isfinite(energy) or abs(energy) > 3.4028234663852886e38:
                raise ValueError(f"Non-finite or out-of-range energy in {path.name}.")
            count += 1
            if count > expected_count:
                raise ValueError(f"Too many energy values in {path.name}.")
        if count != expected_count:
            raise ValueError(f"Incorrect energy count in {path.name}: {count}.")


def validate_autogrid_field(plan: AutoGridPlan) -> None:
    """Check native AVS geometry, component order and coordinate references."""
    headers = _expected_headers(plan)
    del headers["GRID_DATA_FILE"]
    seen: set[str] = set()
    properties: dict[str, str] = {}
    variables: list[str] = []
    coordinates: list[str] = []
    for line in plan.field.read_text(encoding="ascii").splitlines():
        if line.startswith("#"):
            tokens = line[1:].split()
            if tokens and tokens[0] in headers:
                key = tokens[0]
                if key in seen:
                    raise ValueError(f"Duplicate field header {key}.")
                _check_header(tokens, key, headers[key])
                seen.add(key)
            continue
        body = line.split("#", 1)[0].strip()
        if not body:
            continue
        if body.startswith("variable "):
            variables.append(" ".join(body.split()))
        elif body.startswith("coord "):
            coordinates.append(" ".join(body.split()))
        elif "=" in body:
            key, value = map(str.strip, body.split("=", 1))
            if key == "label":
                continue  # Display labels are not engine input identities.
            if key in properties:
                raise ValueError(f"Duplicate field property {key}.")
            properties[key] = value
        else:
            raise ValueError(f"Unknown AVS field record: {body!r}.")
    expected_properties = {
        "ndim": "3",
        "nspace": "3",
        "data": "float",
        "field": "uniform",
        "veclen": str(len(plan.maps)),
        **{f"dim{i}": str(n + 1) for i, n in enumerate(plan.geometry.npts, 1)},
    }
    if seen != set(headers) or properties != expected_properties:
        raise ValueError(
            "AutoGrid field geometry or component count differs from plan."
        )
    if variables != [
        f"variable {i} file={plan.native_reference(path)} filetype=ascii skip=6"
        for i, (_, path) in enumerate(plan.maps, 1)
    ]:
        raise ValueError("AutoGrid field map references differ from plan.")
    if coordinates != [
        f"coord {i} file={plan.native_reference(plan.xyz)} filetype=ascii "
        f"offset={2 * (i - 1)}"
        for i in range(1, 4)
    ]:
        raise ValueError("AutoGrid field coordinate references differ from plan.")
    rows = plan.xyz.read_text(encoding="ascii").splitlines()
    if len(rows) != 3:
        raise ValueError("Invalid AutoGrid XYZ extrema row count.")
    for row, center, size in zip(
        rows, plan.geometry.center, plan.geometry.size, strict=True
    ):
        values = tuple(map(float, row.split()))
        expected = (center - size / 2, center + size / 2)
        if len(values) != 2 or not all(
            math.isclose(value, target, rel_tol=0, abs_tol=0.000501)
            for value, target in zip(values, expected, strict=True)
        ):
            raise ValueError("AutoGrid XYZ extrema differ from plan.")
