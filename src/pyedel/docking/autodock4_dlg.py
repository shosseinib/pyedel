"""Pure, source-faithful parsing contracts for AutoDock4 DLG analysis output."""

import math
import re
from dataclasses import dataclass, field
from typing import Literal

from pyedel.docking._validation import has_runtime_type


__all__ = [
    "AutoDock4DlgAtom",
    "AutoDock4DlgRun",
    "AutoDock4DlgRunAtom",
    "AutoDock4DlgClusterSummary",
    "AutoDock4DlgConformation",
    "AutoDock4DlgEnergyBreakdown",
    "AutoDock4DlgEstimatedConstant",
    "AutoDock4DlgOutput",
    "AutoDock4DlgParseError",
    "AutoDock4DlgRmsdEntry",
    "AutoDock4DlgState",
    "parse_autodock4_dlg",
    "parse_autodock4_all_runs",
]


type _SourceLine = tuple[int, str]
type _Vector3 = tuple[float, float, float]
type _Vector4 = tuple[float, float, float, float]

_FLOAT_TOKEN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
_VERSION_TOKEN = r"[0-9]+(?:\.[0-9]+){1,2}(?:[-+][A-Za-z0-9._-]+)?"
_BANNER_PATTERN = re.compile(
    r"\bAutoDock\s+[0-9.]+\s+Release\s+"
    rf"(?P<version>{_VERSION_TOKEN})\b",
    re.IGNORECASE,
)
_CLUSTER_HEADER_PATTERN = re.compile(
    r"Number of distinct conformational clusters found\s*=\s*(?P<clusters>\d+)"
    r",\s*out of\s*(?P<runs>\d+)\s+runs,",
    re.IGNORECASE,
)
_RMSD_TOLERANCE_PATTERN = re.compile(
    rf"Using an rmsd-tolerance of\s*(?P<value>{_FLOAT_TOKEN})\s*A\b",
    re.IGNORECASE,
)
_CLUSTER_ROW_PATTERN = re.compile(
    rf"^\s*(?P<rank>\d+)\s*\|\s*(?P<lowest>{_FLOAT_TOKEN})\s*\|\s*"
    rf"(?P<run>\d+)\s*\|\s*(?P<mean>{_FLOAT_TOKEN})\s*\|\s*"
    r"(?P<count>\d+)\s*\|"
)
_RMSD_ROW_PATTERN = re.compile(
    rf"^\s*(?P<rank>\d+)\s+(?P<subrank>\d+)\s+(?P<run>\d+)\s+"
    rf"(?P<energy>{_FLOAT_TOKEN})\s+(?P<cluster_rmsd>{_FLOAT_TOKEN})\s+"
    rf"(?P<reference_rmsd>{_FLOAT_TOKEN})\s+RANKING\s*$",
    re.IGNORECASE,
)
_MODEL_PATTERN = re.compile(r"^\s*MODEL\s+(?P<number>\d+)\s*$")
_USER_INTEGER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "run_number",
        re.compile(r"^USER\s+Run\s*=\s*(?P<value>\d+)\s*$", re.IGNORECASE),
    ),
    (
        "cluster_rank",
        re.compile(
            r"^USER\s+Cluster Rank\s*=\s*(?P<value>\d+)\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "cluster_size",
        re.compile(
            r"^USER\s+Number of conformations in this cluster\s*=\s*"
            r"(?P<value>\d+)\s*$",
            re.IGNORECASE,
        ),
    ),
)
_REFERENCE_RMSD_PATTERN = re.compile(
    rf"^USER\s+RMSD from reference structure\s*=\s*"
    rf"(?P<value>{_FLOAT_TOKEN})\s*A\s*$",
    re.IGNORECASE,
)
_ENERGY_PATTERN = re.compile(
    rf"^USER\s+(?P<label>.+?)\s*=\s*(?P<value>{_FLOAT_TOKEN})\s+kcal/mol\b",
    re.IGNORECASE,
)
_CONSTANT_PATTERN = re.compile(
    rf"^USER\s+Estimated\s+(?P<kind>Inhibition|Dissociation)\s+Constant,\s*"
    rf"K[di]\s*=\s*(?P<value>{_FLOAT_TOKEN})\s+(?P<unit>[A-Za-z]+)"
    rf"(?:\s+\([^)]*\))?\s+\[Temperature\s*=\s*"
    rf"(?P<temperature>{_FLOAT_TOKEN})\s*K\]\s*$",
    re.IGNORECASE,
)
_DPF_PATTERN = re.compile(r"^USER\s+DPF\s*=\s*(?P<value>.+?)\s*$", re.IGNORECASE)
_NEWDPF_PATTERN = re.compile(
    r"^USER\s+NEWDPF\s+(?P<key>\S+)\s+(?P<value>.*?)\s*$",
    re.IGNORECASE,
)
_ATOM_PREFIX_PATTERN = re.compile(
    r"^(?P<record>ATOM|HETATM)\s+(?P<serial>\d+)\s+", re.IGNORECASE
)


class AutoDock4DlgParseError(ValueError):
    """Malformed, unsupported, or internally inconsistent AutoDock4 DLG output."""


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgClusterSummary:
    """One source-reported row from the AutoDock4 clustering histogram."""

    cluster_rank: int
    lowest_binding_energy: float
    representative_run: int
    mean_binding_energy: float
    cluster_size: int

    def __post_init__(self) -> None:
        """Validate one cluster-summary row without reinterpreting the score."""
        _positive_integer("cluster_rank", self.cluster_rank)
        _finite_number("lowest_binding_energy", self.lowest_binding_energy)
        _positive_integer("representative_run", self.representative_run)
        _finite_number("mean_binding_energy", self.mean_binding_energy)
        _positive_integer("cluster_size", self.cluster_size)


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgRmsdEntry:
    """One row from AutoDock4's source-reported RMSD table."""

    cluster_rank: int
    sub_rank: int
    run_number: int
    binding_energy: float
    cluster_rmsd: float
    reference_rmsd: float

    def __post_init__(self) -> None:
        """Validate rank and RMSD values while preserving distinct semantics."""
        _positive_integer("cluster_rank", self.cluster_rank)
        _positive_integer("sub_rank", self.sub_rank)
        _positive_integer("run_number", self.run_number)
        _finite_number("binding_energy", self.binding_energy)
        _nonnegative_number("cluster_rmsd", self.cluster_rmsd)
        _nonnegative_number("reference_rmsd", self.reference_rmsd)


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgEstimatedConstant:
    """AutoDock4-reported Ki or Kd estimate associated with one conformation."""

    kind: Literal["inhibition", "dissociation"]
    value: float
    unit: str
    temperature_kelvin: float

    def __post_init__(self) -> None:
        """Validate source-reported constant metadata without unit conversion."""
        if self.kind not in {"inhibition", "dissociation"}:
            raise ValueError("kind must be inhibition or dissociation.")
        _nonnegative_number("value", self.value)
        _clean_text("unit", self.unit)
        _positive_number("temperature_kelvin", self.temperature_kelvin)


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgEnergyBreakdown:
    """Source-native AutoDock4 binding-energy terms for one printed conformation."""

    estimated_free_energy_of_binding: float
    final_intermolecular_energy: float
    final_total_internal_energy: float
    torsional_free_energy: float
    unbound_system_energy: float
    vdw_hbond_desolv_energy: float | None = None
    electrostatic_energy: float | None = None
    moving_ligand_fixed_receptor: float | None = None
    moving_ligand_fixed_vdw_hbond_desolv: float | None = None
    moving_ligand_fixed_electrostatic: float | None = None
    moving_ligand_moving_receptor: float | None = None
    moving_ligand_moving_vdw_hbond_desolv: float | None = None
    moving_ligand_moving_electrostatic: float | None = None
    internal_energy_ligand: float | None = None
    internal_moving_fixed_receptor: float | None = None
    internal_moving_moving_receptor: float | None = None

    def __post_init__(self) -> None:
        """Validate finite engine-reported terms without cross-engine mapping."""
        required = (
            ("estimated_free_energy_of_binding", self.estimated_free_energy_of_binding),
            ("final_intermolecular_energy", self.final_intermolecular_energy),
            ("final_total_internal_energy", self.final_total_internal_energy),
            ("torsional_free_energy", self.torsional_free_energy),
            ("unbound_system_energy", self.unbound_system_energy),
        )
        tuple(map(lambda item: _finite_number(*item), required))
        optional = (
            ("vdw_hbond_desolv_energy", self.vdw_hbond_desolv_energy),
            ("electrostatic_energy", self.electrostatic_energy),
            ("moving_ligand_fixed_receptor", self.moving_ligand_fixed_receptor),
            (
                "moving_ligand_fixed_vdw_hbond_desolv",
                self.moving_ligand_fixed_vdw_hbond_desolv,
            ),
            (
                "moving_ligand_fixed_electrostatic",
                self.moving_ligand_fixed_electrostatic,
            ),
            ("moving_ligand_moving_receptor", self.moving_ligand_moving_receptor),
            (
                "moving_ligand_moving_vdw_hbond_desolv",
                self.moving_ligand_moving_vdw_hbond_desolv,
            ),
            (
                "moving_ligand_moving_electrostatic",
                self.moving_ligand_moving_electrostatic,
            ),
            ("internal_energy_ligand", self.internal_energy_ligand),
            (
                "internal_moving_fixed_receptor",
                self.internal_moving_fixed_receptor,
            ),
            (
                "internal_moving_moving_receptor",
                self.internal_moving_moving_receptor,
            ),
        )
        tuple(map(lambda item: _optional_finite_number(*item), optional))


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgState:
    """Source-reported NEWDPF state variables for one analyzed conformation."""

    dpf_path: str | None = None
    move_path: str | None = None
    about: _Vector3 | None = None
    translation: _Vector3 | None = None
    axis_angle: _Vector4 | None = None
    quaternion: _Vector4 | None = None
    dihedrals: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Validate source state variables without reconstructing geometry."""
        _optional_clean_text("dpf_path", self.dpf_path)
        _optional_clean_text("move_path", self.move_path)
        _optional_vector("about", self.about, 3)
        _optional_vector("translation", self.translation, 3)
        _optional_vector("axis_angle", self.axis_angle, 4)
        _optional_vector("quaternion", self.quaternion, 4)
        if not has_runtime_type(self.dihedrals, tuple):
            raise ValueError("dihedrals must be a tuple.")
        tuple(map(lambda value: _finite_number("dihedral", value), self.dihedrals))


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgAtom:
    """One analysis coordinate line without inferred chemistry or atom identity."""

    record_name: Literal["ATOM", "HETATM"]
    serial: int
    source_descriptor: str
    x: float
    y: float
    z: float
    vdw_hbond_desolv_energy: float
    electrostatic_energy: float
    partial_charge: float
    reference_rmsd: float

    def __post_init__(self) -> None:
        """Validate source coordinate and per-atom numeric fields."""
        if self.record_name not in {"ATOM", "HETATM"}:
            raise ValueError("record_name must be ATOM or HETATM.")
        _positive_integer("serial", self.serial)
        _clean_text("source_descriptor", self.source_descriptor)
        tuple(
            map(
                lambda item: _finite_number(*item),
                (
                    ("x", self.x),
                    ("y", self.y),
                    ("z", self.z),
                    ("vdw_hbond_desolv_energy", self.vdw_hbond_desolv_energy),
                    ("electrostatic_energy", self.electrostatic_energy),
                    ("partial_charge", self.partial_charge),
                ),
            )
        )
        _nonnegative_number("reference_rmsd", self.reference_rmsd)


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgConformation:
    """One analyzed AutoDock4 conformation printed between MODEL and ENDMDL."""

    model_number: int
    run_number: int
    cluster_rank: int
    cluster_size: int
    reference_rmsd: float
    energies: AutoDock4DlgEnergyBreakdown
    estimated_constant: AutoDock4DlgEstimatedConstant | None = None
    state: AutoDock4DlgState = field(default_factory=AutoDock4DlgState)
    atoms: tuple[AutoDock4DlgAtom, ...] = ()

    def __post_init__(self) -> None:
        """Validate analysis metadata while keeping run and cluster ranks distinct."""
        _positive_integer("model_number", self.model_number)
        _positive_integer("run_number", self.run_number)
        _positive_integer("cluster_rank", self.cluster_rank)
        _positive_integer("cluster_size", self.cluster_size)
        _nonnegative_number("reference_rmsd", self.reference_rmsd)
        if not has_runtime_type(self.energies, AutoDock4DlgEnergyBreakdown):
            raise ValueError("energies must be an AutoDock4DlgEnergyBreakdown.")
        if self.estimated_constant is not None and not has_runtime_type(
            self.estimated_constant,
            AutoDock4DlgEstimatedConstant,
        ):
            raise ValueError(
                "estimated_constant must be an AutoDock4DlgEstimatedConstant or None."
            )
        if not has_runtime_type(self.state, AutoDock4DlgState):
            raise ValueError("state must be an AutoDock4DlgState.")
        _validate_tuple_type("atoms", self.atoms, AutoDock4DlgAtom)
        serials = tuple(map(lambda atom: atom.serial, self.atoms))
        if len(set(serials)) != len(serials):
            raise ValueError("atoms must not contain duplicate serials.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgOutput:
    """Typed source order for supported AutoDock4 DLG analysis records."""

    engine_version: str | None
    cluster_count: int | None
    run_count: int | None
    rmsd_tolerance: float | None
    clusters: tuple[AutoDock4DlgClusterSummary, ...]
    rmsd_entries: tuple[AutoDock4DlgRmsdEntry, ...]
    conformations: tuple[AutoDock4DlgConformation, ...]

    def __post_init__(self) -> None:
        """Validate cross-section identities without constructing PyEDEL results."""
        _optional_clean_text("engine_version", self.engine_version)
        if self.cluster_count is not None:
            _positive_integer("cluster_count", self.cluster_count)
        if self.run_count is not None:
            _positive_integer("run_count", self.run_count)
        if self.rmsd_tolerance is not None:
            _positive_number("rmsd_tolerance", self.rmsd_tolerance)
        _validate_tuple_type("clusters", self.clusters, AutoDock4DlgClusterSummary)
        _validate_tuple_type("rmsd_entries", self.rmsd_entries, AutoDock4DlgRmsdEntry)
        _validate_tuple_type(
            "conformations", self.conformations, AutoDock4DlgConformation
        )

        cluster_ranks = tuple(map(lambda row: row.cluster_rank, self.clusters))
        if len(set(cluster_ranks)) != len(cluster_ranks):
            raise ValueError("clusters must not contain duplicate cluster ranks.")
        if self.cluster_count is not None and self.clusters:
            if self.cluster_count != len(self.clusters):
                raise ValueError("cluster_count must match parsed cluster rows.")

        rmsd_keys = tuple(
            map(lambda row: (row.cluster_rank, row.sub_rank), self.rmsd_entries)
        )
        if len(set(rmsd_keys)) != len(rmsd_keys):
            raise ValueError("rmsd_entries must not contain duplicate rank pairs.")
        rmsd_runs = tuple(map(lambda row: row.run_number, self.rmsd_entries))
        if len(set(rmsd_runs)) != len(rmsd_runs):
            raise ValueError("rmsd_entries must not contain duplicate run numbers.")
        if self.run_count is not None and self.rmsd_entries:
            if self.run_count != len(self.rmsd_entries):
                raise ValueError("run_count must match parsed RMSD-table rows.")

        conformation_runs = tuple(map(lambda item: item.run_number, self.conformations))
        if len(set(conformation_runs)) != len(conformation_runs):
            raise ValueError("conformations must not contain duplicate run numbers.")

        if not (self.clusters or self.rmsd_entries or self.conformations):
            raise ValueError(
                "A parsed DLG must contain supported analysis result records."
            )


def _clean_text(field_name: str, value: str) -> None:
    if not has_runtime_type(value, str) or not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be non-empty text without surrounding whitespace."
        )


def _optional_clean_text(field_name: str, value: str | None) -> None:
    if value is not None:
        _clean_text(field_name, value)


def _integer(field_name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer.")
    return value


def _positive_integer(field_name: str, value: object) -> int:
    converted = _integer(field_name, value)
    if converted <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return converted


def _finite_number(field_name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite real number.")
    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{field_name} must be a finite real number.")
    return converted


def _optional_finite_number(field_name: str, value: float | None) -> None:
    if value is not None:
        _finite_number(field_name, value)


def _nonnegative_number(field_name: str, value: object) -> float:
    converted = _finite_number(field_name, value)
    if converted < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return converted


def _positive_number(field_name: str, value: object) -> float:
    converted = _finite_number(field_name, value)
    if converted <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return converted


def _optional_vector(
    field_name: str, value: tuple[float, ...] | None, size: int
) -> None:
    if value is None:
        return
    if not has_runtime_type(value, tuple) or len(value) != size:
        raise ValueError(f"{field_name} must be a {size}-value tuple or None.")
    tuple(map(lambda item: _finite_number(field_name, item), value))


def _validate_tuple_type(
    field_name: str, value: tuple[object, ...], expected: type
) -> None:
    if not has_runtime_type(value, tuple):
        raise ValueError(f"{field_name} must be a tuple.")
    if not all(map(lambda item: isinstance(item, expected), value)):
        raise ValueError(f"Every {field_name} item must be a {expected.__name__}.")


def _parse_error(line_number: int, message: str) -> AutoDock4DlgParseError:
    return AutoDock4DlgParseError(f"Line {line_number}: {message}")


def _parse_float(line_number: int, field_name: str, value: str) -> float:
    try:
        converted = float(value)
    except ValueError as exc:
        raise _parse_error(line_number, f"{field_name} must be numeric.") from exc
    if not math.isfinite(converted):
        raise _parse_error(line_number, f"{field_name} must be finite.")
    return converted


def _parse_positive_int(line_number: int, field_name: str, value: str) -> int:
    try:
        converted = int(value)
    except ValueError as exc:
        raise _parse_error(line_number, f"{field_name} must be an integer.") from exc
    if converted <= 0:
        raise _parse_error(line_number, f"{field_name} must be positive.")
    return converted


def _single_optional_match(
    lines: tuple[_SourceLine, ...],
    pattern: re.Pattern[str],
    field_name: str,
) -> tuple[int, re.Match[str]] | None:
    matches = tuple(
        (line_number, match)
        for line_number, text in lines
        if (match := pattern.match(text.strip())) is not None
    )
    if len(matches) > 1:
        raise _parse_error(matches[1][0], f"multiple {field_name} records were found.")
    return matches[0] if matches else None


def _parse_cluster_rows(
    lines: tuple[_SourceLine, ...],
) -> tuple[AutoDock4DlgClusterSummary, ...]:
    rows: list[AutoDock4DlgClusterSummary] = []
    in_histogram = False
    for line_number, text in lines:
        stripped = text.strip()
        if stripped == "CLUSTERING HISTOGRAM":
            in_histogram = True
            continue
        if stripped == "RMSD TABLE":
            in_histogram = False
        if not in_histogram:
            continue
        match = _CLUSTER_ROW_PATTERN.match(text)
        if match is None:
            continue
        rows.append(
            AutoDock4DlgClusterSummary(
                cluster_rank=_parse_positive_int(
                    line_number, "cluster_rank", match["rank"]
                ),
                lowest_binding_energy=_parse_float(
                    line_number, "lowest_binding_energy", match["lowest"]
                ),
                representative_run=_parse_positive_int(
                    line_number, "representative_run", match["run"]
                ),
                mean_binding_energy=_parse_float(
                    line_number, "mean_binding_energy", match["mean"]
                ),
                cluster_size=_parse_positive_int(
                    line_number, "cluster_size", match["count"]
                ),
            )
        )
    return tuple(rows)


def _parse_rmsd_rows(
    lines: tuple[_SourceLine, ...],
) -> tuple[AutoDock4DlgRmsdEntry, ...]:
    return tuple(
        AutoDock4DlgRmsdEntry(
            cluster_rank=_parse_positive_int(
                line_number, "cluster_rank", match["rank"]
            ),
            sub_rank=_parse_positive_int(line_number, "sub_rank", match["subrank"]),
            run_number=_parse_positive_int(line_number, "run_number", match["run"]),
            binding_energy=_parse_float(line_number, "binding_energy", match["energy"]),
            cluster_rmsd=_parse_nonnegative_float(
                line_number, "cluster_rmsd", match["cluster_rmsd"]
            ),
            reference_rmsd=_parse_nonnegative_float(
                line_number, "reference_rmsd", match["reference_rmsd"]
            ),
        )
        for line_number, text in lines
        if (match := _RMSD_ROW_PATTERN.match(text)) is not None
    )


def _parse_nonnegative_float(line_number: int, field_name: str, value: str) -> float:
    converted = _parse_float(line_number, field_name, value)
    if converted < 0:
        raise _parse_error(line_number, f"{field_name} must be non-negative.")
    return converted


def _analysis_model_blocks(
    lines: tuple[_SourceLine, ...],
) -> tuple[tuple[int, int, tuple[_SourceLine, ...]], ...]:
    blocks: list[tuple[int, int, tuple[_SourceLine, ...]]] = []
    active_number: int | None = None
    active_line: int | None = None
    active_lines: list[_SourceLine] = []
    for line_number, text in lines:
        match = _MODEL_PATTERN.match(text)
        if match is not None:
            if active_number is not None:
                raise _parse_error(
                    line_number, "encountered MODEL before the previous ENDMDL."
                )
            active_number = _parse_positive_int(
                line_number, "model_number", match["number"]
            )
            active_line = line_number
            active_lines = []
            continue
        if active_number is not None:
            if text.strip() == "ENDMDL":
                assert active_line is not None
                blocks.append((active_line, active_number, tuple(active_lines)))
                active_number = None
                active_line = None
                active_lines = []
            else:
                active_lines.append((line_number, text))
    if active_number is not None:
        assert active_line is not None
        raise _parse_error(active_line, "MODEL block is missing ENDMDL.")
    return tuple(blocks)


def _required_user_integer(
    lines: tuple[_SourceLine, ...], field_name: str, pattern: re.Pattern[str]
) -> int:
    matched = _single_optional_match(lines, pattern, field_name)
    if matched is None:
        first_line = lines[0][0] if lines else 1
        raise _parse_error(first_line, f"analysis MODEL is missing {field_name}.")
    line_number, match = matched
    return _parse_positive_int(line_number, field_name, match["value"])


def _required_reference_rmsd(lines: tuple[_SourceLine, ...]) -> float:
    matched = _single_optional_match(lines, _REFERENCE_RMSD_PATTERN, "reference RMSD")
    if matched is None:
        first_line = lines[0][0] if lines else 1
        raise _parse_error(first_line, "analysis MODEL is missing reference RMSD.")
    line_number, match = matched
    return _parse_nonnegative_float(line_number, "reference_rmsd", match["value"])


def _energy_label(text: str) -> str:
    return " ".join(text.split()).casefold()


def _parse_energy_breakdown(
    lines: tuple[_SourceLine, ...],
) -> AutoDock4DlgEnergyBreakdown:
    values: dict[str, float] = {}
    subsection: Literal["fixed", "moving"] | None = None
    label_to_key = {
        "estimated free energy of binding": "estimated_free_energy_of_binding",
        "(1) final intermolecular energy": "final_intermolecular_energy",
        "(2) final total internal energy": "final_total_internal_energy",
        "(3) torsional free energy": "torsional_free_energy",
        "internal energy ligand": "internal_energy_ligand",
        "internal moving-fixed receptor": "internal_moving_fixed_receptor",
        "internal moving-moving receptor": "internal_moving_moving_receptor",
    }
    for line_number, text in lines:
        match = _ENERGY_PATTERN.match(text.strip())
        if match is None:
            continue
        label = _energy_label(match["label"])
        value = _parse_float(line_number, label, match["value"])
        if label.startswith("(4) unbound system's energy"):
            key = "unbound_system_energy"
        elif label == "moving ligand-fixed receptor":
            key = "moving_ligand_fixed_receptor"
            subsection = "fixed"
        elif label == "moving ligand-moving receptor":
            key = "moving_ligand_moving_receptor"
            subsection = "moving"
        elif label == "vdw + hbond + desolv energy":
            key = (
                "moving_ligand_fixed_vdw_hbond_desolv"
                if subsection == "fixed"
                else "moving_ligand_moving_vdw_hbond_desolv"
                if subsection == "moving"
                else "vdw_hbond_desolv_energy"
            )
        elif label == "electrostatic energy":
            key = (
                "moving_ligand_fixed_electrostatic"
                if subsection == "fixed"
                else "moving_ligand_moving_electrostatic"
                if subsection == "moving"
                else "electrostatic_energy"
            )
        else:
            key = label_to_key.get(label)
            if key is None:
                continue
        if key in values:
            raise _parse_error(line_number, f"duplicate energy term {label!r}.")
        values[key] = value

    required = (
        "estimated_free_energy_of_binding",
        "final_intermolecular_energy",
        "final_total_internal_energy",
        "torsional_free_energy",
        "unbound_system_energy",
    )
    missing = tuple(filter(lambda key: key not in values, required))
    if missing:
        first_line = lines[0][0] if lines else 1
        raise _parse_error(
            first_line, f"analysis MODEL is missing energy terms: {', '.join(missing)}."
        )
    return AutoDock4DlgEnergyBreakdown(**values)  # type: ignore[arg-type]


def _parse_estimated_constant(
    lines: tuple[_SourceLine, ...],
) -> AutoDock4DlgEstimatedConstant | None:
    matched = _single_optional_match(lines, _CONSTANT_PATTERN, "estimated constant")
    if matched is None:
        return None
    line_number, match = matched
    kind: Literal["inhibition", "dissociation"] = (
        "inhibition" if match["kind"].casefold() == "inhibition" else "dissociation"
    )
    return AutoDock4DlgEstimatedConstant(
        kind=kind,
        value=_parse_nonnegative_float(
            line_number, "estimated_constant", match["value"]
        ),
        unit=match["unit"],
        temperature_kelvin=_parse_positive_float(
            line_number, "temperature_kelvin", match["temperature"]
        ),
    )


def _parse_positive_float(line_number: int, field_name: str, value: str) -> float:
    converted = _parse_float(line_number, field_name, value)
    if converted <= 0:
        raise _parse_error(line_number, f"{field_name} must be positive.")
    return converted


def _parse_numeric_vector(
    line_number: int, field_name: str, text: str, size: int
) -> tuple[float, ...]:
    tokens = tuple(text.split())
    if len(tokens) != size:
        raise _parse_error(
            line_number, f"{field_name} must contain exactly {size} numeric values."
        )
    return tuple(
        map(lambda token: _parse_float(line_number, field_name, token), tokens)
    )


def _parse_state(lines: tuple[_SourceLine, ...]) -> AutoDock4DlgState:
    dpf_path: str | None = None
    move_path: str | None = None
    about: _Vector3 | None = None
    translation: _Vector3 | None = None
    axis_angle: _Vector4 | None = None
    quaternion: _Vector4 | None = None
    dihedrals: tuple[float, ...] = ()
    for line_number, text in lines:
        stripped = text.strip()
        dpf_match = _DPF_PATTERN.match(stripped)
        if dpf_match is not None:
            if dpf_path is not None:
                raise _parse_error(
                    line_number, "multiple DPF records were found in one MODEL."
                )
            dpf_path = dpf_match["value"].strip()
            continue
        match = _NEWDPF_PATTERN.match(stripped)
        if match is None:
            continue
        key = match["key"].casefold()
        raw = match["value"].strip()
        if key == "move":
            if move_path is not None:
                raise _parse_error(
                    line_number, "multiple NEWDPF move records were found."
                )
            move_path = raw
        elif key == "about":
            about = _vector3(line_number, "about", raw)
        elif key == "tran0":
            translation = _vector3(line_number, "translation", raw)
        elif key == "axisangle0":
            axis_angle = _vector4(line_number, "axis_angle", raw)
        elif key == "quaternion0":
            quaternion = _vector4(line_number, "quaternion", raw)
        elif key == "dihe0":
            dihedrals = (
                _parse_numeric_vector(line_number, "dihedrals", raw, len(raw.split()))
                if raw
                else ()
            )
    return AutoDock4DlgState(
        dpf_path=dpf_path,
        move_path=move_path,
        about=about,
        translation=translation,
        axis_angle=axis_angle,
        quaternion=quaternion,
        dihedrals=dihedrals,
    )


def _vector3(line_number: int, field_name: str, text: str) -> _Vector3:
    values = _parse_numeric_vector(line_number, field_name, text, 3)
    return (values[0], values[1], values[2])


def _vector4(line_number: int, field_name: str, text: str) -> _Vector4:
    values = _parse_numeric_vector(line_number, field_name, text, 4)
    return (values[0], values[1], values[2], values[3])


def _parse_atom(line_number: int, text: str) -> AutoDock4DlgAtom | None:
    prefix = _ATOM_PREFIX_PATTERN.match(text)
    if prefix is None:
        return None
    tokens = tuple(text.split())
    if len(tokens) < 10:
        raise _parse_error(line_number, "analysis ATOM/HETATM record is incomplete.")
    numeric_tokens = tokens[-7:]
    descriptor_tokens = tokens[2:-7]
    if not descriptor_tokens:
        raise _parse_error(
            line_number, "analysis ATOM/HETATM record has no source descriptor."
        )
    numbers = tuple(
        _parse_float(line_number, "analysis atom numeric field", token)
        for token in numeric_tokens
    )
    if numbers[6] < 0:
        raise _parse_error(
            line_number, "analysis atom reference RMSD must be non-negative."
        )
    return AutoDock4DlgAtom(
        record_name=prefix["record"].upper(),  # type: ignore[arg-type]
        serial=_parse_positive_int(line_number, "serial", prefix["serial"]),
        source_descriptor=" ".join(descriptor_tokens),
        x=numbers[0],
        y=numbers[1],
        z=numbers[2],
        vdw_hbond_desolv_energy=numbers[3],
        electrostatic_energy=numbers[4],
        partial_charge=numbers[5],
        reference_rmsd=numbers[6],
    )


def _parse_conformation(
    model_line: int, model_number: int, lines: tuple[_SourceLine, ...]
) -> AutoDock4DlgConformation:
    patterns = dict(_USER_INTEGER_PATTERNS)
    run_number = _required_user_integer(lines, "run_number", patterns["run_number"])
    cluster_rank = _required_user_integer(
        lines, "cluster_rank", patterns["cluster_rank"]
    )
    cluster_size = _required_user_integer(
        lines, "cluster_size", patterns["cluster_size"]
    )
    reference_rmsd = _required_reference_rmsd(lines)
    atoms = tuple(
        atom
        for line_number, text in lines
        if (atom := _parse_atom(line_number, text)) is not None
    )
    if atoms and any(
        abs(atom.reference_rmsd - reference_rmsd) > 0.0005 for atom in atoms
    ):
        raise _parse_error(
            model_line, "atom-level RMSD values disagree with MODEL reference RMSD."
        )
    return AutoDock4DlgConformation(
        model_number=model_number,
        run_number=run_number,
        cluster_rank=cluster_rank,
        cluster_size=cluster_size,
        reference_rmsd=reference_rmsd,
        energies=_parse_energy_breakdown(lines),
        estimated_constant=_parse_estimated_constant(lines),
        state=_parse_state(lines),
        atoms=atoms,
    )


def _cross_validate_sections(output: AutoDock4DlgOutput) -> None:
    rmsd_by_run = {row.run_number: row for row in output.rmsd_entries}
    cluster_by_rank = {row.cluster_rank: row for row in output.clusters}
    for row in output.clusters:
        rmsd = rmsd_by_run.get(row.representative_run)
        if rmsd is not None and (
            rmsd.cluster_rank != row.cluster_rank or rmsd.sub_rank != 1
        ):
            raise AutoDock4DlgParseError(
                "Clustering histogram representative run disagrees with RMSD table."
            )
    for conformation in output.conformations:
        rmsd = rmsd_by_run.get(conformation.run_number)
        if rmsd is not None and rmsd.cluster_rank != conformation.cluster_rank:
            raise AutoDock4DlgParseError(
                "Analysis MODEL cluster rank disagrees with RMSD table."
            )
        cluster = cluster_by_rank.get(conformation.cluster_rank)
        if cluster is not None and cluster.cluster_size != conformation.cluster_size:
            raise AutoDock4DlgParseError(
                "Analysis MODEL cluster size disagrees with clustering histogram."
            )


def parse_autodock4_dlg(text: str) -> AutoDock4DlgOutput:
    """Parse supported AutoDock4 analysis sections without constructing PyEDEL poses."""
    if not has_runtime_type(text, str):
        raise AutoDock4DlgParseError("DLG input must be text.")
    lines: tuple[_SourceLine, ...] = tuple(enumerate(text.splitlines(), start=1))
    if not lines:
        raise AutoDock4DlgParseError("DLG input must not be empty.")

    banner_versions = tuple(
        dict.fromkeys(
            match["version"]
            for _, line in lines
            if (match := _BANNER_PATTERN.search(line)) is not None
        )
    )
    if len(banner_versions) > 1:
        raise AutoDock4DlgParseError(
            "DLG contains conflicting AutoDock release banners."
        )

    header_matches = tuple(
        (line_number, match)
        for line_number, line in lines
        for match in (_CLUSTER_HEADER_PATTERN.search(line),)
        if match is not None
    )
    if len(header_matches) > 1:
        raise _parse_error(
            header_matches[1][0], "multiple clustering summary headers were found."
        )
    cluster_count: int | None = None
    run_count: int | None = None
    if header_matches:
        line_number, header = header_matches[0]
        cluster_count = _parse_positive_int(
            line_number, "cluster_count", header["clusters"]
        )
        run_count = _parse_positive_int(line_number, "run_count", header["runs"])

    tolerance_matches = tuple(
        (line_number, match)
        for line_number, line in lines
        for match in (_RMSD_TOLERANCE_PATTERN.search(line),)
        if match is not None
    )
    if len(tolerance_matches) > 1:
        raise _parse_error(
            tolerance_matches[1][0], "multiple RMSD-tolerance records were found."
        )
    rmsd_tolerance = None
    if tolerance_matches:
        line_number, tolerance = tolerance_matches[0]
        rmsd_tolerance = _parse_positive_float(
            line_number, "rmsd_tolerance", tolerance["value"]
        )

    conformations = tuple(
        _parse_conformation(model_line, model_number, block_lines)
        for model_line, model_number, block_lines in _analysis_model_blocks(lines)
    )
    try:
        output = AutoDock4DlgOutput(
            engine_version=banner_versions[0] if banner_versions else None,
            cluster_count=cluster_count,
            run_count=run_count,
            rmsd_tolerance=rmsd_tolerance,
            clusters=_parse_cluster_rows(lines),
            rmsd_entries=_parse_rmsd_rows(lines),
            conformations=conformations,
        )
    except ValueError as exc:
        raise AutoDock4DlgParseError(str(exc)) from exc
    _cross_validate_sections(output)
    return output


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgRunAtom:
    """One typed atom in a DOCKED model, in the engine's Cartesian frame."""

    serial: int
    source_descriptor: str
    atom_type: str
    x: float
    y: float
    z: float
    partial_charge: float


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4DlgRun:
    """One final search-run pose, not necessarily a cluster representative."""

    model_number: int
    ranking: AutoDock4DlgRmsdEntry
    energies: AutoDock4DlgEnergyBreakdown
    atoms: tuple[AutoDock4DlgRunAtom, ...]

    @property
    def run_number(self) -> int:
        return self.ranking.run_number


def _pdbqt_run_atoms(lines: tuple[_SourceLine, ...]) -> tuple[AutoDock4DlgRunAtom, ...]:
    """Parse native PDBQT fields, not the differently formatted analysis atoms."""
    atoms: list[AutoDock4DlgRunAtom] = []
    for number, line in lines:
        if line[:6].strip() not in {"ATOM", "HETATM"}:
            continue
        if len(line.rstrip()) < 78 or not line[77:].strip():
            raise _parse_error(number, "incomplete PDBQT atom record.")
        atom_type = line[77:].strip()
        if len(atom_type.split()) != 1:
            raise _parse_error(number, "invalid PDBQT atom type.")
        atoms.append(
            AutoDock4DlgRunAtom(
                serial=_parse_positive_int(number, "atom serial", line[6:11].strip()),
                source_descriptor=" ".join(line[11:30].split()),
                atom_type=atom_type,
                x=_parse_float(number, "x", line[30:38].strip()),
                y=_parse_float(number, "y", line[38:46].strip()),
                z=_parse_float(number, "z", line[46:54].strip()),
                partial_charge=_parse_float(number, "charge", line[70:76].strip()),
            )
        )
    if not atoms or len({atom.serial for atom in atoms}) != len(atoms):
        raise AutoDock4DlgParseError("PDBQT atoms must be nonempty and serial-unique.")
    return tuple(atoms)


def _run_atom_identity(atom: AutoDock4DlgRunAtom) -> tuple[int, str, str, float]:
    return atom.serial, atom.source_descriptor, atom.atom_type, atom.partial_charge


def _run_atom_geometry(
    atom: AutoDock4DlgRunAtom | AutoDock4DlgAtom,
) -> tuple[int, str, float, float, float]:
    return atom.serial, atom.source_descriptor, atom.x, atom.y, atom.z


def parse_autodock4_all_runs(
    text: str, *, ligand_pdbqt: str, expected_run_count: int
) -> tuple[AutoDock4DlgRun, ...]:
    """Read and validate rigid-receptor DOCKED models in source run-number order.

    The supplied PDBQT must be the exact ligand used by the execution (trailing
    whitespace and newline conventions are immaterial to the echo comparison).
    The caller must bind the execution's verified Cartesian frame and chemical
    atom map before computing experimental RMSD. Native DLG reference RMSD is
    kept separately in the ranking record and is not experimental RMSD.
    """
    _positive_integer("expected_run_count", expected_run_count)
    analysis = parse_autodock4_dlg(text)
    if analysis.run_count != expected_run_count:
        raise AutoDock4DlgParseError("DLG run count disagrees with the execution plan.")
    expected_runs = set(range(1, expected_run_count + 1))
    rankings = {row.run_number: row for row in analysis.rmsd_entries}
    if set(rankings) != expected_runs:
        raise AutoDock4DlgParseError("RMSD table does not cover every expected run.")

    lines = tuple(enumerate(text.splitlines(), start=1))
    if any(line.startswith("INPUT-FLEXRES-PDBQT:") for _, line in lines):
        raise AutoDock4DlgParseError("Flexible-receptor DLGs are not supported.")
    echo = tuple(
        line.removeprefix("INPUT-LIGAND-PDBQT: ").rstrip()
        for _, line in lines
        if line.startswith("INPUT-LIGAND-PDBQT: ")
    )
    supplied = tuple(line.rstrip() for line in ligand_pdbqt.splitlines())
    if not echo or echo != supplied:
        raise AutoDock4DlgParseError("DLG ligand echo disagrees with supplied PDBQT.")
    input_atoms = _pdbqt_run_atoms(tuple(enumerate(supplied, start=1)))
    identities = tuple(map(_run_atom_identity, input_atoms))

    docked_lines = tuple(
        (number, line.removeprefix("DOCKED: "))
        for number, line in lines
        if line.startswith("DOCKED: ")
    )
    blocks = _analysis_model_blocks(docked_lines)
    if (
        len(blocks) != expected_run_count
        or sum(line.strip() == "ENDMDL" for _, line in docked_lines) != len(blocks)
        or len({number for _, number, _ in blocks}) != len(blocks)
    ):
        raise AutoDock4DlgParseError("Incomplete or duplicate DOCKED model blocks.")

    runs: dict[int, AutoDock4DlgRun] = {}
    run_pattern = dict(_USER_INTEGER_PATTERNS)["run_number"]
    for model_line, model_number, block in blocks:
        run = _required_user_integer(block, "run_number", run_pattern)
        if run not in rankings or run in runs:
            raise _parse_error(model_line, "unexpected or duplicate DOCKED run.")
        atoms = _pdbqt_run_atoms(block)
        if tuple(map(_run_atom_identity, atoms)) != identities:
            raise _parse_error(model_line, "DOCKED atom identity differs from input.")
        energies = _parse_energy_breakdown(block)
        ranking = rankings[run]
        if energies.estimated_free_energy_of_binding != ranking.binding_energy:
            raise _parse_error(model_line, "DOCKED score disagrees with RMSD table.")
        runs[run] = AutoDock4DlgRun(
            model_number=model_number, ranking=ranking, energies=energies, atoms=atoms
        )
    if set(runs) != expected_runs:
        raise AutoDock4DlgParseError("DOCKED models do not cover every expected run.")

    # Cross-check independently emitted analyzed models without changing the
    # legacy parser's representative semantics (write_all may emit more).
    representatives = {row.run_number for row in rankings.values() if row.sub_rank == 1}
    analyzed = {row.run_number for row in analysis.conformations}
    if not representatives <= analyzed or not analyzed <= expected_runs:
        raise AutoDock4DlgParseError("Analyzed models omit cluster representatives.")
    for row in analysis.conformations:
        native = runs[row.run_number]
        if (
            tuple(map(_run_atom_geometry, row.atoms))
            != tuple(map(_run_atom_geometry, native.atoms))
            or row.energies.estimated_free_energy_of_binding
            != native.ranking.binding_energy
        ):
            raise AutoDock4DlgParseError("Analyzed model disagrees with DOCKED model.")
    for cluster in analysis.clusters:
        members = tuple(
            row for row in rankings.values() if row.cluster_rank == cluster.cluster_rank
        )
        if {row.sub_rank for row in members} != set(range(1, cluster.cluster_size + 1)):
            raise AutoDock4DlgParseError("Cluster membership disagrees with histogram.")
    if {row.cluster_rank for row in rankings.values()} != {
        row.cluster_rank for row in analysis.clusters
    }:
        raise AutoDock4DlgParseError(
            "RMSD table and histogram have different clusters."
        )
    return tuple(runs[run] for run in sorted(runs))
