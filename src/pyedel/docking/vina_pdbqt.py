"""Pure parsing contracts for supported AutoDock Vina PDBQT pose output."""

import math
from dataclasses import dataclass
from typing import Literal

from pyedel.docking._validation import has_runtime_type


__all__ = [
    "VinaPdbqtAtom",
    "VinaPdbqtFlexibleResidue",
    "VinaPdbqtOutput",
    "VinaPdbqtParseError",
    "VinaPdbqtPose",
    "VinaPdbqtScore",
    "parse_vina_pdbqt",
]


type _SourceLine = tuple[int, str]
type _ModelBlock = tuple[int | None, tuple[_SourceLine, ...]]
type _ResidueIdentity = tuple[str, str | None, int]
type _VinaResultTriple = tuple[float, float, float]
type _ScoreTermName = Literal[
    "inter_plus_intra",
    "inter",
    "intra",
    "conf_independent",
    "unbound",
]

_SCORE_REMARK_PREFIXES: tuple[tuple[str, _ScoreTermName], ...] = (
    ("REMARK INTER + INTRA:", "inter_plus_intra"),
    ("REMARK CONF_INDEPENDENT:", "conf_independent"),
    ("REMARK INTER:", "inter"),
    ("REMARK INTRA:", "intra"),
    ("REMARK UNBOUND:", "unbound"),
)


class VinaPdbqtParseError(ValueError):
    """Malformed, unsupported, or inconsistent Vina PDBQT output."""


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaPdbqtAtom:
    """One source-faithful coordinate record from Vina PDBQT output."""

    record_name: Literal["ATOM", "HETATM"]
    serial: int
    atom_name: str
    residue_name: str
    chain_id: str | None
    residue_number: int | None
    x: float
    y: float
    z: float
    partial_charge: float
    autodock_type: str

    def __post_init__(self) -> None:
        """Validate parsed atom metadata without inferring chemistry."""
        if self.record_name not in {"ATOM", "HETATM"}:
            raise ValueError("record_name must be ATOM or HETATM.")

        _positive_integer("serial", self.serial)
        _clean_text("atom_name", self.atom_name)
        _clean_text("residue_name", self.residue_name)
        _optional_clean_text("chain_id", self.chain_id)
        _optional_integer("residue_number", self.residue_number)

        tuple(
            map(
                lambda item: _finite_number(*item),
                (
                    ("x", self.x),
                    ("y", self.y),
                    ("z", self.z),
                    ("partial_charge", self.partial_charge),
                ),
            )
        )
        _clean_text("autodock_type", self.autodock_type)


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaPdbqtScore:
    """Source-reported Vina pose score and optional component remarks."""

    affinity: float
    rmsd_lower_bound: float
    rmsd_upper_bound: float
    inter_plus_intra: float | None = None
    inter: float | None = None
    intra: float | None = None
    conf_independent: float | None = None
    unbound: float | None = None

    def __post_init__(self) -> None:
        """Validate finite source-reported score values without reinterpretation."""
        _finite_number("affinity", self.affinity)
        _nonnegative_number("rmsd_lower_bound", self.rmsd_lower_bound)
        _nonnegative_number("rmsd_upper_bound", self.rmsd_upper_bound)

        tuple(
            map(
                lambda item: _optional_finite_number(*item),
                (
                    ("inter_plus_intra", self.inter_plus_intra),
                    ("inter", self.inter),
                    ("intra", self.intra),
                    ("conf_independent", self.conf_independent),
                    ("unbound", self.unbound),
                ),
            )
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaPdbqtFlexibleResidue:
    """One flexible-receptor residue preserved separately from ligand atoms."""

    residue_name: str
    chain_id: str | None
    residue_number: int
    atoms: tuple[VinaPdbqtAtom, ...]

    def __post_init__(self) -> None:
        """Validate one parsed flexible-residue block."""
        _clean_text("residue_name", self.residue_name)
        _optional_clean_text("chain_id", self.chain_id)
        _integer("residue_number", self.residue_number)
        _validate_atom_tuple("atoms", self.atoms)

        if not self.atoms:
            raise ValueError("atoms must not be empty.")

        serials = tuple(map(lambda atom: atom.serial, self.atoms))
        if len(set(serials)) != len(serials):
            raise ValueError(
                "A flexible residue must not contain duplicate atom serials."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaPdbqtPose:
    """One single-ligand Vina pose before PyEDEL identity construction."""

    model_number: int | None
    score: VinaPdbqtScore | None
    ligand_atoms: tuple[VinaPdbqtAtom, ...]
    flexible_residues: tuple[VinaPdbqtFlexibleResidue, ...] = ()

    def __post_init__(self) -> None:
        """Validate source pose boundaries without assigning PyEDEL identities."""
        if self.model_number is not None:
            _positive_integer("model_number", self.model_number)

        if self.score is not None and not has_runtime_type(self.score, VinaPdbqtScore):
            raise ValueError("score must be a VinaPdbqtScore or None.")

        _validate_atom_tuple("ligand_atoms", self.ligand_atoms)
        if not self.ligand_atoms:
            raise ValueError("ligand_atoms must not be empty.")

        ligand_serials = tuple(map(lambda atom: atom.serial, self.ligand_atoms))
        if len(set(ligand_serials)) != len(ligand_serials):
            raise ValueError("ligand_atoms must not contain duplicate atom serials.")

        if not has_runtime_type(self.flexible_residues, tuple):
            raise ValueError("flexible_residues must be a tuple.")

        if not all(
            map(
                lambda residue: has_runtime_type(
                    residue,
                    VinaPdbqtFlexibleResidue,
                ),
                self.flexible_residues,
            )
        ):
            raise ValueError(
                "Every flexible_residues item must be a VinaPdbqtFlexibleResidue."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaPdbqtOutput:
    """Parsed source order for one supported single-ligand Vina output."""

    poses: tuple[VinaPdbqtPose, ...]

    def __post_init__(self) -> None:
        """Validate model-block consistency across one parsed output."""
        if not has_runtime_type(self.poses, tuple):
            raise ValueError("poses must be a tuple.")

        if not self.poses:
            raise ValueError("poses must not be empty.")

        if not all(map(lambda pose: has_runtime_type(pose, VinaPdbqtPose), self.poses)):
            raise ValueError("Every poses item must be a VinaPdbqtPose.")

        model_numbers = tuple(map(lambda pose: pose.model_number, self.poses))
        wrapped = tuple(filter(lambda value: value is not None, model_numbers))

        if wrapped and len(wrapped) != len(model_numbers):
            raise ValueError("One output cannot mix MODEL-wrapped and unwrapped poses.")

        if not wrapped and len(self.poses) != 1:
            raise ValueError("An unwrapped Vina output must contain exactly one pose.")

        if len(set(wrapped)) != len(wrapped):
            raise ValueError("MODEL numbers must be unique within one output.")


def _clean_text(field_name: str, value: str) -> None:
    """Validate required source text without rewriting it."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _optional_clean_text(field_name: str, value: str | None) -> None:
    """Validate optional source text."""
    if value is not None:
        _clean_text(field_name, value)


def _integer(field_name: str, value: object) -> int:
    """Return one strict integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer.")
    return value


def _optional_integer(field_name: str, value: int | None) -> None:
    """Validate an optional strict integer."""
    if value is not None:
        _integer(field_name, value)


def _positive_integer(field_name: str, value: object) -> int:
    """Return one strict positive integer."""
    converted = _integer(field_name, value)
    if converted <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return converted


def _finite_number(field_name: str, value: object) -> float:
    """Return one finite real number while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite real number.")

    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{field_name} must be a finite real number.")
    return converted


def _optional_finite_number(field_name: str, value: float | None) -> None:
    """Validate an optional finite source-reported number."""
    if value is not None:
        _finite_number(field_name, value)


def _nonnegative_number(field_name: str, value: object) -> float:
    """Return one finite non-negative real number."""
    converted = _finite_number(field_name, value)
    if converted < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return converted


def _validate_atom_tuple(
    field_name: str,
    atoms: tuple[VinaPdbqtAtom, ...],
) -> None:
    """Validate an immutable tuple of parsed PDBQT atoms."""
    if not has_runtime_type(atoms, tuple):
        raise ValueError(f"{field_name} must be a tuple.")

    if not all(map(lambda atom: has_runtime_type(atom, VinaPdbqtAtom), atoms)):
        raise ValueError(f"Every {field_name} item must be a VinaPdbqtAtom.")


def _parse_error(line_number: int, message: str) -> VinaPdbqtParseError:
    """Create one line-aware parser error."""
    return VinaPdbqtParseError(f"line {line_number}: {message}")


def _parse_int_field(
    *,
    line_number: int,
    field_name: str,
    text: str,
) -> int:
    """Parse one required integer field with source location."""
    try:
        return int(text)
    except ValueError as exc:
        raise _parse_error(
            line_number,
            f"{field_name} must be an integer.",
        ) from exc


def _parse_optional_int_field(
    *,
    line_number: int,
    field_name: str,
    text: str,
) -> int | None:
    """Parse one optional integer field with source location."""
    stripped = text.strip()
    if not stripped:
        return None
    return _parse_int_field(
        line_number=line_number,
        field_name=field_name,
        text=stripped,
    )


def _parse_float_field(
    *,
    line_number: int,
    field_name: str,
    text: str,
) -> float:
    """Parse one required finite floating-point field."""
    try:
        value = float(text)
    except ValueError as exc:
        raise _parse_error(
            line_number,
            f"{field_name} must be a floating-point number.",
        ) from exc

    if not math.isfinite(value):
        raise _parse_error(
            line_number,
            f"{field_name} must be finite.",
        )
    return value


def _record_name(line: str) -> str:
    """Return the leading PDB/PDBQT record name."""
    return line[:6].strip()


def _parse_model_number(line_number: int, line: str) -> int:
    """Parse one ``MODEL`` record."""
    parts = line.split()
    if len(parts) != 2 or parts[0] != "MODEL":
        raise _parse_error(
            line_number,
            "MODEL must contain exactly one integer model number.",
        )

    value = _parse_int_field(
        line_number=line_number,
        field_name="MODEL number",
        text=parts[1],
    )
    if value <= 0:
        raise _parse_error(line_number, "MODEL number must be positive.")
    return value


def _split_model_blocks(lines: tuple[_SourceLine, ...]) -> tuple[_ModelBlock, ...]:
    """Split MODEL/ENDMDL documents while supporting one unwrapped pose."""
    has_model = any(map(lambda item: _record_name(item[1]) == "MODEL", lines))

    if not has_model:
        end_records = tuple(
            filter(lambda item: _record_name(item[1]) == "ENDMDL", lines)
        )
        if end_records:
            raise _parse_error(
                end_records[0][0],
                "ENDMDL cannot appear without a preceding MODEL record.",
            )
        return ((None, lines),)

    blocks: list[_ModelBlock] = []
    current_number: int | None = None
    current_lines: list[_SourceLine] = []

    for line_number, line in lines:
        record = _record_name(line)

        if record == "MODEL":
            if current_number is not None:
                raise _parse_error(
                    line_number,
                    "Nested MODEL records are not valid Vina output.",
                )
            current_number = _parse_model_number(line_number, line)
            current_lines = []
            continue

        if record == "ENDMDL":
            if current_number is None:
                raise _parse_error(
                    line_number,
                    "ENDMDL cannot appear outside a MODEL block.",
                )
            blocks.append((current_number, tuple(current_lines)))
            current_number = None
            current_lines = []
            continue

        if current_number is None:
            stripped = line.strip()
            if (
                record in {"ATOM", "HETATM"}
                or stripped.startswith("BEGIN_RES")
                or stripped.startswith("END_RES")
            ):
                raise _parse_error(
                    line_number,
                    "pose records cannot appear outside MODEL blocks "
                    "when MODEL records are present.",
                )
            continue

        current_lines.append((line_number, line))

    if current_number is not None:
        last_line_number = lines[-1][0]
        raise _parse_error(
            last_line_number,
            f"MODEL {current_number} is missing ENDMDL.",
        )

    if not blocks:
        raise VinaPdbqtParseError("No complete MODEL blocks were found.")

    numbers = tuple(map(lambda block: block[0], blocks))
    if len(set(numbers)) != len(numbers):
        raise VinaPdbqtParseError(
            "MODEL numbers must be unique within one Vina output."
        )

    return tuple(blocks)


def _parse_vina_result(line_number: int, line: str) -> _VinaResultTriple:
    """Parse one ``REMARK VINA RESULT`` score triple."""
    prefix = "REMARK VINA RESULT:"
    stripped = line.strip()
    if not stripped.startswith(prefix):
        raise _parse_error(line_number, "Invalid VINA RESULT record.")

    values = stripped[len(prefix) :].split()
    if len(values) != 3:
        raise _parse_error(
            line_number,
            "VINA RESULT must contain affinity, RMSD lower bound, and "
            "RMSD upper bound.",
        )

    affinity, lower, upper = tuple(
        map(
            lambda item: _parse_float_field(
                line_number=line_number,
                field_name=item[0],
                text=item[1],
            ),
            (
                ("affinity", values[0]),
                ("RMSD lower bound", values[1]),
                ("RMSD upper bound", values[2]),
            ),
        )
    )

    if lower < 0 or upper < 0:
        raise _parse_error(
            line_number,
            "VINA RESULT RMSD bounds must be non-negative.",
        )

    return affinity, lower, upper


def _score_remark(
    stripped_line: str,
) -> tuple[str, _ScoreTermName] | None:
    """Return the recognized auxiliary Vina score remark, if any."""
    return next(
        filter(
            lambda item: stripped_line.startswith(item[0]),
            _SCORE_REMARK_PREFIXES,
        ),
        None,
    )


def _parse_score_remark_value(
    *,
    line_number: int,
    stripped_line: str,
    prefix: str,
    term_name: _ScoreTermName,
) -> float:
    """Parse one recognized auxiliary Vina score remark."""
    values = stripped_line[len(prefix) :].split()
    if len(values) != 1:
        raise _parse_error(
            line_number,
            f"{prefix[:-1]} must contain exactly one numeric value.",
        )

    return _parse_float_field(
        line_number=line_number,
        field_name=term_name,
        text=values[0],
    )


def _parse_atom(line_number: int, line: str) -> VinaPdbqtAtom:
    """Parse Vina-compatible fixed-width fields from one PDBQT atom record."""
    record = _record_name(line)
    if record != "ATOM" and record != "HETATM":
        raise _parse_error(line_number, "Expected an ATOM or HETATM record.")

    if len(line) < 78:
        raise _parse_error(
            line_number,
            "PDBQT atom record is too short for charge and atom-type fields.",
        )

    serial = _parse_int_field(
        line_number=line_number,
        field_name="atom serial",
        text=line[6:11].strip(),
    )
    if serial <= 0:
        raise _parse_error(line_number, "atom serial must be positive.")

    atom_name = line[12:16].strip()
    residue_name = line[17:20].strip()
    chain_id = line[21:22].strip() or None
    residue_number = _parse_optional_int_field(
        line_number=line_number,
        field_name="residue number",
        text=line[22:26],
    )

    if not atom_name:
        raise _parse_error(line_number, "atom name must not be empty.")
    if not residue_name:
        raise _parse_error(line_number, "residue name must not be empty.")

    x = _parse_float_field(
        line_number=line_number,
        field_name="x coordinate",
        text=line[30:38].strip(),
    )
    y = _parse_float_field(
        line_number=line_number,
        field_name="y coordinate",
        text=line[38:46].strip(),
    )
    z = _parse_float_field(
        line_number=line_number,
        field_name="z coordinate",
        text=line[46:54].strip(),
    )

    charge_text = line[68:76].strip()
    partial_charge = (
        0.0
        if not charge_text
        else _parse_float_field(
            line_number=line_number,
            field_name="partial charge",
            text=charge_text,
        )
    )

    atom_type_field = line[77:].strip()
    if not atom_type_field:
        raise _parse_error(line_number, "AutoDock atom type must not be empty.")
    autodock_type = atom_type_field.split()[0]

    return VinaPdbqtAtom(
        record_name=record,
        serial=serial,
        atom_name=atom_name,
        residue_name=residue_name,
        chain_id=chain_id,
        residue_number=residue_number,
        x=x,
        y=y,
        z=z,
        partial_charge=partial_charge,
        autodock_type=autodock_type,
    )


def _parse_residue_identity(
    *,
    line_number: int,
    line: str,
    record_name: Literal["BEGIN_RES", "END_RES"],
) -> _ResidueIdentity:
    """Parse standard and chain-less flexible-residue boundary records."""
    parts = line.split()
    if not parts or parts[0] != record_name:
        raise _parse_error(line_number, f"Expected {record_name} record.")

    if len(parts) == 3:
        residue_name, residue_number_text = parts[1], parts[2]
        chain_id = None
    elif len(parts) == 4:
        residue_name, chain_id, residue_number_text = parts[1], parts[2], parts[3]
    else:
        raise _parse_error(
            line_number,
            f"{record_name} must identify residue name, optional chain, and "
            "residue number.",
        )

    residue_number = _parse_int_field(
        line_number=line_number,
        field_name="flexible residue number",
        text=residue_number_text,
    )
    return residue_name, chain_id, residue_number


def _validate_flexible_atom(
    *,
    line_number: int,
    residue: _ResidueIdentity,
    atom: VinaPdbqtAtom,
) -> None:
    """Check that one atom agrees with its BEGIN_RES identity when encoded."""
    residue_name, chain_id, residue_number = residue

    if atom.residue_name != residue_name:
        raise _parse_error(
            line_number,
            "flexible-residue atom name does not match BEGIN_RES.",
        )

    if chain_id is not None and atom.chain_id != chain_id:
        raise _parse_error(
            line_number,
            "flexible-residue atom chain does not match BEGIN_RES.",
        )

    if atom.residue_number is not None and atom.residue_number != residue_number:
        raise _parse_error(
            line_number,
            "flexible-residue atom number does not match BEGIN_RES.",
        )


def _parse_pose_block(
    model_number: int | None,
    lines: tuple[_SourceLine, ...],
) -> VinaPdbqtPose:
    """Parse one supported single-ligand Vina pose block."""
    vina_result: _VinaResultTriple | None = None
    score_terms: dict[_ScoreTermName, float] = {}
    ligand_atoms: list[VinaPdbqtAtom] = []
    flexible_residues: list[VinaPdbqtFlexibleResidue] = []
    active_residue: _ResidueIdentity | None = None
    active_residue_atoms: list[VinaPdbqtAtom] = []
    saw_flexible_residue = False
    top_level_root_count = 0

    for line_number, line in lines:
        record = _record_name(line)
        stripped = line.strip()

        if stripped.startswith("REMARK VINA RESULT:"):
            if vina_result is not None:
                raise _parse_error(
                    line_number,
                    "A pose must not contain multiple VINA RESULT records.",
                )
            vina_result = _parse_vina_result(line_number, line)
            continue

        score_remark = _score_remark(stripped)
        if score_remark is not None:
            prefix, term_name = score_remark
            if term_name in score_terms:
                raise _parse_error(
                    line_number,
                    f"A pose must not contain multiple {prefix[:-1]} records.",
                )
            score_terms[term_name] = _parse_score_remark_value(
                line_number=line_number,
                stripped_line=stripped,
                prefix=prefix,
                term_name=term_name,
            )
            continue

        if stripped.startswith("BEGIN_RES"):
            if active_residue is not None:
                raise _parse_error(
                    line_number,
                    "Flexible-residue blocks must not be nested.",
                )
            active_residue = _parse_residue_identity(
                line_number=line_number,
                line=line,
                record_name="BEGIN_RES",
            )
            active_residue_atoms = []
            saw_flexible_residue = True
            continue

        if stripped.startswith("END_RES"):
            if active_residue is None:
                raise _parse_error(
                    line_number,
                    "END_RES cannot appear without BEGIN_RES.",
                )
            closing = _parse_residue_identity(
                line_number=line_number,
                line=line,
                record_name="END_RES",
            )
            if closing != active_residue:
                raise _parse_error(
                    line_number,
                    "END_RES identity must match the open BEGIN_RES block.",
                )
            if not active_residue_atoms:
                raise _parse_error(
                    line_number,
                    "A flexible-residue block must contain at least one atom.",
                )

            name, chain, number = active_residue
            flexible_residues.append(
                VinaPdbqtFlexibleResidue(
                    residue_name=name,
                    chain_id=chain,
                    residue_number=number,
                    atoms=tuple(active_residue_atoms),
                )
            )
            active_residue = None
            active_residue_atoms = []
            continue

        if record == "ROOT" and active_residue is None:
            top_level_root_count += 1
            if top_level_root_count > 1:
                raise _parse_error(
                    line_number,
                    "Simultaneous multiple-ligand Vina output is not supported "
                    "by the current PyEDEL single-ligand parser.",
                )
            continue

        if record not in {"ATOM", "HETATM"}:
            continue

        atom = _parse_atom(line_number, line)
        if active_residue is None:
            if saw_flexible_residue:
                raise _parse_error(
                    line_number,
                    "Ligand atom records cannot resume after flexible-residue "
                    "blocks have started.",
                )
            ligand_atoms.append(atom)
            continue

        _validate_flexible_atom(
            line_number=line_number,
            residue=active_residue,
            atom=atom,
        )
        active_residue_atoms.append(atom)

    if active_residue is not None:
        name, chain, number = active_residue
        identity = " ".join(filter(None, (name, chain, str(number))))
        last_line_number = lines[-1][0] if lines else 1
        raise _parse_error(
            last_line_number,
            f"Flexible residue {identity} is missing END_RES.",
        )

    if vina_result is None and score_terms:
        line_number = lines[0][0] if lines else 1
        raise _parse_error(
            line_number,
            "Auxiliary Vina score remarks require a VINA RESULT record.",
        )

    score = None
    if vina_result is not None:
        affinity, lower, upper = vina_result
        score = VinaPdbqtScore(
            affinity=affinity,
            rmsd_lower_bound=lower,
            rmsd_upper_bound=upper,
            inter_plus_intra=score_terms.get("inter_plus_intra"),
            inter=score_terms.get("inter"),
            intra=score_terms.get("intra"),
            conf_independent=score_terms.get("conf_independent"),
            unbound=score_terms.get("unbound"),
        )

    if not ligand_atoms:
        line_number = lines[0][0] if lines else 1
        raise _parse_error(
            line_number,
            "A Vina pose must contain at least one ligand ATOM/HETATM record.",
        )

    return VinaPdbqtPose(
        model_number=model_number,
        score=score,
        ligand_atoms=tuple(ligand_atoms),
        flexible_residues=tuple(flexible_residues),
    )


def parse_vina_pdbqt(text: str) -> VinaPdbqtOutput:
    """Parse one supported single-ligand Vina PDBQT output string.

    The parser targets standard Vina output produced from supported
    AutoDock/Meeko-compatible PDBQT inputs. It preserves Vina pose metadata,
    optional score-component remarks, ligand atoms, and flexible-receptor
    residues without attempting chemical reconstruction. AutoDock atom types,
    including hydrated-docking and macrocycle pseudoatom types, remain source
    labels rather than inferred elements.

    Simultaneous multiple-ligand output is rejected explicitly in this slice;
    batch docking remains compatible because Vina writes each batch ligand to
    its own output file. The parser performs no filesystem I/O, allocates no
    PyEDEL identities, and does not reinterpret docking scores as experimental
    thermodynamic values.
    """
    if not has_runtime_type(text, str):
        raise VinaPdbqtParseError("PDBQT input must be a string.")

    if not text.strip():
        raise VinaPdbqtParseError("PDBQT input must not be empty.")

    lines = tuple(enumerate(text.splitlines(), start=1))
    blocks = _split_model_blocks(lines)
    poses = tuple(map(lambda block: _parse_pose_block(*block), blocks))

    try:
        return VinaPdbqtOutput(poses=poses)
    except ValueError as exc:
        raise VinaPdbqtParseError(str(exc)) from exc
