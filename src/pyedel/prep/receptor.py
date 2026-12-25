"""Receptor preparation through a thin Meeko adapter.

The functional core (altloc policy, template assignment, identity mapping and
validation) decides *what* to prepare. The adapter only performs I/O and runs the
pinned Meeko command inside the Poetry environment.
"""

from __future__ import annotations

import gzip
import importlib
import json
import subprocess
import sys
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from math import dist, isfinite
from pathlib import Path
from typing import (
    NotRequired,
    Protocol,
    SupportsFloat,
    SupportsInt,
    TextIO,
    TypedDict,
    cast,
)

from pyedel.prep._validation import require_type
from pyedel.prep.altloc import (
    count_short_contacts,
    plan_alternate_locations,
    select_alternate_locations,
    select_from_altloc_plan,
)
from pyedel.prep.contracts import (
    AltlocChoice,
    AltlocPolicy,
    AltlocPreparationContext,
    AltlocSelection,
    AtomRecord,
    PreparationCheck,
    PreparationProvenance,
    PreparationStatus,
    PreparedReceptor,
    QualifiedReceptorInput,
    TerminalChemistry,
    ReceptorPreparationRequest,
    ResidueKey,
    ResidueTemplateAssignment,
)
from pyedel.prep.mapping import AtomMappingResult, map_prepared_to_source
from pyedel.prep.modified_residues import (
    ModifiedResidueExpectation,
    check_modified_residues,
)
from pyedel.prep.provenance import canonical_digest, file_sha256
from pyedel.prep.qualified import read_qualified_atoms
from pyedel.prep.terminal_backend import TerminalMonomer, validate_terminal_backend
from pyedel.prep.templates import (
    TemplatePolicy,
    assign_residue_templates,
    meeko_template_argument,
    validate_terminal_atom_inventory,
)


__all__ = [
    "ReceptorExpectations",
    "load_prepared_receptor",
    "prepare_receptor",
]


class _Coordinates(Protocol):
    def __getitem__(self, index: int) -> SupportsFloat: ...


class _ProdyAtom(Protocol):
    """Scalar accessors used by the existing ProDy conversion boundary."""

    def getChid(self) -> str: ...
    def getResnum(self) -> SupportsInt: ...
    def getResname(self) -> str: ...
    def getName(self) -> str: ...
    def getElement(self) -> str: ...
    def getCoords(self) -> _Coordinates: ...
    def getIcode(self) -> str: ...
    def getAltloc(self) -> str: ...
    def getOccupancy(self) -> SupportsFloat: ...
    def getBeta(self) -> SupportsFloat: ...


class _ProdySelection(Protocol):
    def __iter__(self) -> Iterator[_ProdyAtom]: ...
    def numAtoms(self) -> int: ...
    def select(self, selection: str) -> _ProdySelection | None: ...


class _PdbParser(Protocol):
    def __call__(self, source: str, *, altloc: str) -> _ProdySelection | None: ...


class _CifParser(Protocol):
    def __call__(self, stream: TextIO, *, altloc: str) -> _ProdySelection | None: ...


class _PdbqtAtom(TypedDict):
    name: str
    resname: str
    chain: str
    resseq: int
    icode: str
    x: float
    y: float
    z: float
    charge: float
    atom_type: str


prody = importlib.import_module("prody")

_parse_pdb = cast(_PdbParser, getattr(prody, "parsePDB"))
_parse_cif = cast(_CifParser, getattr(prody, "parseMMCIFStream"))


COORDINATE_TOLERANCE = 0.01
VINA_TYPES = frozenset(
    {
        "A",
        "C",
        "N",
        "NA",
        "OA",
        "SA",
        "HD",
        "H",
        "P",
        "F",
        "Cl",
        "Br",
        "I",
        "S",
        "Mg",
        "Mn",
        "Fe",
        "Zn",
        "Ca",
        "CG0",
        "CG1",
        "CG2",
        "CG3",
        "G0",
        "G1",
        "G2",
        "G3",
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorExpectations:
    """Scientific expectations for one receptor preparation.

    ``modified_residues`` explicitly requires internal phosphoresidues. Observed
    supported phosphoresidues are also checked when this tuple is empty. The
    legacy ``tpo_residue`` argument is a shorthand for one explicit TPO site.
    """

    receptor_id: str
    chain: str
    residue_count: int
    tpo_residue: int | None = None
    terminal_templates: tuple[str, ...] = ()
    histidine_template: str | None = None
    unmodified_threonine_residue: int | None = None
    tolerance: float = COORDINATE_TOLERANCE
    reconstructed_atoms: tuple[str, ...] = ()
    modified_residues: tuple[ModifiedResidueExpectation, ...] = ()

    def __post_init__(self) -> None:
        """Validate the expectations."""
        if not self.receptor_id or not self.chain:
            raise ValueError("receptor_id and chain must be non-empty.")
        if self.residue_count <= 0:
            raise ValueError("residue_count must be positive.")
        if self.tpo_residue is not None and self.tpo_residue <= 0:
            raise ValueError("tpo_residue must be a positive residue number.")
        if self.unmodified_threonine_residue is not None:
            if self.unmodified_threonine_residue <= 0:
                raise ValueError("unmodified_threonine_residue must be positive.")
            if self.tpo_residue is not None:
                raise ValueError(
                    "declare either TPO or unmodified threonine, not both."
                )
        if not isinstance(cast(object, self.modified_residues), tuple):
            raise ValueError("modified_residues must be a tuple.")
        for item in self.modified_residues:
            if not isinstance(cast(object, item), ModifiedResidueExpectation):
                raise ValueError("invalid modified residue expectation.")
            if item.residue.chain != self.chain:
                raise ValueError(
                    "modified residue expectation belongs to a different chain."
                )
        keys = [item.residue for item in self.modified_residues]
        if len(keys) != len(set(keys)):
            raise ValueError("modified_residues must not repeat a residue key.")
        if self.tpo_residue is not None and keys:
            raise ValueError("use either tpo_residue or modified_residues, not both.")
        if (
            self.unmodified_threonine_residue is not None
            and ResidueKey(chain=self.chain, resseq=self.unmodified_threonine_residue)
            in keys
        ):
            raise ValueError(
                "conflicting modified and unmodified residue expectations."
            )
        if self.histidine_template is not None and not self.histidine_template.strip():
            raise ValueError("histidine_template must be non-empty when declared.")
        if not isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive.")
        require_type(
            self.reconstructed_atoms, tuple, "reconstructed_atoms must be a tuple."
        )


def _engine_script(name: str) -> str:
    """Return the Meeko entry point installed beside the running interpreter."""
    candidate = Path(sys.executable).parent / name
    if not candidate.exists():
        raise RuntimeError(
            f"{name} is not installed beside {sys.executable}; "
            "install the 'preparation' extra in the Poetry environment"
        )
    return str(candidate)


def _element_from_type(atom_type: str, name: str) -> str:
    """Return the element for one AutoDock atom type."""
    from pyedel.prep.elements import element_from_ad4_type

    return element_from_ad4_type(atom_type, name)


def _read_pdb_atoms(source: str, chain: str) -> tuple[AtomRecord, ...]:
    """Read all atoms of one chain from a PDB, keeping alternate locations."""
    atoms = _parse_pdb(source, altloc="all")
    if atoms is None:
        raise AttributeError("'NoneType' object has no attribute 'select'")
    selection = atoms.select(f"chain {chain}")
    if selection is None or selection.numAtoms() == 0:
        raise ValueError(f"chain {chain} not found in {source}")
    return _records(selection)


def _records(selection: _ProdySelection) -> tuple[AtomRecord, ...]:
    """Convert a ProDy selection to atom records."""
    records: list[AtomRecord] = []
    for atom in selection:
        records.append(
            AtomRecord(
                chain=str(atom.getChid()),
                resseq=int(atom.getResnum()),
                resname=str(atom.getResname()),
                name=str(atom.getName()),
                element=str(atom.getElement()),
                x=float(atom.getCoords()[0]),
                y=float(atom.getCoords()[1]),
                z=float(atom.getCoords()[2]),
                icode=str(atom.getIcode()).strip(),
                altloc=str(atom.getAltloc()).strip(),
                occupancy=float(atom.getOccupancy()),
                bfactor=float(atom.getBeta()),
            )
        )
    return tuple(records)


def _read_cif_atoms(source: str, chain: str) -> tuple[AtomRecord, ...]:
    """Read all atoms of one label chain from a CIF, plain or gzip."""
    opener = gzip.open if source.endswith(".gz") else open
    with opener(source, "rt") as handle:
        atoms = _parse_cif(handle, altloc="all")
    if atoms is None:
        raise AttributeError("'NoneType' object has no attribute 'select'")
    selection = atoms.select(f"chain {chain}")
    if selection is None or selection.numAtoms() == 0:
        raise ValueError(f"chain {chain} not found in {source}")
    return _records(selection)


def _polymer_only(records: tuple[AtomRecord, ...]) -> tuple[AtomRecord, ...]:
    """Keep standard polymer atoms; reject non-polymer components."""
    water = {"HOH", "WAT", "DOD"}
    filtered = tuple(atom for atom in records if atom.resname not in water)
    if not filtered:
        raise ValueError("no polymer atoms remain after water removal.")
    return filtered


def _ordered_residues(
    atoms: tuple[AtomRecord, ...],
) -> tuple[tuple["ResidueKey", str], ...]:
    """Return residues in first-appearance order with their residue names."""
    seen: list[tuple[ResidueKey, str]] = []
    keys: set[tuple[str, int, str]] = set()
    for atom in atoms:
        key = atom.residue
        ident = (key.chain, key.resseq, key.icode)
        if ident in keys:
            continue
        keys.add(ident)
        seen.append((key, atom.resname))
    return tuple(seen)


def _available_templates() -> frozenset[str]:
    """Load the packaged Meeko residue-template keys."""
    meeko = importlib.import_module("meeko")
    module_path = meeko.__file__
    if module_path is None:
        raise TypeError("Meeko has no module file")
    path = Path(module_path).parent / "data/residue_chem_templates.json"
    payload = json.loads(path.read_text())
    return frozenset(payload["residue_templates"])


def _selected_atoms(
    atoms: tuple[AtomRecord, ...], labels: dict[str, str]
) -> tuple[AtomRecord, ...]:
    """Return the atoms of the selected conformers."""
    return tuple(
        atom
        for atom in atoms
        if atom.altloc == "" or atom.altloc == labels.get(atom.residue.label)
    )


def _write_selected_pdb(path: Path, atoms: tuple[AtomRecord, ...], remark: str) -> None:
    """Write a selected-conformer PDB with a provenance remark."""
    lines = [f"REMARK 999 {remark}"]
    serial = 0
    for atom in atoms:
        serial += 1
        bfactor = " " * 6 if atom.bfactor is None else f"{atom.bfactor:6.2f}"
        lines.append(
            f"ATOM  {serial:5d} {atom.name:>4s} {atom.resname:>3s} "
            f"{atom.chain:1s}{atom.resseq:4d}{atom.icode:1s}   "
            f"{atom.x:8.3f}{atom.y:8.3f}{atom.z:8.3f}"
            f"{atom.occupancy:6.2f}{bfactor}          "
            f"{atom.element:>2s}"
        )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _run(command: Iterable[str], log_path: Path) -> None:
    """Run one engine command, capturing its log, and fail closed."""
    result = subprocess.run(
        list(command), capture_output=True, text=True, cwd=log_path.parent
    )
    log_path.write_text(
        "COMMAND: "
        + " ".join(command)
        + "\n\n"
        + result.stdout
        + ("\nSTDERR:\n" + result.stderr if result.stderr else "")
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"preparation engine failed with exit code {result.returncode}; "
            f"see {log_path}"
        )


def _parse_pdbqt(path: Path) -> tuple[_PdbqtAtom, ...]:
    """Parse PDBQT ATOM/HETATM records by fixed columns."""
    atoms: list[_PdbqtAtom] = []
    for line in path.read_text().splitlines():
        if not line.startswith(("ATOM", "HETATM")):
            continue
        atoms.append(
            {
                "name": line[12:16].strip(),
                "resname": line[17:20].strip(),
                "chain": line[21:22].strip(),
                "resseq": int(line[22:26]),
                "icode": line[26:27].strip(),
                "x": float(line[30:38]),
                "y": float(line[38:46]),
                "z": float(line[46:54]),
                "charge": float(line[70:76]),
                "atom_type": line[77:79].strip(),
            }
        )
    if not atoms:
        raise ValueError(f"no atoms parsed from {path}")
    return tuple(atoms)


def _templates_from_json(path: Path) -> tuple[ResidueTemplateAssignment, ...]:
    """Read the per-residue template keys emitted by Meeko."""
    payload = json.loads(path.read_text())
    assignments: list[ResidueTemplateAssignment] = []
    for key, monomer in payload["monomers"].items():
        chain, _, rest = key.partition(":")
        assignments.append(
            ResidueTemplateAssignment(
                residue=_key_from_label(chain, rest),
                resname=str(monomer["input_resname"]),
                template_key=str(monomer["residue_template_key"]),
                reason="Meeko template match",
            )
        )
    return tuple(assignments)


def _key_from_label(chain: str, rest: str) -> ResidueKey:
    """Build a ResidueKey from a Meeko ``chain:resseq[icode]`` label."""
    digits = ""
    suffix = ""
    for character in rest:
        if character.isdigit() or (character == "-" and not digits):
            digits += character
        else:
            suffix += character
    return ResidueKey(chain=chain, resseq=int(digits), icode=suffix)


def _infer_altloc_choices(
    source: tuple[AtomRecord, ...], prepared_atoms: tuple[AtomRecord, ...]
) -> dict[str, str]:
    """Infer which alternate conformer each prepared residue used.

    Compares selected heavy-atom coordinates against each source conformer.
    """
    source_by_residue: dict[str, dict[str, dict[str, tuple[float, float, float]]]] = {}
    for atom in source:
        if atom.altloc:
            source_by_residue.setdefault(atom.residue.label, {}).setdefault(
                atom.altloc, {}
            )[atom.name] = (atom.x, atom.y, atom.z)
    prepared_by_residue: dict[str, dict[str, tuple[float, float, float]]] = {}
    for atom in prepared_atoms:
        if atom.element != "H":
            prepared_by_residue.setdefault(atom.residue.label, {})[atom.name] = (
                atom.x,
                atom.y,
                atom.z,
            )
    chosen: dict[str, str] = {}
    for label, conformers in source_by_residue.items():
        prepared = prepared_by_residue.get(label, {})
        best_letter = None
        best_delta = None
        for letter, coordinates in conformers.items():
            shared = set(coordinates) & set(prepared)
            if not shared:
                continue
            delta = sum(
                max(
                    abs(prepared[name][axis] - coordinates[name][axis])
                    for axis in range(3)
                )
                for name in shared
            )
            if best_delta is None or delta < best_delta:
                best_letter, best_delta = letter, delta
        if best_letter is not None:
            chosen[label] = best_letter
    return chosen


class _JsonExtension(TypedDict):
    name: str
    aromaticAtoms: NotRequired[list[int]]
    aromaticBonds: NotRequired[list[int]]


class _JsonMolecule(TypedDict):
    atoms: list[dict[str, int]]
    bonds: list[dict[str, int | list[int]]]
    conformers: list[dict[str, list[list[float]]]]
    extensions: NotRequired[list[_JsonExtension]]


class _JsonGraph(TypedDict):
    defaults: dict[str, dict[str, int]]
    molecules: list[_JsonMolecule]


class _MeekoTemplate(TypedDict):
    atom_name: list[str]
    link_labels: dict[str, str]
    mol: str


class _MeekoMonomer(TypedDict):
    residue_template_key: str
    input_resname: str
    atom_name: list[str]
    template: _MeekoTemplate
    raw_rdkit_mol: str
    rdkit_mol: str
    mapidx_to_raw: dict[str, int]
    mapidx_from_raw: dict[str, int]


def _oxygen_signature(
    graph: _JsonGraph, oxygen: int, carbon: int
) -> tuple[int, int] | None:
    molecule = graph["molecules"][0]
    atom = graph["defaults"]["atom"] | molecule["atoms"][oxygen]
    center = graph["defaults"]["atom"] | molecule["atoms"][carbon]
    if atom["z"] != 8 or atom["impHs"] != 0 or center["z"] != 6:
        return None
    bonds = [
        bond for bond in molecule["bonds"] if oxygen in cast(list[int], bond["atoms"])
    ]
    if len(bonds) != 1 or set(cast(list[int], bonds[0]["atoms"])) != {carbon, oxygen}:
        return None
    order = bonds[0].get("bo", graph["defaults"]["bond"]["bo"])
    if not isinstance(order, int):
        return None
    return atom["chg"], order


def _matches_pdb_coordinates(atom: AtomRecord, coords: list[float]) -> bool:
    """Bind JSON provenance to the three-decimal coordinate serialization."""
    return len(coords) == 3 and all(
        format(a, ".3f") == format(b, ".3f")
        for a, b in zip((atom.x, atom.y, atom.z), coords)
    )


def _verified_terminal_oxygen_exchange(
    source: dict[str, AtomRecord],
    prepared: dict[str, AtomRecord],
    monomer: _MeekoMonomer,
) -> bool:
    """Verify a reciprocal coordinate assignment from Meeko's residue atom maps."""
    try:
        template = monomer["template"]
        names = template["atom_name"]
        resname = source["C"].resname
        if (
            monomer["residue_template_key"] != f"C{resname}"
            or monomer["input_resname"] != resname
            or monomer["atom_name"] != names
            or any(names.count(name) != 1 for name in ("C", "N", "O", "OXT"))
            or template["link_labels"] != {str(names.index("N")): "N-term"}
        ):
            return False
        carbon = names.index("C")
        indices = [names.index(name) for name in ("C", "O", "OXT")]
        graph = cast(_JsonGraph, json.loads(template["mol"]))
        if {_oxygen_signature(graph, i, carbon) for i in indices[1:]} != {
            (0, 2),
            (-1, 1),
        }:
            return False
        raw_indices = [monomer["mapidx_to_raw"][str(i)] for i in indices]
        if len(set(raw_indices)) != 3 or min(raw_indices) < 0:
            return False
        if any(
            monomer["mapidx_from_raw"][str(j)] != i
            for i, j in zip(indices, raw_indices)
        ):
            return False
        raw = cast(_JsonGraph, json.loads(monomer["raw_rdkit_mol"]))
        if any(
            _oxygen_signature(raw, i, raw_indices[0]) is None for i in raw_indices[1:]
        ):
            return False
        processed = cast(_JsonGraph, json.loads(monomer["rdkit_mol"]))
        if any(
            _oxygen_signature(processed, i, carbon)
            != _oxygen_signature(graph, i, carbon)
            for i in indices[1:]
        ):
            return False
        input_coords = raw["molecules"][0]["conformers"][0]["coords"]
        output_coords = processed["molecules"][0]["conformers"][0]["coords"]
        return all(
            _matches_pdb_coordinates(source[src], input_coords[j])
            and _matches_pdb_coordinates(prepared[dst], output_coords[i])
            and input_coords[j] == output_coords[i]
            for src, dst, i, j in zip(
                ("C", "OXT", "O"), ("C", "O", "OXT"), indices, raw_indices
            )
        )
    except KeyError, TypeError, ValueError, IndexError, AttributeError:
        return False


def _terminal_correspondence(
    source: tuple[AtomRecord, ...],
    prepared: tuple[AtomRecord, ...],
    mapping: AtomMappingResult,
    tolerance: float,
    monomers: dict[str, _MeekoMonomer],
    pdbqt_atoms: tuple[Mapping[str, object], ...],
) -> tuple[dict[int, int], tuple[str, ...]]:
    """Return only verified O/OXT source-index exchanges and their audit notes."""
    source_by_name = {(atom.residue, atom.name): i for i, atom in enumerate(source)}
    prepared_by_name = {(atom.residue, atom.name): i for i, atom in enumerate(prepared)}
    corrected: dict[int, int] = {}
    notes: list[str] = []
    for item in mapping.mappings:
        atom = source[item.source_index]
        key = atom.residue
        if atom.name != "O" or key.label not in monomers:
            continue
        peer = prepared[item.prepared_serial]
        if dist((atom.x, atom.y, atom.z), (peer.x, peer.y, peer.z)) <= tolerance:
            continue
        try:
            indices = {n: source_by_name[key, n] for n in ("C", "O", "OXT")}
            outputs = {n: prepared_by_name[key, n] for n in indices}
            original = {n: source[i] for n, i in indices.items()}
            result = {n: prepared[i] for n, i in outputs.items()}
            if any(
                original[n].resname != atom.resname
                or result[n].resname != atom.resname
                or original[n].element != element
                or result[n].element != element
                for n, element in (("C", "C"), ("O", "O"), ("OXT", "O"))
            ):
                continue
            if not _verified_terminal_oxygen_exchange(
                original, result, monomers[key.label]
            ):
                continue
            oxygen, oxt = (pdbqt_atoms[outputs[n]] for n in ("O", "OXT"))
            if oxygen["atom_type"] != "OA" or oxt["atom_type"] != "OA":
                continue
            charges = tuple(str(record["charge"]) for record in (oxygen, oxt))
        except KeyError, IndexError:
            continue
        corrected[indices["O"]] = indices["OXT"]
        corrected[indices["OXT"]] = indices["O"]
        notes.append(
            f"{key.label} O/OXT via Meeko atom maps; types=OA/OA (match); "
            f"charges(O/OXT)={charges[0]}/{charges[1]} e "
            f"({'equal' if charges[0] == charges[1] else 'different'})"
        )
    return corrected, tuple(notes)


# A single ring reflection, not independent pair swaps or nearest-neighbor matching.
_PHE_RING = ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")
_PHE_EXCHANGE = {"CD1": "CD2", "CD2": "CD1", "CE1": "CE2", "CE2": "CE1"}
_PHE_HEAVY_EDGES = frozenset(
    frozenset(pair)
    for pair in (
        ("N", "CA"),
        ("CA", "C"),
        ("C", "O"),
        ("CA", "CB"),
        ("CB", "CG"),
        *zip(_PHE_RING, _PHE_RING[1:] + _PHE_RING[:1], strict=True),
    )
)
_PHE_HYDROGEN_EDGES = frozenset(
    frozenset(pair)
    for pair in (
        ("N", "H"),
        ("CA", "HA"),
        ("CB", "HB2"),
        ("CB", "HB3"),
        ("CD1", "HD1"),
        ("CD2", "HD2"),
        ("CE1", "HE1"),
        ("CE2", "HE2"),
        ("CZ", "HZ"),
    )
)
_PHE_HEAVY = frozenset(name for edge in _PHE_HEAVY_EDGES for name in edge)
_PHE_NAMES = _PHE_HEAVY | frozenset(
    name for edge in _PHE_HYDROGEN_EDGES for name in edge
)
_PHE_RING_EDGES = frozenset(edge for edge in _PHE_HEAVY_EDGES if edge <= set(_PHE_RING))


def _phe_graph_matches(graph: _JsonGraph, names: list[str], *, raw: bool) -> bool:
    """Check standard internal PHE connectivity and processed aromatic chemistry."""
    (mol,) = graph["molecules"]
    expected = _PHE_HEAVY if raw else _PHE_NAMES
    if (
        frozenset(names) != expected
        or len(names) != len(expected)
        or len(mol["atoms"]) != len(names)
    ):
        return False
    for name, atom in zip(names, mol["atoms"], strict=True):
        props = graph["defaults"]["atom"] | atom
        element = {"N": 7, "O": 8}.get(name, 1 if name.startswith("H") else 6)
        if props["z"] != element or props["chg"] != 0 or props.get("isotope", 0) != 0:
            return False
        if not raw and (
            props.get("nRad", 0) != 0 or props["impHs"] != int(name in {"C", "N"})
        ):
            return False
    edges: set[frozenset[str]] = set()
    ring_bonds: set[int] = set()
    ring_double_bonds: list[str] = []
    for idx, bond in enumerate(mol["bonds"]):
        indices = cast(list[int], bond["atoms"])
        if len(indices) != 2 or any(i < 0 or i >= len(names) for i in indices):
            return False
        edge = frozenset(names[i] for i in indices)
        if len(edge) != 2 or edge in edges:
            return False
        edges.add(edge)
        if edge in _PHE_RING_EDGES:
            ring_bonds.add(idx)
        if not raw:
            order = bond.get("bo", graph["defaults"]["bond"]["bo"])
            if edge in _PHE_RING_EDGES:
                if order not in (1, 2):
                    return False
                if order == 2:
                    ring_double_bonds.extend(edge)
            elif order != (2 if edge == frozenset(("C", "O")) else 1):
                return False
    if raw:
        return frozenset(edges) == _PHE_HEAVY_EDGES
    aromatic = [
        ext for ext in mol.get("extensions", []) if ext["name"] == "rdkitRepresentation"
    ]
    return (
        frozenset(edges) == _PHE_HEAVY_EDGES | _PHE_HYDROGEN_EDGES
        and sorted(ring_double_bonds) == sorted(_PHE_RING)
        and len(aromatic) == 1
        and set(aromatic[0].get("aromaticAtoms", []))
        == {names.index(n) for n in _PHE_RING}
        and set(aromatic[0].get("aromaticBonds", [])) == ring_bonds
    )


def _verified_phe_exchange(
    source: dict[str, AtomRecord],
    prepared: dict[str, AtomRecord],
    monomer: _MeekoMonomer,
) -> bool:
    """Accept only the complete PHE reflection supported by reciprocal backend maps."""
    try:
        names = monomer["atom_name"]
        template = monomer["template"]
        if (
            monomer["residue_template_key"] != "PHE"
            or monomer["input_resname"] != "PHE"
            or names != template["atom_name"]
            or frozenset(source) != _PHE_HEAVY
            or frozenset(prepared) != _PHE_HEAVY
            or template["link_labels"]
            != {str(names.index("N")): "N-term", str(names.index("C")): "C-term"}
        ):
            return False
        template_graph = cast(_JsonGraph, json.loads(template["mol"]))
        processed = cast(_JsonGraph, json.loads(monomer["rdkit_mol"]))
        raw = cast(_JsonGraph, json.loads(monomer["raw_rdkit_mol"]))
        if not all(
            _phe_graph_matches(graph, names, raw=False)
            for graph in (template_graph, processed)
        ):
            return False
        indices = {n: names.index(n) for n in _PHE_HEAVY}
        raw_indices = {n: monomer["mapidx_to_raw"][str(i)] for n, i in indices.items()}
        if (
            set(raw_indices.values()) != set(range(len(_PHE_HEAVY)))
            or set(monomer["mapidx_to_raw"]) != {str(i) for i in indices.values()}
            or set(monomer["mapidx_from_raw"]) != {str(i) for i in raw_indices.values()}
            or any(
                monomer["mapidx_from_raw"][str(j)] != indices[n]
                for n, j in raw_indices.items()
            )
        ):
            return False
        raw_names = sorted(raw_indices, key=raw_indices.__getitem__)
        if not _phe_graph_matches(raw, raw_names, raw=True):
            return False
        raw_coords = raw["molecules"][0]["conformers"][0]["coords"]
        output_coords = processed["molecules"][0]["conformers"][0]["coords"]
        return all(
            _matches_pdb_coordinates(source[_PHE_EXCHANGE.get(n, n)], raw_coords[j])
            and _matches_pdb_coordinates(prepared[n], output_coords[indices[n]])
            and raw_coords[j] == output_coords[indices[n]]
            for n, j in raw_indices.items()
        )
    except KeyError, TypeError, ValueError, IndexError, AttributeError:
        return False


def _phe_correspondence(
    source: tuple[AtomRecord, ...],
    prepared: tuple[AtomRecord, ...],
    mapping: AtomMappingResult,
    tolerance: float,
    monomers: dict[str, _MeekoMonomer],
    pdbqt_atoms: tuple[Mapping[str, object], ...],
) -> tuple[dict[int, int], tuple[str, ...]]:
    """Return verified PHE source-index exchanges and explicit provenance notes."""
    candidates: set[ResidueKey] = set()
    source_by_residue: dict[ResidueKey, dict[str, int]] = {}
    prepared_by_residue: dict[ResidueKey, dict[str, int]] = {}
    for item in mapping.mappings:
        atom = source[item.source_index]
        peer = prepared[item.prepared_serial]
        if atom.resname != "PHE":
            continue
        source_by_residue.setdefault(atom.residue, {})[atom.name] = item.source_index
        prepared_by_residue.setdefault(peer.residue, {})[peer.name] = (
            item.prepared_serial
        )
        if (
            atom.name in _PHE_EXCHANGE
            and dist((atom.x, atom.y, atom.z), (peer.x, peer.y, peer.z)) > tolerance
        ):
            candidates.add(atom.residue)
    corrected: dict[int, int] = {}
    notes: list[str] = []
    for key in sorted(candidates, key=lambda item: item.label):
        try:
            indices = source_by_residue[key]
            outputs = prepared_by_residue[key]
            original = {n: source[i] for n, i in indices.items()}
            result = {n: prepared[i] for n, i in outputs.items()}
            if any(
                a.resname != "PHE"
                or a.residue != key
                or a.element != {"N": "N", "O": "O"}.get(n, "C")
                for atoms in (original, result)
                for n, a in atoms.items()
            ):
                continue
            if not _verified_phe_exchange(original, result, monomers[key.label]):
                continue
            records = {n: pdbqt_atoms[outputs[n]] for n in _PHE_RING}
            if any(rec["atom_type"] != "A" for rec in records.values()):
                continue
            for n, rec in records.items():
                charge = rec["charge"]
                if not isinstance(charge, (int, float)) or not isfinite(charge):
                    break
                if charge != records[_PHE_EXCHANGE.get(n, n)]["charge"]:
                    break
            else:
                corrected.update(
                    {indices[n]: indices[peer] for n, peer in _PHE_EXCHANGE.items()}
                )
                notes.append(
                    f"{key.label} PHE CD1/CD2 and CE1/CE2 via reciprocal Meeko "
                    "atom maps; aromatic types and paired serialized charges match"
                )
        except KeyError, IndexError, TypeError, ValueError:
            continue
    return corrected, tuple(notes)


def _validate_heavy_coordinates(
    source: tuple[AtomRecord, ...],
    prepared: tuple[AtomRecord, ...],
    mapping: AtomMappingResult,
    tolerance: float,
    *,
    monomers: dict[str, _MeekoMonomer] | None = None,
    pdbqt_atoms: tuple[Mapping[str, object], ...] = (),
) -> PreparationCheck:
    """Check bijective heavy-atom identity and absolute displacement in angstroms."""
    source_indices = {i for i, atom in enumerate(source) if atom.is_heavy}
    prepared_indices = {i for i, atom in enumerate(prepared) if atom.is_heavy}
    mapped_source = {item.source_index for item in mapping.mappings}
    mapped_prepared = {item.prepared_serial for item in mapping.mappings}
    bijective = (
        bool(source_indices)
        and mapped_source == source_indices
        and mapped_prepared == prepared_indices
        and len(mapping.mappings) == len(source_indices) == len(prepared_indices)
    )
    if not bijective:
        return PreparationCheck(
            check_id="R7",
            status=PreparationStatus.FAIL,
            detail=(
                "heavy-atom mapping is not bijective; "
                f"source={len(source_indices)}; prepared={len(prepared_indices)}; "
                f"mapped={len(mapping.mappings)}"
            ),
        )

    corrected, notes = _terminal_correspondence(
        source, prepared, mapping, tolerance, monomers or {}, pdbqt_atoms
    )
    phe_corrected, phe_notes = _phe_correspondence(
        source, prepared, mapping, tolerance, monomers or {}, pdbqt_atoms
    )
    corrected.update(phe_corrected)
    name_matched_max = 0.0
    max_delta = 0.0
    violations = 0
    first_failure = "none"
    for item in mapping.mappings:
        original = source[item.source_index]
        result = prepared[item.prepared_serial]
        same_identity = (
            original.residue == result.residue
            and original.resname == result.resname
            and original.name == result.name == item.name
            and original.element == result.element == item.element
        )
        position = (result.x, result.y, result.z)
        name_delta = dist((original.x, original.y, original.z), position)
        if isfinite(name_delta):
            name_matched_max = max(name_matched_max, name_delta)
        reference = source[corrected.get(item.source_index, item.source_index)]
        delta = dist((reference.x, reference.y, reference.z), position)
        if isfinite(delta):
            max_delta = max(max_delta, delta)
        if not same_identity or not isfinite(delta) or delta > tolerance:
            violations += 1
            if violations == 1:
                first_failure = (
                    f"{original.residue.label}:{original.name}; "
                    f"identity_match={same_identity}; displacement={delta:.9g} A"
                )
    return PreparationCheck(
        check_id="R7",
        status=PreparationStatus.PASS if violations == 0 else PreparationStatus.FAIL,
        detail=(
            f"mapped heavy atoms={len(mapping.mappings)}; "
            f"name-matched max finite displacement={name_matched_max:.9g} A; "
            f"provenance-corrected max finite displacement={max_delta:.9g} A; "
            f"tolerance={tolerance:.9g} A; violations={violations}; "
            f"first failure={first_failure}; "
            f"terminal correspondences={' | '.join(notes) or 'none'}; "
            f"PHE correspondences={' | '.join(phe_notes) or 'none'}"
        ),
    )


def _validate(
    *,
    expectations: ReceptorExpectations,
    source: tuple[AtomRecord, ...],
    prepared_atoms: tuple[AtomRecord, ...],
    mapping: AtomMappingResult,
    templates: tuple[ResidueTemplateAssignment, ...],
    altloc: AltlocSelection,
    provenance: PreparationProvenance,
    source_sha256: str,
    charge_sum: float,
    reconstruction_declared: bool = True,
    pdbqt_atoms: tuple[Mapping[str, object], ...] = (),
    monomers: dict[str, _MeekoMonomer] | None = None,
) -> tuple[PreparationCheck, ...]:
    """Run R1-R11 for one prepared receptor."""
    checks: list[PreparationCheck] = []

    def record(check_id: str, passed: bool, detail: str) -> None:
        checks.append(
            PreparationCheck(
                check_id=check_id,
                status=PreparationStatus.PASS if passed else PreparationStatus.FAIL,
                detail=detail,
            )
        )

    chains = {atom.chain for atom in prepared_atoms}
    residues = sorted(
        {(atom.chain, atom.resseq, atom.icode) for atom in prepared_atoms}
    )
    residues_source = sorted({(atom.chain, atom.resseq, atom.icode) for atom in source})
    record(
        "R1",
        provenance.input_sha256 == source_sha256,
        f"source sha256 {provenance.input_sha256}",
    )
    record(
        "R2",
        chains == {expectations.chain} and len(residues) == len(residues_source),
        f"chains={sorted(chains)}; residues={len(residues)}",
    )

    modified = expectations.modified_residues
    if expectations.tpo_residue is not None:
        modified = (
            ModifiedResidueExpectation(
                residue=ResidueKey(
                    chain=expectations.chain, resseq=expectations.tpo_residue
                ),
                resname="TPO",
            ),
        )
    modified_ok, modified_detail = check_modified_residues(
        source=source, prepared=prepared_atoms, templates=templates, expected=modified
    )
    if expectations.unmodified_threonine_residue is not None:
        key = ResidueKey(
            chain=expectations.chain, resseq=expectations.unmodified_threonine_residue
        )
        names = {
            atom.resname
            for atom in prepared_atoms
            if atom.residue == key and atom.is_heavy
        }
        modified_ok = modified_ok and names == {"THR"}
        modified_detail += f"; {key.label} resnames={sorted(names)}"
    record("R3", modified_ok, modified_detail)

    terminal_keys = {item.template_key for item in templates}
    record(
        "R4",
        all(template in terminal_keys for template in expectations.terminal_templates),
        f"terminal templates present: {sorted(terminal_keys & set(expectations.terminal_templates))}",
    )
    his = {item.template_key for item in templates if item.resname == "HIS"}
    record(
        "R5",
        expectations.histidine_template is None
        or his == {expectations.histidine_template},
        f"histidine templates={sorted(his)}; expected={expectations.histidine_template}",
    )
    record(
        "R6",
        altloc.short_contacts == (),
        f"altloc residues={len(altloc.choices)}; overrides={len(altloc.override_events)}",
    )
    checks.append(
        _validate_heavy_coordinates(
            source,
            prepared_atoms,
            mapping,
            expectations.tolerance,
            monomers=monomers,
            pdbqt_atoms=pdbqt_atoms,
        )
    )
    prepared_names = {(atom.residue.label, atom.name) for atom in prepared_atoms}
    missing_reconstructions = [
        label
        for label in expectations.reconstructed_atoms
        if label not in {f"{residue}:{name}" for residue, name in prepared_names}
    ]
    record(
        "R8",
        not missing_reconstructions and reconstruction_declared,
        f"reconstructed atoms={list(expectations.reconstructed_atoms)}; "
        f"missing={missing_reconstructions}; declared={reconstruction_declared}",
    )
    atom_types = {str(atom["atom_type"]) for atom in pdbqt_atoms}
    unknown_types = {
        atom_type for atom_type in atom_types if atom_type not in VINA_TYPES
    }
    record(
        "R9",
        not unknown_types and bool(atom_types),
        f"atom types={sorted(atom_types)}",
    )
    record(
        "R10",
        provenance.charge_model == "gasteiger" and abs(charge_sum) > 0,
        f"charge model={provenance.charge_model}; charge sum={charge_sum:.3f}",
    )
    record(
        "R11",
        bool(provenance.tool)
        and bool(provenance.tool_version)
        and bool(provenance.command)
        and bool(provenance.templates)
        and len(provenance.output_sha256) == 64,
        f"tool={provenance.tool} {provenance.tool_version}",
    )
    return tuple(checks)


def _resolve_preparation_altloc(
    atoms: tuple[AtomRecord, ...],
    request: ReceptorPreparationRequest,
    source_sha: str,
    context: AltlocPreparationContext | None,
    terminal_chemistry: TerminalChemistry | None = None,
) -> tuple[AltlocSelection, dict[str, str]]:
    """Resolve using the existing planner and bind qualification provenance."""
    cap = None if terminal_chemistry is None else terminal_chemistry.acetyl_cap
    if context is None:
        if cap is not None:
            raise ValueError("ACE cap requires verified polymer-neighbor context")
        return (
            select_alternate_locations(
                atoms, cutoff=request.altloc_cutoff, policy=request.altloc_policy
            ),
            {},
        )
    if request.altloc_policy not in (
        AltlocPolicy.OCCUPANCY_COMPATIBILITY,
        AltlocPolicy.VALID_ASSIGNMENT,
    ):
        raise ValueError("qualification context requires the compatibility policy")
    if context.source_sha256 != source_sha:
        raise ValueError("altloc qualification source SHA-256 mismatch")
    if context.chain != request.chain or {a.chain for a in atoms} != {context.chain}:
        raise ValueError("altloc qualification chain mismatch")
    plan = plan_alternate_locations(
        atoms,
        origin_id=context.origin_id,
        pocket_residues=context.pocket_residues,
        polymer_neighbors=context.polymer_neighbors,
        cutoff=request.altloc_cutoff,
        acetyl_link=(cap, terminal_chemistry.n_site)
        if cap is not None and terminal_chemistry is not None
        else None,
    )
    selection = select_from_altloc_plan(
        plan,
        reviewed_labels=dict(context.reviewed_labels),
        policy=request.altloc_policy,
    )
    payload = context.record()
    payload["cutoff_angstrom"] = plan.cutoff
    payload["selected_labels"] = selection.labels
    payload["conditional_partial_occupancy"] = plan.conditional_partial_occupancy
    payload["rejected_options"] = plan.rejected_options
    if request.altloc_policy is AltlocPolicy.VALID_ASSIGNMENT:
        payload["selection_policy"] = selection.policy.value
        payload["selection_semantics"] = "screened witness; not joint occupancy"
        payload["selection_reasons"] = {
            choice.residue.label: choice.reason for choice in selection.choices
        }
    return selection, {
        "receptor_origin_id": plan.origin_id,
        "altloc_qualification_context": json.dumps(payload, sort_keys=True),
        "altloc_qualification_digest": canonical_digest(payload),
    }


def prepare_receptor(
    request: ReceptorPreparationRequest,
    *,
    workspace: str | Path,
    expectations: ReceptorExpectations,
    reconstructed_atoms: tuple[str, ...] = (),
    altloc_context: AltlocPreparationContext | None = None,
    terminal_chemistry: TerminalChemistry | None = None,
    qualified_input: QualifiedReceptorInput | None = None,
) -> PreparedReceptor:
    """Prepare and validate one receptor chain.

    With qualification context, resolve the actual input atoms using the
    existing planner. Unresolved or incompatible choices fail before Meeko.

    Raises:
        ValueError: on inconsistent inputs or failed mandatory checks.
        RuntimeError: when the engine fails.
    """
    if request.receptor_id != expectations.receptor_id:
        raise ValueError("request and expectations receptor_id differ.")
    if request.chain != expectations.chain:
        raise ValueError("request and expectations chain differ.")
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)

    source_sha = file_sha256(request.source_cif)
    bound_atoms: tuple[tuple[str, AtomRecord], ...] = ()
    if qualified_input is None:
        atoms = _polymer_only(_read_cif_atoms(request.source_cif, request.chain))
    else:
        if (
            altloc_context is None
            or request.altloc_policy is not AltlocPolicy.VALID_ASSIGNMENT
        ):
            raise ValueError(
                "qualified input requires Valid Assignment and its context"
            )
        bound_atoms = read_qualified_atoms(
            Path(request.source_cif), request.chain, qualified_input
        )
        atoms = tuple(atom for _, atom in bound_atoms)
    selection, altloc_decisions = _resolve_preparation_altloc(
        atoms, request, source_sha, altloc_context, terminal_chemistry
    )
    selected = _selected_atoms(atoms, selection.labels)
    if qualified_input is not None:
        ids = tuple(
            atom_id
            for atom_id, atom in bound_atoms
            if not atom.altloc
            or selection.labels.get(atom.residue.label) == atom.altloc
        )
        if ids != qualified_input.selected_atom_ids:
            raise ValueError(
                "qualified selected atom identities differ from audited witness"
            )
        modeled = {
            atom_id: f"{atom.residue.label}:{atom.name}"
            for atom_id, atom in bound_atoms
            if atom_id in qualified_input.modeled_atom_ids and atom.is_heavy
        }
        if modeled.keys() != set(qualified_input.modeled_atom_ids):
            raise ValueError("qualified modeled atom IDs must denote heavy atoms")
        if not set(expectations.reconstructed_atoms).issubset(modeled.values()):
            raise ValueError(
                "reconstructed atom expectations differ from qualified provenance"
            )
        if reconstructed_atoms and set(reconstructed_atoms) != set(modeled.values()):
            raise ValueError(
                "reconstructed atom declaration differs from qualified provenance"
            )
        expectations = replace(
            expectations, reconstructed_atoms=tuple(modeled.values())
        )
        altloc_decisions["qualified_input"] = json.dumps(
            {
                "raw": {
                    "path": qualified_input.raw_path,
                    "sha256": qualified_input.raw_sha256,
                },
                "parent": {
                    "path": qualified_input.parent_path,
                    "sha256": qualified_input.parent_sha256,
                },
                "derivative_sha256": qualified_input.derivative_sha256,
                "selected_atom_ids": ids,
                "modeled_atom_ids": qualified_input.modeled_atom_ids,
                "modeled_atom_identities": modeled,
                "unknown_b_atom_ids": qualified_input.unknown_b_atom_ids,
            },
            sort_keys=True,
        )

    available = _available_templates()
    policy = TemplatePolicy(
        histidine=expectations.histidine_template or "HIE",
        terminal_chemistry=terminal_chemistry,
    )
    if terminal_chemistry is not None:
        validate_terminal_atom_inventory(selected, terminal_chemistry)
        if len(_ordered_residues(selected)) != expectations.residue_count:
            raise ValueError(
                "declared residue count differs from selected terminal input"
            )
    planned_templates = assign_residue_templates(
        _ordered_residues(selected), available=available, policy=policy
    )
    meeko_argument = meeko_template_argument(planned_templates)

    selected_pdb = work / f"{request.receptor_id}_selected.pdb"
    _write_selected_pdb(
        selected_pdb,
        selected,
        f"SELECTED CONFORMERS FOR {request.receptor_id}; POLICY {request.altloc_policy.value}",
    )
    pdbqt = work / f"{request.receptor_id}.pdbqt"
    parameterised = work / f"{request.receptor_id}.json"
    command = (
        sys.executable,
        _engine_script("mk_prepare_receptor.py"),
        "-i",
        str(selected_pdb),
        "-o",
        str(work / request.receptor_id),
        "-p",
        str(pdbqt),
        "-j",
        str(parameterised),
        "--charge_model",
        request.charge_model,
    )
    if meeko_argument:
        command = command + ("-n", meeko_argument)
    _run(command, work / f"{request.receptor_id}_prepare.log")

    templates = _templates_from_json(parameterised)
    provenance_payload = cast(
        dict[str, dict[str, _MeekoMonomer]], json.loads(parameterised.read_text())
    )
    prepared_atoms = _parse_pdbqt(pdbqt)
    if terminal_chemistry is not None:
        try:
            validate_terminal_backend(
                terminal_chemistry,
                cast(dict[str, TerminalMonomer], provenance_payload["monomers"]),
                {item.residue.label: item.template_key for item in templates},
                tuple(dict(atom) for atom in prepared_atoms),
            )
        except (KeyError, TypeError, IndexError) as error:
            raise ValueError("R4 terminal backend evidence is incomplete") from error
        altloc_decisions["terminal_chemistry"] = json.dumps(
            terminal_chemistry.record(), sort_keys=True
        )
        altloc_decisions["terminal_backend_validation"] = (
            "processed and padded graphs, hydrogen and PDBQT correspondence"
        )
    heavy_prepared = tuple(
        AtomRecord(
            chain=str(item["chain"]),
            resseq=int(item["resseq"]),
            resname=str(item["resname"]),
            name=str(item["name"]),
            element=_element_from_type(str(item["atom_type"]), str(item["name"])),
            x=float(item["x"]),
            y=float(item["y"]),
            z=float(item["z"]),
            icode=str(item["icode"]),
        )
        for item in prepared_atoms
    )
    mapping = map_prepared_to_source(selected, heavy_prepared)
    provenance = PreparationProvenance(
        tool="meeko",
        tool_version=_meeko_version(),
        command=tuple(command),
        input_sha256=source_sha,
        output_sha256=file_sha256(pdbqt),
        charge_model=request.charge_model,
        created_utc=datetime.now(timezone.utc).isoformat(),
        templates={item.residue.label: item.template_key for item in templates},
        decisions={
            "altloc_policy": request.altloc_policy.value,
            "altloc_overrides": "; ".join(selection.override_events),
            "template_argument": meeko_argument,
            "coordinate_tolerance_angstrom": str(expectations.tolerance),
            "coordinate_metric": "max_mapped_atom_euclidean_displacement",
            "histidine_template_convention": policy.histidine,
            **altloc_decisions,
        },
    )
    checks = _validate(
        expectations=expectations,
        source=selected,
        prepared_atoms=heavy_prepared,
        mapping=mapping,
        templates=templates,
        altloc=selection,
        provenance=provenance,
        source_sha256=source_sha,
        charge_sum=sum(item["charge"] for item in prepared_atoms),
        reconstruction_declared=True,
        pdbqt_atoms=prepared_atoms,
        monomers=provenance_payload.get("monomers"),
    )
    record = PreparedReceptor(
        receptor_id=request.receptor_id,
        source_path=str(request.source_cif),
        source_sha256=source_sha,
        selected_pdb_path=str(selected_pdb),
        selected_pdb_sha256=file_sha256(selected_pdb),
        pdbqt_path=str(pdbqt),
        pdbqt_sha256=file_sha256(pdbqt),
        json_path=str(parameterised),
        json_sha256=file_sha256(parameterised),
        atoms=len(prepared_atoms),
        heavy_atoms=sum(1 for atom in heavy_prepared if atom.element != "H"),
        residues=len(
            {(atom.chain, atom.resseq, atom.icode) for atom in heavy_prepared}
        ),
        altloc=selection,
        templates=templates,
        provenance=provenance,
        checks=checks,
    )
    if not record.passed:
        failures = [
            check.check_id for check in checks if check.status is PreparationStatus.FAIL
        ]
        raise ValueError(f"receptor preparation failed checks: {failures}")
    return record


def _meeko_version() -> str:
    """Return the installed Meeko version."""
    import importlib.metadata

    return importlib.metadata.version("meeko")


def load_prepared_receptor(
    *,
    receptor_id: str,
    source_cif: str,
    chain: str,
    pdbqt_path: str,
    json_path: str,
    selected_pdb_path: str,
    expectations: ReceptorExpectations,
    tool: str,
    tool_version: str,
    command: tuple[str, ...],
    charge_model: str,
    decisions: dict[str, str],
) -> PreparedReceptor:
    """Validate an existing prepared receptor without re-preparing it.

    Used for the frozen CP-107 4CFVA artifact. Templates and altloc choices are
    inferred from the artifact and checked against the source.
    """
    if (
        decisions.get("altloc_policy", "occupancy_clash_letter")
        != "occupancy_clash_letter"
    ):
        raise ValueError("historical loader requires the legacy altloc policy")
    source_sha = file_sha256(source_cif)
    source_atoms = _polymer_only(_read_pdb_atoms(selected_pdb_path, chain))
    prepared_atoms = _parse_pdbqt(Path(pdbqt_path))
    heavy = tuple(
        AtomRecord(
            chain=str(item["chain"]),
            resseq=int(item["resseq"]),
            resname=str(item["resname"]),
            name=str(item["name"]),
            element=_element_from_type(str(item["atom_type"]), str(item["name"])),
            x=float(item["x"]),
            y=float(item["y"]),
            z=float(item["z"]),
            icode=str(item["icode"]),
        )
        for item in prepared_atoms
    )
    inferred = _infer_altloc_choices(source_atoms, heavy)
    source_selected = _selected_atoms(source_atoms, inferred)
    mapping = map_prepared_to_source(source_selected, heavy)
    templates = _templates_from_json(Path(json_path))

    choices: list[AltlocChoice] = []
    for label, letter in sorted(inferred.items()):
        chain_id, _, rest = label.partition(":")
        key = _key_from_label(chain_id, rest)
        conformer = [
            atom
            for atom in source_atoms
            if atom.residue.label == label and atom.altloc == letter
        ]
        choices.append(
            AltlocChoice(
                residue=key,
                label=letter,
                occupancy=sum(atom.occupancy for atom in conformer)
                / max(1, len(conformer)),
                bfactor=sum(cast(float, atom.bfactor) for atom in conformer)
                / max(1, len(conformer)),
                reason="inferred from prepared coordinates",
            )
        )
    altloc = AltlocSelection(
        policy=AltlocPolicy.OCCUPANCY_CLASH_LETTER,
        choices=tuple(choices),
        override_events=(),
        short_contacts=count_short_contacts(
            _selected_atoms(source_atoms, inferred), 2.0
        ),
    )
    provenance = PreparationProvenance(
        tool=tool,
        tool_version=tool_version,
        command=tuple(command),
        input_sha256=source_sha,
        output_sha256=file_sha256(Path(pdbqt_path)),
        charge_model=charge_model,
        created_utc=datetime.now(timezone.utc).isoformat(),
        templates={item.residue.label: item.template_key for item in templates},
        decisions=decisions,
    )
    checks = _validate(
        expectations=expectations,
        source=source_selected,
        prepared_atoms=heavy,
        mapping=mapping,
        templates=templates,
        altloc=altloc,
        provenance=provenance,
        source_sha256=source_sha,
        charge_sum=sum(item["charge"] for item in prepared_atoms),
        reconstruction_declared="RECONSTRUCTED" in Path(selected_pdb_path).read_text(),
        pdbqt_atoms=prepared_atoms,
        monomers=cast(
            dict[str, dict[str, _MeekoMonomer]], json.loads(Path(json_path).read_text())
        ).get("monomers"),
    )
    record = PreparedReceptor(
        receptor_id=receptor_id,
        source_path=str(source_cif),
        source_sha256=source_sha,
        selected_pdb_path=str(selected_pdb_path),
        selected_pdb_sha256=file_sha256(Path(selected_pdb_path)),
        pdbqt_path=str(pdbqt_path),
        pdbqt_sha256=file_sha256(Path(pdbqt_path)),
        json_path=str(json_path),
        json_sha256=file_sha256(Path(json_path)),
        atoms=len(prepared_atoms),
        heavy_atoms=sum(1 for atom in heavy if atom.element != "H"),
        residues=len({(atom.chain, atom.resseq, atom.icode) for atom in heavy}),
        altloc=altloc,
        templates=templates,
        provenance=provenance,
        checks=checks,
    )
    if not record.passed:
        failures = [
            check.check_id for check in checks if check.status is PreparationStatus.FAIL
        ]
        raise ValueError(f"existing receptor failed checks: {failures}")
    return record
