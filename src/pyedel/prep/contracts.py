"""Immutable contracts for package-controlled molecular preparation.

The value objects in this module are pure: they validate their own invariants,
carry provenance, and perform no I/O. External engines are used only through the
adapters in :mod:`pyedel.prep.receptor` and :mod:`pyedel.prep.ligand`.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import cast

from pyedel.prep._validation import require_type

__all__ = [
    "AltlocChoice",
    "AltlocPolicy",
    "AltlocPreparationContext",
    "AltlocSelection",
    "AtomIdentityMapping",
    "AtomRecord",
    "LigandPreparationRequest",
    "PilotJob",
    "PreparationCheck",
    "PreparationProvenance",
    "PreparationStatus",
    "PreparedChemicalState",
    "PreparedLigand",
    "PreparedReceptor",
    "ReceptorPreparationRequest",
    "ResidueKey",
    "ResidueTemplateAssignment",
    "NTerminalState",
    "CTerminalState",
    "TerminalChemistry",
    "QualifiedReceptorInput",
]


_IDENTIFIER_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]*")
_RECEPTOR_ID_PATTERN = re.compile(r"[A-Za-z0-9]{4}[A-Za-z0-9]?")
_ELEMENT_PATTERN = re.compile(r"[A-Z][a-z]?")


class PreparationStatus(StrEnum):
    """Outcome of one preparation or input-set check."""

    PASS = "PASS"
    FAIL = "FAIL"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class AltlocPolicy(StrEnum):
    """Supported deterministic alternate-location policies."""

    OCCUPANCY_CLASH_LETTER = "occupancy_clash_letter"
    OCCUPANCY_COMPATIBILITY = "occupancy_compatibility"
    VALID_ASSIGNMENT = "valid_assignment"


def _text(field_name: str, value: object) -> str:
    """Require a non-empty, trimmed string."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value:
        raise ValueError(f"{field_name} must not be empty.")
    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")
    return value


def _sha256(field_name: str, value: object) -> str:
    """Require a lowercase SHA-256 hex digest."""
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{field_name} must be a lowercase SHA-256 digest.")
    return value


def _require_template_entries(value: object) -> None:
    """Validate untrusted provenance entries after its container check."""
    if not isinstance(value, dict):
        raise ValueError("templates must be a non-empty mapping.")
    entries = cast(Mapping[object, object], value)
    if not all(
        isinstance(key, str) and isinstance(item, str) for key, item in entries.items()
    ):
        raise ValueError("templates keys and values must be strings.")


def _require_box(field_name: str, value: object) -> None:
    """Validate one pilot coordinate tuple without changing accepted numbers."""
    if not isinstance(value, tuple):
        raise ValueError(f"{field_name} must be a 3-tuple.")
    items = cast(tuple[object, ...], value)
    if len(items) != 3:
        raise ValueError(f"{field_name} must be a 3-tuple.")
    if not all(isinstance(item, (int, float)) for item in items):
        raise ValueError(f"{field_name} must contain numbers.")
    numbers = cast(tuple[int | float, ...], items)
    if field_name == "box_size" and any(item <= 0 for item in numbers):
        raise ValueError("box_size must contain positive numbers.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ResidueKey:
    """One residue identified by chain, author sequence number and insertion code."""

    chain: str
    resseq: int
    icode: str = ""

    def __post_init__(self) -> None:
        """Validate the residue key."""
        _text("chain", self.chain)
        require_type(self.resseq, int, "resseq must be an integer.")
        require_type(self.icode, str, "icode must be a string.")
        if self.icode != self.icode.strip():
            raise ValueError("icode must not contain surrounding whitespace.")

    @property
    def label(self) -> str:
        """Return the ``chain:resseq`` planning label."""
        return f"{self.chain}:{self.resseq}{self.icode}"


class NTerminalState(StrEnum):
    """Requested N-terminal model state, not measured sample chemistry."""

    FREE_PROTONATED = "free_protonated"
    N_ACETYLATED = "n_acetylated"


class CTerminalState(StrEnum):
    """Supported explicit C-terminal model state."""

    FREE_CARBOXYLATE = "free_carboxylate"


@dataclass(frozen=True, slots=True, kw_only=True)
class TerminalChemistry:
    """Site-bound model declaration for one peptide chain.

    The N site is the first amino-acid residue, not the acetyl cap.
    A cap must already exist in the coordinate input. This declaration
    neither reconstructs atoms nor establishes chemical validity.
    """

    n_site: ResidueKey
    c_site: ResidueKey
    n_state: NTerminalState
    c_state: CTerminalState
    acetyl_cap: ResidueKey | None = None

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.n_site), ResidueKey) or not isinstance(
            cast(object, self.c_site), ResidueKey
        ):
            raise ValueError("terminal sites must be ResidueKey values.")
        if self.n_site == self.c_site or self.n_site.chain != self.c_site.chain:
            raise ValueError("terminal sites must be distinct and on one chain.")
        if not isinstance(cast(object, self.n_state), NTerminalState) or not isinstance(
            cast(object, self.c_state), CTerminalState
        ):
            raise ValueError("terminal states must be explicit enum values.")
        if self.n_state is NTerminalState.N_ACETYLATED:
            cap = self.acetyl_cap
            if (
                not isinstance(cap, ResidueKey)
                or cap.chain != self.n_site.chain
                or cap in (self.n_site, self.c_site)
            ):
                raise ValueError("N-acetylation requires a distinct cap on one chain.")
        elif self.acetyl_cap is not None:
            raise ValueError("free N terminus must not declare an acetyl cap.")

    def record(self) -> dict[str, object]:
        """Serialize the sites and states without backend template names."""
        return {
            "n_site": self.n_site.label,
            "c_site": self.c_site.label,
            "n_state": self.n_state.value,
            "c_state": self.c_state.value,
            "acetyl_cap": None if self.acetyl_cap is None else self.acetyl_cap.label,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class QualifiedReceptorInput:
    """Caller-audited derivative lineage and atom identities for one witness."""

    raw_path: str
    raw_sha256: str
    parent_path: str
    parent_sha256: str
    derivative_sha256: str
    selected_atom_ids: tuple[str, ...]
    modeled_atom_ids: tuple[str, ...] = ()
    unknown_b_atom_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _text("raw_path", self.raw_path)
        _text("parent_path", self.parent_path)
        for name, value in (
            ("raw_sha256", self.raw_sha256),
            ("parent_sha256", self.parent_sha256),
            ("derivative_sha256", self.derivative_sha256),
        ):
            _sha256(name, value)
        for ids in (
            self.selected_atom_ids,
            self.modeled_atom_ids,
            self.unknown_b_atom_ids,
        ):
            if len(set(ids)) != len(ids):
                raise ValueError("qualified atom IDs must be unique")
            for atom_id in ids:
                _text("atom ID", atom_id)
        if not self.selected_atom_ids:
            raise ValueError("qualified selection must not be empty")
        if (
            not set(self.unknown_b_atom_ids)
            <= set(self.modeled_atom_ids)
            <= set(self.selected_atom_ids)
        ):
            raise ValueError(
                "qualified modeled and unknown B-factor IDs must belong to the selected witness"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class AtomRecord:
    """One atom as read from a coordinate file, independent of any parser."""

    chain: str
    resseq: int
    resname: str
    name: str
    element: str
    x: float
    y: float
    z: float
    icode: str = ""
    altloc: str = ""
    occupancy: float = 1.0
    bfactor: float | None = 0.0

    def __post_init__(self) -> None:
        """Validate the atom record."""
        for field_name in ("chain", "resname", "name"):
            _text(field_name, getattr(self, field_name))
        if _ELEMENT_PATTERN.fullmatch(self.element) is None:
            raise ValueError("element must be a chemical element symbol.")
        require_type(self.resseq, int, "resseq must be an integer.")
        require_type(self.icode, str, "icode must be a trimmed string.")
        if self.icode != self.icode.strip():
            raise ValueError("icode must be a trimmed string.")
        require_type(self.altloc, str, "altloc must be a trimmed string.")
        if self.altloc != self.altloc.strip():
            raise ValueError("altloc must be a trimmed string.")
        for field_name, value in (
            ("x", self.x),
            ("y", self.y),
            ("z", self.z),
            ("occupancy", self.occupancy),
        ):
            require_type(value, (int, float), f"{field_name} must be numeric.")

        if self.bfactor is not None and not isinstance(
            cast(object, self.bfactor), (int, float)
        ):
            raise ValueError("bfactor must be numeric or unknown")

    @property
    def residue(self) -> ResidueKey:
        """Return the residue that owns this atom."""
        return ResidueKey(chain=self.chain, resseq=self.resseq, icode=self.icode)

    @property
    def is_heavy(self) -> bool:
        """Return whether the atom is not hydrogen."""
        return self.element != "H"


@dataclass(frozen=True, slots=True, kw_only=True)
class AltlocChoice:
    """One recorded alternate-location decision."""

    residue: ResidueKey
    label: str
    occupancy: float
    bfactor: float | None
    reason: str

    def __post_init__(self) -> None:
        """Validate the decision."""
        require_type(self.residue, ResidueKey, "residue must be a ResidueKey.")
        _text("label", self.label)
        _text("reason", self.reason)


@dataclass(frozen=True, slots=True, kw_only=True)
class AltlocSelection:
    """Deterministic alternate-location selection for one chain."""

    policy: AltlocPolicy
    choices: tuple[AltlocChoice, ...]
    override_events: tuple[str, ...]
    short_contacts: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the selection."""
        require_type(self.policy, AltlocPolicy, "policy must be an AltlocPolicy.")
        labels = [choice.residue.label for choice in self.choices]
        if len(set(labels)) != len(labels):
            raise ValueError("choices must not repeat a residue.")
        if self.short_contacts:
            raise ValueError("a prepared selection must not leave short contacts.")

    @property
    def labels(self) -> dict[str, str]:
        """Return residue label -> chosen altloc label."""
        return {choice.residue.label: choice.label for choice in self.choices}


@dataclass(frozen=True, slots=True, kw_only=True)
class AltlocPreparationContext:
    """Caller-verified qualification context for one frozen receptor origin.

    The caller verifies topology, pocket mapping and the evidence digest.
    The adapter checks source and chain binding and rebuilds the plan from
    the atoms it actually reads. Reviewed labels are constraints, not a
    way to bypass the planner.
    """

    origin_id: str
    source_sha256: str
    chain: str
    qualification_evidence_sha256: str
    pocket_residues: frozenset[ResidueKey]
    polymer_neighbors: tuple[tuple[ResidueKey, ResidueKey], ...]
    reviewed_labels: tuple[tuple[ResidueKey, str], ...] = ()

    def __post_init__(self) -> None:
        """Reject malformed or internally inconsistent context."""
        _text("origin_id", self.origin_id)
        _text("chain", self.chain)
        _sha256("source_sha256", self.source_sha256)
        _sha256("qualification_evidence_sha256", self.qualification_evidence_sha256)
        pocket = cast(object, self.pocket_residues)
        neighbors = cast(object, self.polymer_neighbors)
        reviewed = cast(object, self.reviewed_labels)
        if not isinstance(pocket, frozenset):
            raise ValueError("pocket_residues must be a frozenset.")
        if not isinstance(neighbors, tuple) or not isinstance(reviewed, tuple):
            raise ValueError("polymer_neighbors and reviewed_labels must be tuples.")
        entries = cast(
            tuple[object, ...], (*self.polymer_neighbors, *self.reviewed_labels)
        )
        if any(
            not isinstance(pair, tuple) or len(cast(tuple[object, ...], pair)) != 2
            for pair in entries
        ):
            raise ValueError("context entries must be pairs.")
        keys: tuple[object, ...] = (
            *self.pocket_residues,
            *(key for pair in self.polymer_neighbors for key in pair),
            *(key for key, _ in self.reviewed_labels),
        )
        if any(
            not isinstance(cast(object, key), ResidueKey) or key.chain != self.chain
            for key in keys
        ):
            raise ValueError("context residue keys must belong to the declared chain.")
        if len(dict(self.reviewed_labels)) != len(self.reviewed_labels):
            raise ValueError("reviewed labels must not repeat a residue.")
        for _, label in self.reviewed_labels:
            _text("reviewed label", label)

    def record(self) -> dict[str, object]:
        """Return a deterministic, JSON-compatible qualification record."""
        return {
            "origin_id": self.origin_id,
            "source_sha256": self.source_sha256,
            "chain": self.chain,
            "qualification_evidence_sha256": self.qualification_evidence_sha256,
            "pocket_residues": sorted(key.label for key in self.pocket_residues),
            "polymer_neighbors": sorted(
                (left.label, right.label) for left, right in self.polymer_neighbors
            ),
            "reviewed_labels": {
                key.label: label for key, label in self.reviewed_labels
            },
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ResidueTemplateAssignment:
    """One explicit residue-template decision."""

    residue: ResidueKey
    resname: str
    template_key: str
    reason: str

    def __post_init__(self) -> None:
        """Validate the assignment."""
        require_type(self.residue, ResidueKey, "residue must be a ResidueKey.")
        _text("resname", self.resname)
        _text("template_key", self.template_key)
        _text("reason", self.reason)


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedChemicalState:
    """Declared chemical state of one prepared ligand.

    Identity (the compound) is separate from state (protonation, tautomer and
    stereochemistry). A prepared state never asserts an experimentally
    established microstate.
    """

    compound_id: str
    state_label: str
    formal_charge: int
    protonation_note: str
    tautomer_note: str
    stereochemistry_note: str
    identity_inchikey: str

    def __post_init__(self) -> None:
        """Validate the chemical state."""
        if (
            _IDENTIFIER_PATTERN.fullmatch(_text("compound_id", self.compound_id))
            is None
        ):
            raise ValueError("compound_id must be a stable identifier.")
        _text("state_label", self.state_label)
        require_type(self.formal_charge, int, "formal_charge must be an integer.")
        for field_name in (
            "protonation_note",
            "tautomer_note",
            "stereochemistry_note",
        ):
            _text(field_name, getattr(self, field_name))
        if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", self.identity_inchikey) is None:
            raise ValueError("identity_inchikey must be a standard InChIKey.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AtomIdentityMapping:
    """Mapping of one prepared atom back to its source atom."""

    source_index: int
    prepared_serial: int
    name: str
    element: str

    def __post_init__(self) -> None:
        """Validate the mapping entry."""
        require_type(
            self.source_index, int, "source_index must be a non-negative integer."
        )
        if self.source_index < 0:
            raise ValueError("source_index must be a non-negative integer.")
        require_type(
            self.prepared_serial, int, "prepared_serial must be a non-negative integer."
        )
        if self.prepared_serial < 0:
            raise ValueError("prepared_serial must be a non-negative integer.")
        _text("name", self.name)
        if _ELEMENT_PATTERN.fullmatch(self.element) is None:
            raise ValueError("element must be a chemical element symbol.")


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparationCheck:
    """Result of one named preparation check."""

    check_id: str
    status: PreparationStatus
    detail: str

    def __post_init__(self) -> None:
        """Validate the check record."""
        _text("check_id", self.check_id)
        require_type(
            self.status, PreparationStatus, "status must be a PreparationStatus."
        )
        require_type(self.detail, str, "detail must be a string.")


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparationProvenance:
    """Tool, input, output and policy record for one prepared artifact."""

    tool: str
    tool_version: str
    command: tuple[str, ...]
    input_sha256: str
    output_sha256: str
    charge_model: str
    created_utc: str
    templates: dict[str, str]
    decisions: dict[str, str]

    def __post_init__(self) -> None:
        """Validate the provenance record."""
        _text("tool", self.tool)
        _text("tool_version", self.tool_version)
        require_type(self.command, tuple, "command must be a non-empty tuple.")
        if not self.command:
            raise ValueError("command must be a non-empty tuple.")
        _sha256("input_sha256", self.input_sha256)
        _sha256("output_sha256", self.output_sha256)
        _text("charge_model", self.charge_model)
        _text("created_utc", self.created_utc)
        require_type(self.templates, dict, "templates must be a non-empty mapping.")
        if not self.templates:
            raise ValueError("templates must be a non-empty mapping.")
        require_type(self.decisions, dict, "decisions must be a mapping.")
        _require_template_entries(self.templates)

    def record(self) -> dict[str, object]:
        """Return a deterministic serialization record."""
        return {
            "tool": self.tool,
            "tool_version": self.tool_version,
            "command": list(self.command),
            "input_sha256": self.input_sha256,
            "output_sha256": self.output_sha256,
            "charge_model": self.charge_model,
            "created_utc": self.created_utc,
            "templates": dict(sorted(self.templates.items())),
            "decisions": dict(sorted(self.decisions.items())),
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorPreparationRequest:
    """Inputs required to prepare one receptor chain from one frozen entry."""

    receptor_id: str
    source_cif: str
    chain: str
    template_policy: str
    charge_model: str = "gasteiger"
    altloc_cutoff: float = 2.0
    altloc_policy: AltlocPolicy = AltlocPolicy.OCCUPANCY_COMPATIBILITY

    def __post_init__(self) -> None:
        """Validate the request without touching the filesystem."""
        if (
            _RECEPTOR_ID_PATTERN.fullmatch(_text("receptor_id", self.receptor_id))
            is None
        ):
            raise ValueError("receptor_id must look like a PDB chain identifier.")
        _text("source_cif", self.source_cif)
        _text("chain", self.chain)
        if len(self.chain) != 1:
            raise ValueError("chain must be a single-character label chain.")
        _text("template_policy", self.template_policy)
        _text("charge_model", self.charge_model)
        require_type(
            self.altloc_cutoff, (int, float), "altloc_cutoff must be a positive number."
        )
        if self.altloc_cutoff <= 0:
            raise ValueError("altloc_cutoff must be a positive number.")
        require_type(
            self.altloc_policy, AltlocPolicy, "altloc_policy must be an AltlocPolicy."
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedReceptor:
    """Validated prepared receptor artifact and its evidence."""

    receptor_id: str
    source_path: str
    source_sha256: str
    selected_pdb_path: str
    selected_pdb_sha256: str
    pdbqt_path: str
    pdbqt_sha256: str
    json_path: str
    json_sha256: str
    atoms: int
    heavy_atoms: int
    residues: int
    altloc: AltlocSelection
    templates: tuple[ResidueTemplateAssignment, ...]
    provenance: PreparationProvenance
    checks: tuple[PreparationCheck, ...]

    def __post_init__(self) -> None:
        """Validate the prepared receptor record."""
        if (
            _RECEPTOR_ID_PATTERN.fullmatch(_text("receptor_id", self.receptor_id))
            is None
        ):
            raise ValueError("receptor_id must look like a PDB chain identifier.")
        for field_name in (
            "selected_pdb_sha256",
            "pdbqt_sha256",
            "json_sha256",
            "source_sha256",
        ):
            _sha256(field_name, getattr(self, field_name))
        require_type(self.altloc, AltlocSelection, "altloc must be an AltlocSelection.")
        require_type(self.templates, tuple, "templates must be a non-empty tuple.")
        if not self.templates:
            raise ValueError("templates must be a non-empty tuple.")
        require_type(
            self.provenance,
            PreparationProvenance,
            "provenance must be a PreparationProvenance.",
        )
        require_type(self.checks, tuple, "checks must be a tuple.")
        for field_name in ("atoms", "heavy_atoms", "residues"):
            require_type(
                getattr(self, field_name),
                int,
                f"{field_name} must be a positive integer.",
            )
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")

    @property
    def passed(self) -> bool:
        """Return whether every check passed."""
        return all(check.status is PreparationStatus.PASS for check in self.checks)


@dataclass(frozen=True, slots=True, kw_only=True)
class LigandPreparationRequest:
    """Inputs required to prepare one ligand chemical state."""

    compound_id: str
    state: PreparedChemicalState
    source_smiles: str
    seed: int = 20261110
    mmff_max_iterations: int = 2000
    charge_model: str = "gasteiger"

    def __post_init__(self) -> None:
        """Validate the request."""
        _text("compound_id", self.compound_id)
        require_type(
            self.state, PreparedChemicalState, "state must be a PreparedChemicalState."
        )
        if self.compound_id != self.state.compound_id:
            raise ValueError("state compound_id must match the request compound_id.")
        _text("source_smiles", self.source_smiles)
        require_type(self.seed, int, "seed must be an integer.")
        require_type(
            self.mmff_max_iterations, int, "mmff_max_iterations must be positive."
        )
        if self.mmff_max_iterations <= 0:
            raise ValueError("mmff_max_iterations must be positive.")
        _text("charge_model", self.charge_model)


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedLigand:
    """Validated prepared ligand artifact and its evidence."""

    compound_id: str
    state: PreparedChemicalState
    prepared_inchikey: str
    prepared_charge: int
    pdbqt_path: str
    pdbqt_sha256: str
    atoms: int
    heavy_atoms: int
    torsdof: int
    mapping: tuple[AtomIdentityMapping, ...]
    provenance: PreparationProvenance
    checks: tuple[PreparationCheck, ...]

    def __post_init__(self) -> None:
        """Validate the prepared ligand record."""
        _text("compound_id", self.compound_id)
        require_type(
            self.state, PreparedChemicalState, "state must be a PreparedChemicalState."
        )
        if self.compound_id != self.state.compound_id:
            raise ValueError("state compound_id must match the prepared compound_id.")
        require_type(self.prepared_inchikey, str, "prepared_inchikey must be a string.")
        require_type(self.prepared_charge, int, "prepared_charge must be an integer.")
        _sha256("pdbqt_sha256", self.pdbqt_sha256)
        require_type(self.mapping, tuple, "mapping must be a non-empty tuple.")
        if not self.mapping:
            raise ValueError("mapping must be a non-empty tuple.")
        require_type(
            self.provenance,
            PreparationProvenance,
            "provenance must be a PreparationProvenance.",
        )
        for field_name in ("atoms", "heavy_atoms"):
            require_type(
                getattr(self, field_name),
                int,
                f"{field_name} must be a positive integer.",
            )
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")
        require_type(self.torsdof, int, "torsdof must be a non-negative integer.")
        if self.torsdof < 0:
            raise ValueError("torsdof must be a non-negative integer.")

    @property
    def passed(self) -> bool:
        """Return whether every check passed."""
        return all(check.status is PreparationStatus.PASS for check in self.checks)


@dataclass(frozen=True, slots=True, kw_only=True)
class PilotJob:
    """One explicit receptor x ligand-state execution planning row."""

    job_id: str
    receptor_id: str
    compound_id: str
    state_label: str
    exhaustiveness: int
    seed: int
    box_center: tuple[float, float, float]
    box_size: tuple[float, float, float]
    phase: int
    t8_context: str
    pilot_use: str

    def __post_init__(self) -> None:
        """Validate the job row."""
        _text("job_id", self.job_id)
        _text("receptor_id", self.receptor_id)
        _text("compound_id", self.compound_id)
        _text("state_label", self.state_label)
        if self.exhaustiveness not in (1, 8):
            raise ValueError("exhaustiveness must be 1 or 8 in this pilot.")
        require_type(self.seed, int, "seed must be an integer.")
        for field_name in ("box_center", "box_size"):
            _require_box(field_name, getattr(self, field_name))
        if self.phase not in (1, 2):
            raise ValueError("phase must be 1 or 2.")
        _text("t8_context", self.t8_context)
        _text("pilot_use", self.pilot_use)
