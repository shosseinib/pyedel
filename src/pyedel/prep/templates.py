"""Deterministic residue and terminal-template assignment.

The rules are explicit and fail closed: a residue without a supported template
stops preparation instead of being renamed, deleted or silently substituted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

from pyedel.prep._validation import require_type

from pyedel.prep.contracts import (
    AtomRecord,
    NTerminalState,
    ResidueKey,
    ResidueTemplateAssignment,
    TerminalChemistry,
)


__all__ = [
    "TemplatePolicy",
    "assign_residue_templates",
    "meeko_template_argument",
    "validate_terminal_atom_inventory",
]


def _require_modified(value: object) -> None:
    """Validate the runtime template-name container and its entries."""
    if not isinstance(value, tuple) or not all(
        isinstance(name, str) and name for name in cast(tuple[object, ...], value)
    ):
        raise ValueError("modified must be a tuple of template names.")


@dataclass(frozen=True, slots=True, kw_only=True)
class TemplatePolicy:
    """Names and conventions used by the assignment."""

    histidine: str = "HIE"
    modified: tuple[str, ...] = ("TPO", "SEP", "PTR")
    force_termini: bool = True
    terminal_chemistry: TerminalChemistry | None = None

    def __post_init__(self) -> None:
        """Validate the policy."""
        require_type(
            self.histidine, str, "histidine must be a non-empty template name."
        )
        if not self.histidine:
            raise ValueError("histidine must be a non-empty template name.")
        _require_modified(self.modified)
        require_type(self.force_termini, bool, "force_termini must be a boolean.")
        if self.terminal_chemistry is not None:
            if not isinstance(cast(object, self.terminal_chemistry), TerminalChemistry):
                raise ValueError("terminal_chemistry must be a TerminalChemistry.")
            if not self.force_termini:
                raise ValueError("explicit terminal chemistry requires force_termini.")


def _pick(candidates: tuple[str, ...], available: frozenset[str]) -> str | None:
    """Return the first candidate present in the available template set."""
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def _validate_terminal_sites(
    residues: tuple[tuple[ResidueKey, str], ...],
    chemistry: TerminalChemistry,
) -> None:
    """Bind declared terminal sites to chain order, never sequence arithmetic."""
    offset = int(chemistry.n_state is NTerminalState.N_ACETYLATED)
    if len(residues) < 2 + offset or any(
        key.chain != chemistry.n_site.chain for key, _ in residues
    ):
        raise ValueError("explicit terminal chemistry requires one peptide chain.")
    keys = tuple(key for key, _ in residues)
    if len(set(keys)) != len(keys):
        raise ValueError("residues must not repeat a residue key.")
    if residues[offset][0] != chemistry.n_site or residues[-1][0] != chemistry.c_site:
        raise ValueError("declared terminal sites do not match chain boundaries.")
    caps = tuple(key for key, name in residues if name == "ACE")
    if offset:
        if residues[0] != (chemistry.acetyl_cap, "ACE") or caps != (
            chemistry.acetyl_cap,
        ):
            raise ValueError("declared ACE cap must be the unique first residue.")
    elif caps:
        raise ValueError("free N terminus is incompatible with an ACE cap.")


def validate_terminal_atom_inventory(
    atoms: tuple[AtomRecord, ...], chemistry: TerminalChemistry
) -> None:
    """Require selected terminal heavy atoms before backend preparation.

    Inventory only: not a bond, charge or geometry check. The input must
    already have one selected conformer per residue.
    """
    residues = tuple(dict.fromkeys((atom.residue, atom.resname) for atom in atoms))
    _validate_terminal_sites(residues, chemistry)
    requirements = {
        chemistry.n_site: {"N": "N", "CA": "C"},
        chemistry.c_site: {"C": "C", "O": "O", "OXT": "O"},
    }
    if chemistry.acetyl_cap is not None:
        requirements[chemistry.acetyl_cap] = {"C": "C", "O": "O", "CH3": "C"}
    for key, expected in requirements.items():
        heavy = tuple(atom for atom in atoms if atom.residue == key and atom.is_heavy)
        names = {atom.name: atom.element for atom in heavy}
        if len(names) != len(heavy) or any(
            names.get(name) != element for name, element in expected.items()
        ):
            raise ValueError(f"invalid terminal heavy-atom inventory at {key.label}.")
        if key == chemistry.acetyl_cap and names != expected:
            raise ValueError(f"unexpected ACE heavy atoms at {key.label}.")


def assign_residue_templates(
    residues: tuple[tuple[ResidueKey, str], ...],
    *,
    available: frozenset[str],
    policy: TemplatePolicy | None = None,
) -> tuple[ResidueTemplateAssignment, ...]:
    """Assign one template key per residue in chain order.

    With explicit terminal chemistry, bind the sites and require the exact
    terminal template keys. With no declaration, retain the historical
    observed-edge template convention and its fallback. Interior residues
    use the fixed histidine convention or their residue template names.

    Raises:
        ValueError: if a residue has no supported template.
    """
    policy = policy or TemplatePolicy()
    require_type(residues, tuple, "residues must be a non-empty tuple.")
    if not residues:
        raise ValueError("residues must be a non-empty tuple.")
    require_type(
        available, frozenset, "available must be a frozenset of template keys."
    )
    labels = [key.label for key, _ in residues]
    if len(set(labels)) != len(labels):
        raise ValueError("residues must not repeat a residue key.")

    chemistry = policy.terminal_chemistry
    if chemistry is not None:
        _validate_terminal_sites(residues, chemistry)

    assignments: list[ResidueTemplateAssignment] = []
    for position, (key, resname) in enumerate(residues):
        candidates: tuple[str, ...]
        reason: str
        if chemistry is not None and key == chemistry.acetyl_cap:
            candidates = ("ACE",)
            reason = "declared N-acetyl cap"
        elif chemistry is not None and key == chemistry.n_site:
            base = policy.histidine if resname == "HIS" else resname
            candidates = (
                (f"N{base}",)
                if chemistry.n_state is NTerminalState.FREE_PROTONATED
                else (base,)
            )
            reason = f"declared N-terminal state: {chemistry.n_state.value}"
        elif chemistry is not None and key == chemistry.c_site:
            base = policy.histidine if resname == "HIS" else resname
            candidates = (f"C{base}",)
            reason = f"declared C-terminal state: {chemistry.c_state.value}"
        elif policy.force_termini and position == 0:
            candidates = (f"N{resname}", resname)
            reason = "N-terminal template"
        elif policy.force_termini and position == len(residues) - 1:
            candidates = (f"C{resname}", resname)
            reason = "C-terminal template"
        elif resname == "HIS":
            candidates = (policy.histidine,)
            reason = "fixed histidine tautomer convention"
        elif resname in policy.modified:
            candidates = (resname,)
            reason = "modified residue state"
        else:
            candidates = (resname,)
            reason = "standard residue template"
        template = _pick(candidates, available)
        if template is None:
            raise ValueError(
                f"no supported template for {key.label} {resname}; tried {candidates}"
            )
        if template != candidates[0]:
            reason = f"{reason}; terminal variant unavailable, used {template}"
        assignments.append(
            ResidueTemplateAssignment(
                residue=key, resname=resname, template_key=template, reason=reason
            )
        )
    return tuple(assignments)


def meeko_template_argument(
    assignments: tuple[ResidueTemplateAssignment, ...],
) -> str:
    """Return the Meeko ``--set_template`` argument for these assignments.

    Only residues whose template differs from the input name need an explicit
    assignment; the rest resolve to their own name.
    """
    if not assignments:
        raise ValueError("assignments must not be empty.")
    parts = [
        f"{item.residue.chain}:{item.residue.resseq}{item.residue.icode}"
        f"={item.template_key}"
        for item in assignments
        if item.template_key != item.resname
    ]
    return ",".join(parts)
