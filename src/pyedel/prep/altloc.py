"""Deterministic alternate-location screening and assignment selection.

The old letter policy is available only as an explicit historical replay policy.
The compatibility policy preserves ambiguity until sufficient evidence exists.
The opt-in valid-assignment policy produces a screened computational witness,
not an experimentally established global conformer.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import combinations

from pyedel.prep.contracts import (
    AltlocChoice,
    AltlocPolicy,
    AltlocSelection,
    AtomRecord,
    ResidueKey,
)

__all__ = [
    "AltlocPlan",
    "count_short_contacts",
    "plan_alternate_locations",
    "select_alternate_locations",
    "select_from_altloc_plan",
]


@dataclass(frozen=True, slots=True)
class _Option:
    residue: ResidueKey
    label: str
    atoms: tuple[AtomRecord, ...]

    @property
    def occupancy(self) -> float:
        named = tuple(a for a in self.atoms if a.altloc) or self.atoms
        return math.fsum(a.occupancy for a in named) / len(named)

    @property
    def uniform_occupancy(self) -> bool:
        return len({a.occupancy for a in self.atoms if a.altloc}) <= 1


@dataclass(frozen=True, slots=True)
class _Group:
    residue: ResidueKey
    options: tuple[_Option, ...]
    preserve_alternatives: bool


@dataclass(frozen=True, slots=True)
class _Conflict:
    left: ResidueKey
    left_label: str
    right: ResidueKey
    right_label: str
    reason: str


@dataclass(frozen=True, slots=True)
class AltlocPlan:
    """Local options and forbidden pairs, not globally validated conformers.

    ``origin_id`` is supplied by the caller from verified receptor provenance.
    Pairwise compatibility neither establishes joint occupancy nor proves that
    a complete assignment exists. No coordinate file or derivative is made.
    """

    origin_id: str
    groups: tuple[_Group, ...]
    conflicts: tuple[_Conflict, ...]
    rejected_options: tuple[str, ...]
    blocking_issues: tuple[str, ...]
    conditional_partial_occupancy: tuple[str, ...]
    cutoff: float
    polymer_neighbors: tuple[tuple[ResidueKey, ResidueKey], ...] | None
    pocket_residues: frozenset[ResidueKey] | None


def _distance(left: AtomRecord, right: AtomRecord) -> float:
    return math.dist((left.x, left.y, left.z), (right.x, right.y, right.z))


def _is_neighbour(left: ResidueKey, right: ResidueKey) -> bool:
    """Legacy author-number heuristic; not verified polymer topology."""
    return left.chain == right.chain and abs(left.resseq - right.resseq) <= 1


def _key_order(key: ResidueKey) -> tuple[str, int, str]:
    return key.chain, key.resseq, key.icode


def _validate_input(atoms: tuple[AtomRecord, ...], cutoff: float) -> None:
    if not atoms or not math.isfinite(cutoff) or cutoff <= 0:
        raise ValueError("atoms and a finite positive cutoff are required")
    for atom in atoms:
        if not math.isfinite(atom.occupancy) or not 0 <= atom.occupancy <= 1:
            raise ValueError(f"invalid occupancy: {atom.residue.label}:{atom.name}")
        if not all(map(math.isfinite, (atom.x, atom.y, atom.z))) or (
            atom.bfactor is not None and not math.isfinite(atom.bfactor)
        ):
            raise ValueError(f"nonfinite atom values: {atom.residue.label}:{atom.name}")


def _local_options(
    key: ResidueKey,
    atoms: tuple[AtomRecord, ...],
    preserve: bool,
) -> tuple[_Group, tuple[str, ...]]:
    shared = tuple(a for a in atoms if not a.altloc)
    labels = tuple(sorted({a.altloc for a in atoms if a.altloc})) or ("",)
    expected = {(a.name, a.element) for a in atoms if a.is_heavy}
    options: list[_Option] = []
    rejected: list[str] = []
    for label in labels:
        selected = shared + tuple(a for a in atoms if label and a.altloc == label)
        heavy = tuple(a for a in selected if a.is_heavy)
        reason = None
        if len({a.resname for a in atoms}) != 1:
            reason = "alternative residue identity"
        elif any(a.occupancy == 0 for a in selected):
            reason = "zero-occupancy coordinate"
        elif len({a.name for a in selected}) != len(selected):
            reason = "duplicate atom name"
        elif {(a.name, a.element) for a in heavy} != expected:
            reason = "incomplete heavy-atom inventory relative to deposited union"
        elif any(_distance(a, b) < 1.0 for a, b in combinations(heavy, 2)):
            reason = "severe intra-residue overlap"
        if reason is not None:
            rejected.append(f"{key.label}:{label or '<fixed>'}: {reason}")
        else:
            options.append(_Option(key, label, selected))
    return _Group(key, tuple(options), preserve), tuple(rejected)


def _conflict(
    a: _Option,
    b: _Option,
    neighbors: frozenset[tuple[ResidueKey, ResidueKey]] | None,
    cutoff: float,
    acetyl_link: tuple[ResidueKey, ResidueKey] | None = None,
) -> str | None:
    """Apply only declared observed-neighbor geometry and short-contact screens."""
    if neighbors is None and _is_neighbour(a.residue, b.residue):
        return None
    peptide = neighbors is not None and (a.residue, b.residue) in neighbors
    reverse = neighbors is not None and (b.residue, a.residue) in neighbors
    if reverse:
        a, b = b, a
    if peptide or reverse:
        first = {atom.name: atom for atom in a.atoms}
        second = {atom.name: atom for atom in b.atoms}
        acetyl = (a.residue, b.residue) == acetyl_link
        required_first = {"C", "O", "CH3"} if acetyl else {"C", "CA"}
        if not required_first <= first.keys() or not {"N", "CA"} <= second.keys():
            return "incomplete observed peptide endpoints"
        if not 1.0 <= _distance(first["C"], second["N"]) <= 2.5:
            return "peptide C-N distance"
        if not acetyl and _distance(first["CA"], second["CA"]) > 4.5:
            return "peptide C-alpha distance"
    for left in a.atoms:
        if not left.is_heavy:
            continue
        for right in b.atoms:
            if not right.is_heavy:
                continue
            if (peptide or reverse) and (left.name, right.name) == ("C", "N"):
                continue
            if _distance(left, right) < cutoff:
                return f"short contacts: {left.name}~{right.name}"
    return None


def _build_plan(
    atoms: tuple[AtomRecord, ...],
    *,
    origin_id: str,
    pocket_residues: frozenset[ResidueKey] | None,
    polymer_neighbors: tuple[tuple[ResidueKey, ResidueKey], ...] | None,
    cutoff: float,
    acetyl_link: tuple[ResidueKey, ResidueKey] | None = None,
) -> AltlocPlan:
    _validate_input(atoms, cutoff)
    grouped: dict[ResidueKey, list[AtomRecord]] = defaultdict(list)
    for atom in atoms:
        grouped[atom.residue].append(atom)
    if len({key.chain for key in grouped}) != 1:
        raise ValueError("expected exactly one chain")
    if pocket_residues is not None and not pocket_residues.issubset(grouped):
        raise ValueError("unknown observed pocket position")
    neighbors = None if polymer_neighbors is None else frozenset(polymer_neighbors)
    if neighbors is not None:
        if len(neighbors) != len(polymer_neighbors or ()) or any(
            a == b or a not in grouped or b not in grouped or (b, a) in neighbors
            for a, b in neighbors
        ):
            raise ValueError("invalid observed polymer-neighbor mapping")
        if len({a for a, _ in neighbors}) != len(neighbors) or len(
            {b for _, b in neighbors}
        ) != len(neighbors):
            raise ValueError("ambiguous observed polymer-neighbor mapping")
    if acetyl_link is not None:
        cap, amino = acetyl_link
        if (
            neighbors is None
            or acetyl_link not in neighbors
            or {atom.resname for atom in grouped[cap]} != {"ACE"}
            or any(atom.resname == "ACE" for atom in grouped[amino])
        ):
            raise ValueError("declared ACE link must bind a directed observed neighbor")
    groups: list[_Group] = []
    rejected: list[str] = []
    blocking: list[str] = []
    for key in sorted(grouped, key=_key_order):
        group, failures = _local_options(
            key,
            tuple(grouped[key]),
            pocket_residues is None or key in pocket_residues,
        )
        groups.append(group)
        rejected.extend(failures)
        if not group.options:
            blocking.append(
                f"{key.label}: no supported local option ({'; '.join(failures)})"
            )
    if neighbors is None and len(grouped) > 1 and any(a.altloc for a in atoms):
        blocking.append(
            "multi-residue alternatives require verified polymer-neighbor topology"
        )
    conflicts: list[_Conflict] = []
    for left, right in combinations(groups, 2):
        for a in left.options:
            for b in right.options:
                reason = _conflict(a, b, neighbors, cutoff, acetyl_link)
                if reason is not None:
                    conflicts.append(
                        _Conflict(a.residue, a.label, b.residue, b.label, reason)
                    )
    conditional = tuple(
        sorted(
            f"{a.residue.label}:{a.name}"
            for a in atoms
            if not a.altloc and 0 < a.occupancy < 1
        )
    )
    return AltlocPlan(
        origin_id=origin_id,
        groups=tuple(groups),
        conflicts=tuple(conflicts),
        rejected_options=tuple(rejected),
        blocking_issues=tuple(blocking),
        conditional_partial_occupancy=conditional,
        cutoff=cutoff,
        polymer_neighbors=polymer_neighbors,
        pocket_residues=pocket_residues,
    )


def plan_alternate_locations(
    atoms: tuple[AtomRecord, ...],
    *,
    origin_id: str,
    pocket_residues: frozenset[ResidueKey],
    polymer_neighbors: tuple[tuple[ResidueKey, ResidueKey], ...],
    cutoff: float = 2.0,
    acetyl_link: tuple[ResidueKey, ResidueKey] | None = None,
) -> AltlocPlan:
    """Screen options using verified pocket mapping and directed observed adjacency.

    The caller owns mapping and origin provenance. Unrepresented covalent links,
    solvent, crystal contacts and full chemical validation remain outside this
    diagnostic. The plan deliberately contains no global Cartesian product.
    """
    if not origin_id or origin_id != origin_id.strip():
        raise ValueError("a receptor-origin identifier is required")
    return _build_plan(
        atoms,
        origin_id=origin_id,
        pocket_residues=pocket_residues,
        polymer_neighbors=polymer_neighbors,
        cutoff=cutoff,
        acetyl_link=acetyl_link,
    )


class _NoCompatibleOption(ValueError):
    """Constraint propagation proved a domain empty."""


_VALID_ASSIGNMENT_MAX_NODES = 10_000


def _prune(
    domains: dict[ResidueKey, tuple[_Option, ...]], conflicts: tuple[_Conflict, ...]
) -> None:
    forbidden = {(c.left, c.left_label, c.right, c.right_label) for c in conflicts}
    forbidden |= {(c.right, c.right_label, c.left, c.left_label) for c in conflicts}
    related: dict[ResidueKey, set[ResidueKey]] = defaultdict(set)
    for c in conflicts:
        related[c.left].add(c.right)
        related[c.right].add(c.left)
    changed = True
    while changed:
        changed = False
        for key in sorted(domains, key=_key_order):
            supported = tuple(
                a
                for a in domains[key]
                if all(
                    any(
                        (key, a.label, other, b.label) not in forbidden
                        for b in domains[other]
                    )
                    for other in related[key]
                )
            )
            if not supported:
                raise _NoCompatibleOption(
                    f"no compatible option for {key.label}: short contacts or peptide constraints"
                )
            if supported != domains[key]:
                domains[key] = supported
                changed = True


def _mean_bfactor(
    atoms: tuple[AtomRecord, ...], *, stable: bool = False
) -> float | None:
    values = tuple(a.bfactor for a in atoms if a.bfactor is not None)
    if len(values) != len(atoms):
        return None
    return (math.fsum(values) if stable else sum(values)) / len(values)


def _geometry_order(
    option: _Option,
) -> tuple[tuple[str, str, float, float, float, float, tuple[bool, float]], ...]:
    """A deterministic traversal key, not a physical preference or score."""
    return tuple(
        sorted(
            (
                a.name,
                a.element,
                a.x,
                a.y,
                a.z,
                a.occupancy,
                (a.bfactor is None, a.bfactor or 0.0),
            )
            for a in option.atoms
        )
    )


def _find_assignment(
    domains: dict[ResidueKey, tuple[_Option, ...]],
    plan: AltlocPlan,
) -> dict[ResidueKey, tuple[_Option, ...]]:
    """Find one complete witness by bounded propagation and backtracking.

    Search only the supported domains. No Cartesian product is materialized.
    Occupancy outside the pocket orders attempts but cannot forbid a solution.
    Pocket alternatives are traversed by deposited geometry, not altloc letter.
    Geometrically and metadata-identical options have equivalent coordinates.
    """
    preserve = {g.residue: g.preserve_alternatives for g in plan.groups}
    stack = [dict(domains)]
    visited = 0
    while stack:
        if visited >= _VALID_ASSIGNMENT_MAX_NODES:
            raise ValueError(
                "valid-assignment search limit reached; feasibility unknown"
            )
        trial = stack.pop()
        visited += 1
        try:
            _prune(trial, plan.conflicts)
        except _NoCompatibleOption:
            continue
        remaining = tuple(k for k, options in trial.items() if len(options) > 1)
        if not remaining:
            return trial
        key = min(remaining, key=lambda k: (len(trial[k]), _key_order(k)))
        options = trial[key]
        use_occupancy = not preserve[key] and all(a.uniform_occupancy for a in options)
        ordered = sorted(
            options,
            key=lambda a: (-a.occupancy if use_occupancy else 0.0, _geometry_order(a)),
        )
        for option in reversed(ordered):
            child = dict(trial)
            child[key] = (option,)
            stack.append(child)
    raise ValueError(
        "no complete compatible assignment exists under the plan constraints"
    )


def select_from_altloc_plan(
    plan: AltlocPlan,
    *,
    reviewed_labels: Mapping[ResidueKey, str] | None = None,
    policy: AltlocPolicy = AltlocPolicy.OCCUPANCY_COMPATIBILITY,
) -> AltlocSelection:
    """Select a screened assignment under an explicit compatibility policy.

    The default retains historical fail-closed ambiguity handling. The opt-in
    valid-assignment policy requires qualification context and returns one
    deterministic witness, without asserting unique or joint occupancy.
    Reviewed choices are hard constraints under both policies.
    """
    if policy not in (
        AltlocPolicy.OCCUPANCY_COMPATIBILITY,
        AltlocPolicy.VALID_ASSIGNMENT,
    ):
        raise ValueError(f"unsupported plan selection policy: {policy}")
    if policy is AltlocPolicy.VALID_ASSIGNMENT and (
        not plan.origin_id
        or plan.pocket_residues is None
        or plan.polymer_neighbors is None
    ):
        raise ValueError("valid assignment requires verified qualification context")
    if plan.blocking_issues:
        raise ValueError("; ".join(plan.blocking_issues))
    domains = {g.residue: g.options for g in plan.groups}
    if not domains or any(not d for d in domains.values()):
        raise ValueError("plan has no supported local option")
    reviewed = {} if reviewed_labels is None else dict(reviewed_labels)
    for key, label in reviewed.items():
        options = tuple(a for a in domains.get(key, ()) if a.label and a.label == label)
        if not options:
            raise ValueError(f"unsupported reviewed option: {key.label}:{label}")
        domains[key] = options
    _prune(domains, plan.conflicts)
    supported_domains = dict(domains)
    for group in plan.groups:
        options = domains[group.residue]
        if (
            group.preserve_alternatives
            or len(options) < 2
            or not all(a.uniform_occupancy for a in options)
        ):
            continue
        highest = max(a.occupancy for a in options)
        preferred = tuple(
            a
            for a in options
            if math.isclose(a.occupancy, highest, rel_tol=0.0, abs_tol=1e-12)
        )
        if len(preferred) == 1:
            domains[group.residue] = preferred
    used_search = False
    try:
        _prune(domains, plan.conflicts)
    except _NoCompatibleOption:
        if policy is not AltlocPolicy.VALID_ASSIGNMENT:
            raise
        domains = _find_assignment(supported_domains, plan)
        used_search = True
    unresolved = tuple(k.label for k, d in domains.items() if len(d) != 1)
    if unresolved:
        if policy is not AltlocPolicy.VALID_ASSIGNMENT:
            raise ValueError(
                "unresolved alternate-location choices: " + ", ".join(unresolved)
            )
        domains = _find_assignment(supported_domains, plan)
        used_search = True
    if any(
        domains[c.left][0].label == c.left_label
        and domains[c.right][0].label == c.right_label
        for c in plan.conflicts
    ):
        raise ValueError("assignment violates a compatibility constraint")
    choices: list[AltlocChoice] = []
    events: list[str] = []
    for group in plan.groups:
        option = domains[group.residue][0]
        if not option.label:
            continue
        named = tuple(a for a in option.atoms if a.altloc)
        if group.residue in reviewed:
            reason = "explicit reviewed option"
        elif len(group.options) == 1:
            reason = "only supported local option"
        elif used_search and len(supported_domains[group.residue]) > 1:
            reason = "valid-assignment witness; alternatives retained in plan"
            events.append(f"{group.residue.label}:{option.label}: {reason}")
        elif (
            not group.preserve_alternatives
            and all(a.uniform_occupancy for a in group.options)
            and all(
                option.occupancy > a.occupancy
                for a in group.options
                if a.label != option.label
            )
        ):
            reason = "compatible occupancy preference"
        else:
            reason = "compatibility constraints leave one option"
            events.append(f"{group.residue.label}:{option.label}: {reason}")
        choices.append(
            AltlocChoice(
                residue=group.residue,
                label=option.label,
                occupancy=option.occupancy,
                bfactor=_mean_bfactor(named, stable=True),
                reason=reason,
            )
        )
    return AltlocSelection(
        policy=policy,
        choices=tuple(choices),
        override_events=tuple(events),
        short_contacts=(),
    )


def select_alternate_locations(
    atoms: tuple[AtomRecord, ...],
    *,
    cutoff: float = 2.0,
    policy: AltlocPolicy = AltlocPolicy.OCCUPANCY_COMPATIBILITY,
    pocket_residues: frozenset[ResidueKey] | None = None,
    polymer_neighbors: tuple[tuple[ResidueKey, ResidueKey], ...] | None = None,
) -> AltlocSelection:
    """Select one screened assignment; unresolved choices fail closed.

    Unknown pocket context is treated conservatively. Alternatives in
    multi-residue input need verified topology. Legacy replay is explicit.
    """
    if policy is AltlocPolicy.OCCUPANCY_CLASH_LETTER:
        if pocket_residues is not None or polymer_neighbors is not None:
            raise ValueError("legacy replay does not consume qualification context")
        _validate_input(atoms, cutoff)
        result = _select_legacy(atoms, cutoff=cutoff, policy=policy)
        if any(a.occupancy == 0 for a in _selected(atoms, result.labels)):
            raise ValueError("legacy selection contains a zero-occupancy coordinate")
        return result
    if policy is AltlocPolicy.VALID_ASSIGNMENT:
        raise ValueError("valid assignment requires verified qualification context")
    if policy is not AltlocPolicy.OCCUPANCY_COMPATIBILITY:
        raise ValueError(f"unsupported altloc policy: {policy}")
    plan = _build_plan(
        atoms,
        origin_id="",
        pocket_residues=pocket_residues,
        polymer_neighbors=polymer_neighbors,
        cutoff=cutoff,
    )
    return select_from_altloc_plan(plan)


def count_short_contacts(
    atoms: tuple[AtomRecord, ...], cutoff: float = 2.0
) -> tuple[str, ...]:
    """Return inter-residue heavy-atom contacts shorter than ``cutoff``."""
    if cutoff <= 0:
        raise ValueError("cutoff must be positive.")
    heavy = [atom for atom in atoms if atom.is_heavy]
    by_residue: dict[ResidueKey, list[AtomRecord]] = defaultdict(list)
    for atom in heavy:
        by_residue[atom.residue].append(atom)
    keys = sorted(by_residue, key=lambda key: (key.chain, key.resseq, key.icode))
    contacts: list[str] = []
    for index, left in enumerate(keys):
        for right in keys[index + 1 :]:
            if _is_neighbour(left, right):
                continue
            for atom_left in by_residue[left]:
                for atom_right in by_residue[right]:
                    distance = _distance(atom_left, atom_right)
                    if distance < cutoff:
                        contacts.append(
                            f"{left.label}:{atom_left.name}~"
                            f"{right.label}:{atom_right.name}@{distance:.3f}"
                        )
    return tuple(sorted(contacts))


def _selected(
    atoms: tuple[AtomRecord, ...], labels: dict[str, str]
) -> tuple[AtomRecord, ...]:
    """Return the atoms of the selected conformers."""
    return tuple(
        atom
        for atom in atoms
        if atom.altloc == "" or atom.altloc == labels.get(atom.residue.label)
    )


def _residue_labels(
    atoms: tuple[AtomRecord, ...],
) -> dict[str, dict[str, list[AtomRecord]]]:
    """Group alternate-location atoms by residue label and altloc letter."""
    grouped: dict[str, dict[str, list[AtomRecord]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for atom in atoms:
        if atom.altloc:
            grouped[atom.residue.label][atom.altloc].append(atom)
    return {
        label: dict(sorted(letters.items()))
        for label, letters in sorted(grouped.items())
    }


def _select_legacy(
    atoms: tuple[AtomRecord, ...],
    *,
    cutoff: float = 2.0,
    policy: AltlocPolicy = AltlocPolicy.OCCUPANCY_CLASH_LETTER,
) -> AltlocSelection:
    """Select one conformer per alternate-location residue.

    Raises:
        ValueError: if the selection cannot remove every short contact.
    """
    if policy is not AltlocPolicy.OCCUPANCY_CLASH_LETTER:
        raise ValueError(f"unsupported altloc policy: {policy}")

    grouped = _residue_labels(atoms)
    labels: dict[str, str] = {}
    choices: dict[str, AltlocChoice] = {}
    for residue_label, letters in grouped.items():
        residue = next(
            atom.residue for atom in atoms if atom.residue.label == residue_label
        )
        means = {
            letter: sum(atom.occupancy for atom in values) / len(values)
            for letter, values in letters.items()
        }
        ranked = sorted(letters, key=lambda letter: (-means[letter], letter))
        chosen = ranked[0]
        selected_atoms = letters[chosen]
        tie = len(ranked) > 1 and means[ranked[0]] == means[ranked[1]]
        choice = AltlocChoice(
            residue=residue,
            label=chosen,
            occupancy=means[chosen],
            bfactor=_mean_bfactor(tuple(selected_atoms)),
            reason=(
                "occupancy tie, first alternate-location letter"
                if tie
                else "highest mean occupancy"
            ),
        )
        labels[residue_label] = chosen
        choices[residue_label] = choice

    events: list[str] = []
    for _ in range(len(grouped) + 1):
        contacts = count_short_contacts(_selected(atoms, labels), cutoff)
        if not contacts:
            return AltlocSelection(
                policy=policy,
                choices=tuple(choices[label] for label in sorted(choices)),
                override_events=tuple(events),
                short_contacts=(),
            )
        resolved = False
        for contact in contacts:
            # Parse the two residue labels from the contact string.
            left_ref, right_ref = contact.split("~", 1)
            first = left_ref.rsplit(":", 1)[0]
            second = right_ref.rsplit(":", 1)[0].split("@")[0]
            candidates = sorted({first, second} & set(grouped))
            for residue_label in candidates:
                alternatives = [
                    letter
                    for letter in grouped[residue_label]
                    if letter != labels[residue_label]
                ]
                for alternative in sorted(alternatives):
                    trial = dict(labels)
                    trial[residue_label] = alternative
                    if len(count_short_contacts(_selected(atoms, trial), cutoff)) < len(
                        contacts
                    ):
                        events.append(
                            f"{residue_label}:{labels[residue_label]}->{alternative} "
                            f"removes contact {contact}"
                        )
                        labels = trial
                        residue = choices[residue_label].residue
                        selected_atoms = grouped[residue_label][alternative]
                        choices[residue_label] = AltlocChoice(
                            residue=residue,
                            label=alternative,
                            occupancy=(
                                sum(atom.occupancy for atom in selected_atoms)
                                / len(selected_atoms)
                            ),
                            bfactor=_mean_bfactor(tuple(selected_atoms)),
                            reason=f"clash override: {contact}",
                        )
                        resolved = True
                        break
                if resolved:
                    break
            if resolved:
                break
        if not resolved:
            break
    remaining = count_short_contacts(_selected(atoms, labels), cutoff)
    raise ValueError(
        "alternate-location selection leaves short contacts: "
        + ", ".join(remaining[:5])
    )
