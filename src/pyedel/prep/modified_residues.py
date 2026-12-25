"""Target-independent identity checks for supported phosphorylated residues.

These checks concern internal TPO, SEP and PTR residues. Template identity and
heavy-atom completeness do not establish protonation, bond orders or charges.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, cast

from pyedel.prep.contracts import AtomRecord, ResidueKey, ResidueTemplateAssignment

__all__ = ["ModifiedResidueExpectation", "check_modified_residues"]

_BACKBONE: Final = frozenset({"N", "CA", "C", "O", "CB"})
_PHOSPHATE: Final = frozenset({"P", "O1P", "O2P", "O3P"})
_HEAVY_ATOMS: Final[dict[str, frozenset[str]]] = {
    "TPO": _BACKBONE | _PHOSPHATE | {"OG1", "CG2"},
    "SEP": _BACKBONE | _PHOSPHATE | {"OG"},
    "PTR": _BACKBONE | _PHOSPHATE | {"CG", "CD1", "CD2", "CE1", "CE2", "CZ", "OH"},
}


@dataclass(frozen=True, slots=True, kw_only=True)
class ModifiedResidueExpectation:
    """Expected internal phosphorylated residue, keyed by full author identity."""

    residue: ResidueKey
    resname: str

    def __post_init__(self) -> None:
        if not isinstance(cast(object, self.residue), ResidueKey):
            raise ValueError("residue must be a ResidueKey.")
        if not isinstance(cast(object, self.resname), str):
            raise ValueError("resname must be a string.")
        if self.resname not in _HEAVY_ATOMS:
            raise ValueError("supported modified residues are TPO, SEP and PTR.")


def _index_atoms(atoms: tuple[AtomRecord, ...]) -> dict[ResidueKey, list[AtomRecord]]:
    index: dict[ResidueKey, list[AtomRecord]] = {}
    for atom in atoms:
        index.setdefault(atom.residue, []).append(atom)
    return index


def _identity_matches(atoms: list[AtomRecord], resname: str) -> bool:
    heavy = [atom for atom in atoms if atom.element != "H"]
    expected = _HEAVY_ATOMS[resname]
    return (
        len(heavy) == len(expected)
        and frozenset(atom.name for atom in heavy) == expected
        and all(atom.resname == resname for atom in atoms)
        and all(atom.element == atom.name[0] for atom in heavy)
    )


def check_modified_residues(
    *,
    source: tuple[AtomRecord, ...],
    prepared: tuple[AtomRecord, ...],
    templates: tuple[ResidueTemplateAssignment, ...],
    expected: tuple[ModifiedResidueExpectation, ...] = (),
) -> tuple[bool, str]:
    """Validate all observed and explicitly required phosphoresidues.

    ``templates`` must be assignments extracted from the actual output, not the
    planned input templates. The explicit expectations can require sites absent
    from the source; those fail. Unlisted observed sites are never ignored.
    Unexpected output phosphoresidues, duplicate atoms/templates and wrong
    residue identity, elemental identity or template fail R3.
    """
    source_by_key = _index_atoms(source)
    prepared_by_key = _index_atoms(prepared)
    templates_by_key: dict[ResidueKey, list[ResidueTemplateAssignment]] = {}
    for template in templates:
        templates_by_key.setdefault(template.residue, []).append(template)

    required: dict[ResidueKey, set[str]] = {}
    for key, atoms in source_by_key.items():
        names = {atom.resname for atom in atoms if atom.resname in _HEAVY_ATOMS}
        if names:
            required[key] = names
    explicit_keys: set[ResidueKey] = set()
    for item in expected:
        if item.residue in explicit_keys:
            raise ValueError(
                f"duplicate modified residue expectation: {item.residue.label}"
            )
        explicit_keys.add(item.residue)
        required.setdefault(item.residue, set()).add(item.resname)

    output_modified = {
        atom.residue for atom in prepared if atom.resname in _HEAVY_ATOMS
    } | {
        item.residue
        for item in templates
        if item.resname in _HEAVY_ATOMS or item.template_key in _HEAVY_ATOMS
    }
    details: list[str] = []
    passed = True
    for key in sorted(required.keys() | output_modified, key=lambda value: value.label):
        names = required.get(key, set())
        if len(names) != 1:
            passed = False
            details.append(
                f"{key.label}: unexpected or conflicting identity {sorted(names)}"
            )
            continue
        name = next(iter(names))
        source_ok = _identity_matches(source_by_key.get(key, []), name)
        output_ok = _identity_matches(prepared_by_key.get(key, []), name)
        actual = templates_by_key.get(key, [])
        template_ok = (
            len(actual) == 1
            and actual[0].resname == name
            and actual[0].template_key == name
        )
        passed = passed and source_ok and output_ok and template_ok
        details.append(
            f"{key.label} {name}: source={'PASS' if source_ok else 'FAIL'}, "
            f"output={'PASS' if output_ok else 'FAIL'}, "
            f"template={'PASS' if template_ok else 'FAIL'} "
            f"({[item.template_key for item in actual]})"
        )
    return passed, (
        "; ".join(details)
        or "no supported phosphorylated residues expected or observed"
    )
