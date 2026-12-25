"""Source-to-prepared heavy-atom identity mapping.

The mapping is by residue key and atom name, never by file order. Duplicate or
missing identities fail closed so a reordered or substituted atom cannot pass.
"""

from __future__ import annotations

from dataclasses import dataclass

from pyedel.prep._validation import require_type

from pyedel.prep.contracts import AtomIdentityMapping, AtomRecord


__all__ = [
    "AtomMappingResult",
    "map_prepared_to_source",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class AtomMappingResult:
    """Identity mapping plus any prepared atoms without a source counterpart."""

    mappings: tuple[AtomIdentityMapping, ...]
    unmatched_prepared: tuple[str, ...]

    def __post_init__(self) -> None:
        """Validate the result."""
        require_type(self.mappings, tuple, "mappings must be a non-empty tuple.")
        if not self.mappings:
            raise ValueError("mappings must be a non-empty tuple.")
        require_type(
            self.unmatched_prepared, tuple, "unmatched_prepared must be a tuple."
        )
        serials = [item.prepared_serial for item in self.mappings]
        if len(set(serials)) != len(serials):
            raise ValueError("mappings must not repeat a prepared serial.")


def _key(atom: AtomRecord) -> tuple[int, str, str, str]:
    """Return the identity key used for mapping."""
    return (atom.resseq, atom.icode, atom.resname, atom.name)


def map_prepared_to_source(
    source: tuple[AtomRecord, ...],
    prepared: tuple[AtomRecord, ...],
) -> AtomMappingResult:
    """Map every prepared heavy atom back to its source atom.

    Added hydrogens are reported as unmatched. Duplicate source identities are a
    hard failure.

    Raises:
        ValueError: on duplicate source identities or an empty input.
    """
    if not source or not prepared:
        raise ValueError("source and prepared atoms must be non-empty.")
    source_index: dict[tuple[int, str, str, str], int] = {}
    for index, atom in enumerate(source):
        key = _key(atom)
        if key in source_index:
            raise ValueError(f"duplicate source atom identity: {key}")
        source_index[key] = index

    mappings: list[AtomIdentityMapping] = []
    unmatched: list[str] = []
    for index, atom in enumerate(prepared):
        key = _key(atom)
        if atom.element == "H":
            unmatched.append(f"{atom.residue.label}:{atom.name}")
            continue
        if key not in source_index:
            raise ValueError(
                f"prepared atom {atom.residue.label}:{atom.name} has no source atom"
            )
        mappings.append(
            AtomIdentityMapping(
                source_index=source_index[key],
                prepared_serial=index,
                name=atom.name,
                element=atom.element,
            )
        )
    if not mappings:
        raise ValueError("no heavy atom could be mapped.")
    return AtomMappingResult(
        mappings=tuple(mappings), unmatched_prepared=tuple(unmatched)
    )
