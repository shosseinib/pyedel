"""RDKit-backed comparison of chemical representations.

This module is internal. It is not exported from ``pyedel.features`` and it
provides no public API. It compares two supplied representations and returns
typed evidence. It does not build an identity registry, does not normalize
structures, and does not mutate its inputs.

Semantics:

* Connectivity is compared with canonical non-isomeric SMILES after the
  parser removes ordinary explicit hydrogens, while retaining isotope-labelled
  hydrogens.
* Declared stereochemistry is compared with canonical isomeric SMILES after
  isotope labels are cleared on a copy. Unassigned stereocentres are reported
  independently; a disagreement elsewhere cannot be hidden by their presence.
* Formal charge, isotope placement and component count are compared with
  separate indicators. Isotope placement is unknown when labelled graphs
  differ in ways that prevent a position-preserving comparison.
* A parse failure yields ``None`` indicators and an explicit error string. It
  never yields a fabricated match.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol, cast

from rdkit import Chem
from rdkit.Chem.rdchem import Mol, StereoSpecified, StereoType

from pyedel.features._validation import is_of_type


__all__ = [
    "RepresentationComparison",
    "RepresentationFacts",
    "RepresentationFormat",
    "RepresentationInput",
    "StereoRelation",
    "compare_representations",
]


class RepresentationFormat(StrEnum):
    """Declared encoding of a supplied molecular representation."""

    SMILES = "smiles"
    MOLFILE = "molfile"


class StereoRelation(StrEnum):
    """Relation between the declared stereochemistry of two representations."""

    MATCH = "match"
    OPPOSITE = "opposite"
    SPECIFIED_VS_UNSPECIFIED = "specified_vs_unspecified"
    BOTH_UNSPECIFIED = "both_unspecified"
    DECLARED_STEREO_DIFFERS = "declared_stereo_differs"
    NOT_COMPARABLE_GRAPH_DIFFERS = "not_comparable_graph_differs"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class RepresentationInput:
    """One labelled representation to compare."""

    label: str
    format: RepresentationFormat
    value: str

    def __post_init__(self) -> None:
        """Validate the label and the declared format."""
        if not is_of_type(self.label, str) or not self.label:
            raise ValueError("label must be a non-empty string.")
        if self.label != self.label.strip():
            raise ValueError("label must not contain surrounding whitespace.")
        if not is_of_type(self.format, RepresentationFormat):
            raise ValueError("format must be a RepresentationFormat.")
        if not is_of_type(self.value, str):
            raise ValueError("value must be a string.")


@dataclass(frozen=True, slots=True)
class RepresentationFacts:
    """Parsed facts for one representation. ``None`` means not determined."""

    label: str
    format: RepresentationFormat
    parsed: bool
    parse_error: str | None
    component_count: int | None
    connectivity_key: str | None
    heavy_atom_connectivity_key: str | None
    isomeric_key: str | None
    formal_charge: int | None
    isotope_signature: tuple[str, ...] | None
    assigned_stereocentre_count: int | None
    unassigned_stereocentre_count: int | None


@dataclass(frozen=True, slots=True)
class RepresentationComparison:
    """Typed evidence for one pairwise representation comparison."""

    left: RepresentationFacts
    right: RepresentationFacts
    graph_match: bool | None
    heavy_atom_connectivity_match: bool | None
    stereo_relation: StereoRelation
    charge_match: bool | None
    isotope_match: bool | None
    component_count_match: bool | None
    isomeric_match: bool | None
    discrepancy_notes: tuple[str, ...]


class _MolBlockReader(Protocol):
    def __call__(
        self, block: str, *, sanitize: bool, removeHs: bool, strictParsing: bool
    ) -> Mol | None: ...


class _SmilesWriter(Protocol):
    def __call__(self, mol: Mol, *, isomericSmiles: bool, canonical: bool) -> str: ...


class _StereoInfo(Protocol):
    @property
    def type(self) -> StereoType: ...

    @property
    def specified(self) -> StereoSpecified: ...


class _StereoFinder(Protocol):
    def __call__(self, mol: Mol, *, cleanIt: bool) -> Iterable[_StereoInfo]: ...


# Documented RDKit call forms. The Boost.Python stubs do not describe these
# optional parser results, enum members, or the high-level InChI string API.
_read_smiles = cast(Callable[[str], Mol | None], getattr(Chem, "MolFromSmiles"))
_read_block = cast(_MolBlockReader, getattr(Chem, "MolFromMolBlock"))
_write_smiles = cast(_SmilesWriter, getattr(Chem, "MolToSmiles"))
_write_inchi = cast(Callable[[Mol], str], getattr(Chem, "MolToInchi"))
_remove_stereo = cast(Callable[[Mol], None], getattr(Chem, "RemoveStereochemistry"))
_find_stereo = cast(_StereoFinder, getattr(Chem, "FindPotentialStereo"))
_fragments = cast(
    Callable[[Mol], tuple[tuple[int, ...], ...]], getattr(Chem, "GetMolFrags")
)
_charge = cast(Callable[[Mol], int], getattr(Chem, "GetFormalCharge"))
_STEREO_UNSPECIFIED = cast(StereoSpecified, getattr(StereoSpecified, "Unspecified"))
_STEREO_TYPES = frozenset(
    {
        cast(StereoType, getattr(StereoType, "Atom_Tetrahedral")),
        cast(StereoType, getattr(StereoType, "Bond_Double")),
    }
)


def _parse(
    representation: RepresentationInput,
) -> tuple[Mol | None, str | None]:
    """Parse and normalize ordinary explicit H for representation comparison.

    RDKit's ``removeHs=True`` retains isotope-labelled hydrogens. The raw
    representation is never rewritten, and chirality is retained on parsing.
    """
    value = representation.value
    if value.strip() == "":
        return None, "empty representation"
    if representation.format is RepresentationFormat.SMILES:
        molecule = _read_smiles(value)
    else:
        molecule = _read_block(
            value,
            sanitize=True,
            removeHs=True,
            strictParsing=True,
        )
    if molecule is None:
        return None, f"RDKit could not parse {representation.format.value}"
    return molecule, None


def _connectivity_key(molecule: Mol) -> str:
    """Return a canonical key for element connectivity only."""
    return _write_smiles(molecule, isomericSmiles=False, canonical=True)


def _heavy_atom_connectivity_key(molecule: Mol) -> str | None:
    """Return a bond-order-insensitive skeleton key from the InChI main layer.

    The formula and the connectivity layer do not depend on bond orders or
    mobile hydrogen placement. A tautomer pair therefore shares this key while
    its canonical SMILES key differs. The key is a cross-check only.
    """
    try:
        inchi = _write_inchi(molecule)
    except RuntimeError, ValueError:
        return None
    if not inchi:
        return None
    body = inchi.split("=", 1)[-1]
    parts = body.split("/")
    if len(parts) < 2:
        return None
    formula = parts[1]
    connectivity = parts[2] if len(parts) > 2 and parts[2].startswith("c") else ""
    return f"{formula}/{connectivity}"


def _isomeric_key(molecule: Mol) -> str:
    """Return a canonical key that includes stereo, charge and isotopes."""
    return _write_smiles(molecule, isomericSmiles=True, canonical=True)


def _stereo_key(molecule: Mol) -> str:
    """Return a canonical key with isotope labels cleared on a copy."""
    copy = Chem.Mol(molecule)
    for atom in copy.GetAtoms():
        atom.SetIsotope(0)
    return _write_smiles(copy, isomericSmiles=True, canonical=True)


def _isotope_signature(molecule: Mol) -> tuple[str, ...]:
    """Return a sorted multiset of isotope labels."""
    labels = [
        f"{atom.GetSymbol()}{atom.GetIsotope()}"
        for atom in molecule.GetAtoms()
        if atom.GetIsotope() != 0
    ]
    return tuple(sorted(labels))


def _isotope_position_key(molecule: Mol) -> str:
    """Canonical isotope-labelled graph, ignoring declared stereochemistry.

    This differs from the descriptive isotope multiset: isotope positions in
    the molecular graph must agree, even when isotope counts are identical.
    RDKit canonicalization accounts for equivalent atom orderings.
    """
    copy = Chem.Mol(molecule)
    _remove_stereo(copy)
    return _write_smiles(copy, isomericSmiles=True, canonical=True)


def _stereo_counts(molecule: Mol) -> tuple[int | None, int | None]:
    """Return assigned and unassigned stereo element counts."""
    try:
        infos = _find_stereo(molecule, cleanIt=False)
    except RuntimeError:
        return None, None
    assigned = 0
    unassigned = 0
    for info in infos:
        if info.type not in _STEREO_TYPES:
            continue
        if info.specified == _STEREO_UNSPECIFIED:
            unassigned += 1
        else:
            assigned += 1
    return assigned, unassigned


def _facts(representation: RepresentationInput) -> RepresentationFacts:
    """Extract comparison facts without mutating the input text."""
    molecule, error = _parse(representation)
    if molecule is None:
        return RepresentationFacts(
            label=representation.label,
            format=representation.format,
            parsed=False,
            parse_error=error,
            component_count=None,
            connectivity_key=None,
            heavy_atom_connectivity_key=None,
            isomeric_key=None,
            formal_charge=None,
            isotope_signature=None,
            assigned_stereocentre_count=None,
            unassigned_stereocentre_count=None,
        )
    assigned, unassigned = _stereo_counts(molecule)
    return RepresentationFacts(
        label=representation.label,
        format=representation.format,
        parsed=True,
        parse_error=None,
        component_count=len(_fragments(molecule)),
        connectivity_key=_connectivity_key(molecule),
        heavy_atom_connectivity_key=_heavy_atom_connectivity_key(molecule),
        isomeric_key=_isomeric_key(molecule),
        formal_charge=_charge(molecule),
        isotope_signature=_isotope_signature(molecule),
        assigned_stereocentre_count=assigned,
        unassigned_stereocentre_count=unassigned,
    )


def _stereo_relation(
    left: RepresentationFacts,
    right: RepresentationFacts,
    left_molecule: Mol,
    right_molecule: Mol,
    graph_match: bool,
) -> StereoRelation:
    """Classify stereo conservatively, without hiding declared differences.

    Equality of the isotope-free isomeric keys is assessed *before* undefined
    stereo is classified. The term ``opposite`` is reserved for a single fully
    specified stereogenic element. More complex differences are reported as
    declared differences without claiming an enantiomeric relationship.
    """
    if not graph_match:
        return StereoRelation.NOT_COMPARABLE_GRAPH_DIFFERS
    left_unassigned = left.unassigned_stereocentre_count or 0
    right_unassigned = right.unassigned_stereocentre_count or 0
    left_assigned = left.assigned_stereocentre_count or 0
    right_assigned = right.assigned_stereocentre_count or 0
    if _stereo_key(left_molecule) == _stereo_key(right_molecule):
        if left_unassigned or right_unassigned:
            return StereoRelation.BOTH_UNSPECIFIED
        return StereoRelation.MATCH

    # A single potential element on each side has no independent second site
    # whose assigned stereo could be hidden by the unspecified site.
    if (
        left_assigned + left_unassigned == 1
        and right_assigned + right_unassigned == 1
        and (left_unassigned or right_unassigned)
    ):
        return StereoRelation.SPECIFIED_VS_UNSPECIFIED
    if (
        left_assigned == right_assigned == 1
        and not left_unassigned
        and not right_unassigned
    ):
        return StereoRelation.OPPOSITE
    return StereoRelation.DECLARED_STEREO_DIFFERS


def compare_representations(
    left: RepresentationInput,
    right: RepresentationInput,
) -> RepresentationComparison:
    """Compare two representations and return typed evidence.

    The function never standardizes away a declared difference. Each chemical
    dimension is reported with an independent indicator, and a parse failure
    yields ``None`` indicators instead of a match.
    """
    left_facts = _facts(left)
    right_facts = _facts(right)
    notes: list[str] = []

    if not left_facts.parsed:
        notes.append(f"PARSE_FAILED:{left.label}")
    if not right_facts.parsed:
        notes.append(f"PARSE_FAILED:{right.label}")

    if not (left_facts.parsed and right_facts.parsed):
        return RepresentationComparison(
            left=left_facts,
            right=right_facts,
            graph_match=None,
            heavy_atom_connectivity_match=None,
            stereo_relation=StereoRelation.UNKNOWN,
            charge_match=None,
            isotope_match=None,
            component_count_match=None,
            isomeric_match=None,
            discrepancy_notes=tuple(notes),
        )

    left_molecule = _read_smiles(left_facts.isomeric_key or "")
    right_molecule = _read_smiles(right_facts.isomeric_key or "")
    if left_molecule is None or right_molecule is None:
        # Canonical keys must round-trip. Report the failure instead of guessing.
        notes.append("CANONICAL_KEY_ROUNDTRIP_FAILED")
        return RepresentationComparison(
            left=left_facts,
            right=right_facts,
            graph_match=None,
            heavy_atom_connectivity_match=None,
            stereo_relation=StereoRelation.UNKNOWN,
            charge_match=None,
            isotope_match=None,
            component_count_match=None,
            isomeric_match=None,
            discrepancy_notes=tuple(notes),
        )

    graph_match = left_facts.connectivity_key == right_facts.connectivity_key
    skeleton_match = (
        left_facts.heavy_atom_connectivity_key
        == right_facts.heavy_atom_connectivity_key
        and left_facts.heavy_atom_connectivity_key is not None
    )
    charge_match = left_facts.formal_charge == right_facts.formal_charge
    left_isotopes = left_facts.isotope_signature
    right_isotopes = right_facts.isotope_signature
    if left_isotopes != right_isotopes:
        isotope_match: bool | None = False
    elif not left_isotopes:
        isotope_match = True
    elif graph_match:
        isotope_match = _isotope_position_key(left_molecule) == _isotope_position_key(
            right_molecule
        )
    else:
        # Identical isotope counts cannot establish isotope positions across
        # two non-equivalent graphs. Do not manufacture a positive result.
        isotope_match = None
    component_match = left_facts.component_count == right_facts.component_count
    isomeric_match = left_facts.isomeric_key == right_facts.isomeric_key
    stereo = _stereo_relation(
        left_facts, right_facts, left_molecule, right_molecule, graph_match
    )

    if not skeleton_match:
        notes.append("HEAVY_ATOM_CONNECTIVITY_DIFFERS")
    elif not graph_match:
        notes.append("TAUTOMER_OR_BOND_ORDER_DIFFERS")
    if not charge_match:
        notes.append("FORMAL_CHARGE_DIFFERS")
    if isotope_match is False:
        notes.append("ISOTOPE_LABELING_DIFFERS")
    elif isotope_match is None:
        notes.append("ISOTOPE_POSITION_NOT_COMPARABLE")
    if not component_match:
        notes.append("COMPONENT_COUNT_DIFFERS")
    if stereo is StereoRelation.OPPOSITE:
        notes.append("STEREO_OPPOSITE")
    elif stereo is StereoRelation.SPECIFIED_VS_UNSPECIFIED:
        notes.append("STEREO_SPECIFIED_VS_UNSPECIFIED")
    elif stereo is StereoRelation.DECLARED_STEREO_DIFFERS:
        notes.append("DECLARED_STEREO_DIFFERS")
    if graph_match:
        if (
            left_facts.unassigned_stereocentre_count
            and right_facts.unassigned_stereocentre_count
        ):
            notes.append("UNASSIGNED_STEREO_BOTH_SIDES")
        elif (
            left_facts.unassigned_stereocentre_count
            or right_facts.unassigned_stereocentre_count
        ) and stereo is not StereoRelation.SPECIFIED_VS_UNSPECIFIED:
            notes.append("UNASSIGNED_STEREO_ONE_SIDE")

    return RepresentationComparison(
        left=left_facts,
        right=right_facts,
        graph_match=graph_match,
        heavy_atom_connectivity_match=skeleton_match,
        stereo_relation=stereo,
        charge_match=charge_match,
        isotope_match=isotope_match,
        component_count_match=component_match,
        isomeric_match=isomeric_match,
        discrepancy_notes=tuple(notes),
    )
