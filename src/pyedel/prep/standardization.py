"""Conservative, target-agnostic RDKit standardization of ligand SMILES.

This module normalizes representations only. It does not choose a fragment,
neutralize a molecule, infer chemical states, or change stereochemistry.
Every observable change requires review before downstream use.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, cast

from rdkit import Chem
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdchem import Atom, Mol, StereoDescriptor, StereoSpecified, StereoType


__all__ = ["StandardizationResult", "StandardizationStatus", "standardize_smiles"]


class _SmilesWriter(Protocol):
    def __call__(self, mol: Mol, *, isomericSmiles: bool) -> str: ...


class _ChiralCenters(Protocol):
    def __call__(
        self, mol: Mol, *, includeUnassigned: bool, force: bool
    ) -> list[tuple[int, str]]: ...


class _StereoInfo(Protocol):
    @property
    def type(self) -> StereoType: ...

    @property
    def centeredOn(self) -> int: ...

    @property
    def specified(self) -> StereoSpecified: ...

    @property
    def descriptor(self) -> StereoDescriptor: ...


# These are the documented RDKit call forms used here. The shipped Boost.Python
# stubs leave molecule parameters and iterator/property results unresolved.
# Read-only callable boundaries add types without implementing chemistry.
_parse = cast(Callable[[str], Mol | None], getattr(Chem, "MolFromSmiles"))
_write = cast(_SmilesWriter, getattr(Chem, "MolToSmiles"))
_normalize = cast(Callable[[Mol], Mol | None], getattr(rdMolStandardize, "Normalize"))
_fragments = cast(
    Callable[[Mol], tuple[tuple[int, ...], ...]], getattr(Chem, "GetMolFrags")
)
_charge = cast(Callable[[Mol], int], getattr(Chem, "GetFormalCharge"))
_centers = cast(_ChiralCenters, getattr(Chem, "FindMolChiralCenters"))
_stereo = cast(
    Callable[[Mol], Iterable[_StereoInfo]], getattr(Chem, "FindPotentialStereo")
)


class StandardizationStatus(str, Enum):
    """Decision on automated acceptance of a normalized structure."""

    PASS_NO_CHANGE = "PASS_NO_CHANGE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"


@dataclass(frozen=True, slots=True)
class StandardizationResult:
    """Structure-only normalization record without experimental labels.

    A changed representation is not accepted automatically even when identity
    checks pass. The caller retains the source SMILES and parent identity.
    """

    input_smiles: str
    canonical_input_smiles: str
    normalized_smiles: str
    status: StandardizationStatus
    review_reasons: tuple[str, ...]
    fragment_count_before: int
    fragment_count_after: int
    formal_charge_before: int
    formal_charge_after: int
    unassigned_stereocenters_before: int
    unassigned_stereocenters_after: int

    @property
    def changed(self) -> bool:
        return self.canonical_input_smiles != self.normalized_smiles


def _atom_inventory(molecule: Mol) -> Counter[tuple[int, int]]:
    """Count atoms using element and isotope, independent of atom indexing."""
    atoms = cast(Callable[[], Iterable[Atom]], getattr(molecule, "GetAtoms"))()
    return Counter((atom.GetAtomicNum(), atom.GetIsotope()) for atom in atoms)


def _unassigned_stereocenters(molecule: Mol) -> int:
    """Count unresolved tetrahedral centers, without assigning an isomer."""
    return sum(
        label == "?"
        for _, label in _centers(molecule, includeUnassigned=True, force=True)
    )


def _stereo_signature(molecule: Mol) -> tuple[tuple[str, int, str, str], ...]:
    """Detect changes in potentially stereogenic atoms and bonds."""
    return tuple(
        sorted(
            (
                str(info.type),
                info.centeredOn,
                str(info.specified),
                str(info.descriptor),
            )
            for info in _stereo(molecule)
        )
    )


def standardize_smiles(source_smiles: str) -> StandardizationResult:
    """Normalize one plain SMILES and expose every change for scientific review.

    Output uses plain canonical isomeric SMILES. CXSMILES metadata is not
    supported because this output contract cannot preserve it.

    Raises:
        ValueError: When the source is empty, invalid, contains CXSMILES
            metadata, or cannot be normalized.

    No fragment is removed, no structure is filtered, and neither experimental
    identity nor endpoint labels are accepted or modified by this API.
    """
    if not source_smiles.strip():
        raise ValueError("source SMILES must not be empty")
    if "|" in source_smiles:
        raise ValueError(
            "CXSMILES metadata cannot be preserved by the plain-SMILES "
            "standardization contract"
        )
    source = _parse(source_smiles)
    if source is None:
        raise ValueError("cannot parse or sanitize source SMILES")
    try:
        normalized = _normalize(Mol(source))
    except Exception as error:
        raise ValueError("RDKit functional-group normalization failed") from error
    if normalized is None:
        raise ValueError("RDKit functional-group normalization returned no structure")

    before = _write(source, isomericSmiles=True)
    after = _write(normalized, isomericSmiles=True)
    fragment_count_before = len(_fragments(source))
    fragment_count_after = len(_fragments(normalized))
    formal_charge_before = _charge(source)
    formal_charge_after = _charge(normalized)
    unassigned_before = _unassigned_stereocenters(source)
    unassigned_after = _unassigned_stereocenters(normalized)

    reasons: list[str] = []
    if before != after:
        reasons.append("ISOMERIC_SMILES_CHANGED")
    if fragment_count_before != fragment_count_after:
        reasons.append("FRAGMENT_COUNT_CHANGED")
    if _atom_inventory(source) != _atom_inventory(normalized):
        reasons.append("ATOM_OR_ISOTOPE_INVENTORY_CHANGED")
    if formal_charge_before != formal_charge_after:
        reasons.append("FORMAL_CHARGE_CHANGED")
    if _stereo_signature(source) != _stereo_signature(normalized):
        reasons.append("STEREO_SIGNATURE_CHANGED")
    if unassigned_before != unassigned_after:
        reasons.append("UNASSIGNED_STEREO_COUNT_CHANGED")

    return StandardizationResult(
        input_smiles=source_smiles,
        canonical_input_smiles=before,
        normalized_smiles=after,
        status=(
            StandardizationStatus.REVIEW_REQUIRED
            if reasons
            else StandardizationStatus.PASS_NO_CHANGE
        ),
        review_reasons=tuple(reasons),
        fragment_count_before=fragment_count_before,
        fragment_count_after=fragment_count_after,
        formal_charge_before=formal_charge_before,
        formal_charge_after=formal_charge_after,
        unassigned_stereocenters_before=unassigned_before,
        unassigned_stereocenters_after=unassigned_after,
    )
