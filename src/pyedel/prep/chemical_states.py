"""Bounded, auditable 2D chemical-state enumeration.

Only state graphs are produced. Neither experimental labels nor 3D poses are
assigned. A state is not a separate experimental observation.
"""

from __future__ import annotations

import hashlib
import importlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from enum import Enum
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol, TypedDict, cast

from rdkit import Chem, rdBase
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.rdchem import Atom, BondType, Mol, RWMol

from pyedel.prep.standardization import StandardizationStatus, standardize_smiles


class _ProtonationBackend(Protocol):
    def __call__(
        self,
        smiles: str,
        /,
        *,
        ph_min: float,
        ph_max: float,
        precision: float,
        max_variants: int,
        label_identifiers: bool,
        label_states: bool,
        validate_output: bool,
    ) -> object: ...


class _SmilesWriter(Protocol):
    def __call__(
        self, mol: Mol, *, canonical: bool = True, isomericSmiles: bool = True
    ) -> str: ...


class _GraphMatcher(Protocol):
    def __call__(
        self, query: Mol, *, uniquify: bool, maxMatches: int
    ) -> tuple[tuple[int, ...], ...]: ...


class _StereoInfo(Protocol):
    @property
    def type(self) -> object: ...

    @property
    def specified(self) -> object: ...

    @property
    def descriptor(self) -> object: ...

    @property
    def centeredOn(self) -> int: ...

    @property
    def controllingAtoms(self) -> Iterable[int]: ...


class _TautomerResult(Protocol):
    @property
    def status(self) -> rdMolStandardize.TautomerEnumeratorStatus: ...

    def __iter__(self) -> Iterator[Mol]: ...


class _TautomerEnumerator(Protocol):
    def SetMaxTautomers(self, limit: int) -> None: ...

    def SetMaxTransforms(self, limit: int) -> None: ...

    def Enumerate(self, molecule: Mol) -> _TautomerResult: ...


_parse = cast(Callable[[str], Mol | None], getattr(Chem, "MolFromSmiles"))
_write = cast(_SmilesWriter, getattr(Chem, "MolToSmiles"))
_charge = cast(Callable[[Mol], int], getattr(Chem, "GetFormalCharge"))
_stereos = cast(
    Callable[[Mol], Iterable[_StereoInfo]], getattr(Chem, "FindPotentialStereo")
)
_make_rw_mol = cast(Callable[[], RWMol], getattr(Chem, "RWMol"))
_renumber_atoms = cast(Callable[[Mol, list[int]], Mol], getattr(Chem, "RenumberAtoms"))
# RDKit returns Atom objects here, but its stub leaves tuple items unknown.
_neighbors = cast(Callable[[Atom], tuple[Atom, ...]], getattr(Atom, "GetNeighbors"))
_make_tautomer_enumerator = cast(
    Callable[[], _TautomerEnumerator], getattr(rdMolStandardize, "TautomerEnumerator")
)


# Boost.Python exposes these enum members at runtime, but the stubs omit them.
_single_bond = cast(BondType, getattr(BondType, "SINGLE"))
_tautomer_completed = cast(
    rdMolStandardize.TautomerEnumeratorStatus,
    getattr(rdMolStandardize.TautomerEnumeratorStatus, "Completed"),
)


__all__ = [
    "ChemicalState",
    "EnumerationOrder",
    "EnumerationResult",
    "EnumerationStatus",
    "enumerate_chemical_states",
    "enumerate_protonation_states",
    "enumerate_tautomers",
]


class EnumerationOrder(str, Enum):
    PROTONATION_ONLY = "PROTONATION_ONLY"
    TAUTOMER_ONLY = "TAUTOMER_ONLY"
    PROTONATION_THEN_TAUTOMER = "PROTONATION_THEN_TAUTOMER"
    TAUTOMER_THEN_PROTONATION = "TAUTOMER_THEN_PROTONATION"
    BOTH_FOR_COMPARISON = "BOTH_FOR_COMPARISON"


class EnumerationStatus(str, Enum):
    COMPLETE = "COMPLETE"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    INCOMPLETE = "INCOMPLETE"
    FAILED = "FAILED"


@dataclass(frozen=True, slots=True)
class ChemicalState:
    parent_id: str
    state_id: str
    isomeric_smiles: str
    formal_charge: int
    generation_paths: tuple[str, ...]
    review_reasons: tuple[str, ...]


class _ResultContext(TypedDict):
    parent_id: str
    source_smiles: str
    order: EnumerationOrder
    ph_reference: float
    ph_min: float
    ph_max: float
    protonation_cap: int
    protonation_precision: float
    tautomer_cap: int
    transform_cap: int
    overall_cap: int
    source_sha256: str
    rdkit_version: str
    dimorphite_version: str | None


def _validate_order(order: object) -> None:
    if not isinstance(order, EnumerationOrder):
        raise ValueError("order must be an explicit EnumerationOrder")


@dataclass(frozen=True, slots=True)
class EnumerationResult:
    parent_id: str
    source_smiles: str
    canonical_source_smiles: str | None
    order: EnumerationOrder
    status: EnumerationStatus
    states: tuple[ChemicalState, ...]
    issues: tuple[str, ...]
    ph_reference: float
    ph_min: float
    ph_max: float
    protonation_cap: int
    protonation_precision: float
    tautomer_cap: int
    transform_cap: int
    overall_cap: int
    source_sha256: str
    rdkit_version: str
    dimorphite_version: str | None
    only_protonation_first: tuple[str, ...]
    only_tautomer_first: tuple[str, ...]
    # Comparison fields are populated for BOTH_FOR_COMPARISON only.
    # 'only_protonation_first' means protonation-first minus tautomer-first.
    # Neither route is designated as the production route.

    @property
    def production_admission_permitted(self) -> bool:
        """Enumeration alone cannot approve a state for downstream modeling."""
        return False


@dataclass(frozen=True, slots=True)
class _Stage:
    smiles: tuple[str, ...]
    issues: tuple[str, ...] = ()
    incomplete: bool = False
    failed: bool = False


def _canonical(smiles: str) -> str:
    mol = _parse(smiles)
    if mol is None:
        raise ValueError("invalid or unsanitizable state SMILES")
    return _write(mol, canonical=True, isomericSmiles=True)


def _heavy_graph_with_indices(mol: Mol) -> tuple[Mol, tuple[int, ...]]:
    """Uncharged, single-bond heavy-atom graph for atom correspondence."""
    graph = _make_rw_mol()
    positions: dict[int, int] = {}
    indices: list[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 1:
            continue
        replica = Atom(atom.GetAtomicNum())
        replica.SetIsotope(atom.GetIsotope())
        positions[atom.GetIdx()] = graph.AddAtom(replica)
        indices.append(atom.GetIdx())
    for bond in mol.GetBonds():
        first = bond.GetBeginAtomIdx()
        second = bond.GetEndAtomIdx()
        if first in positions and second in positions:
            graph.AddBond(positions[first], positions[second], _single_bond)
    return graph.GetMol(), tuple(indices)


def _graph_signature(mol: Mol) -> str:
    """Heavy-atom connectivity, element and isotope, ignoring bond orders."""
    graph, _ = _heavy_graph_with_indices(mol)
    return _write(graph, canonical=True)


def _aligned_stereo_signature(
    mol: Mol, heavy_order: tuple[int, ...]
) -> tuple[tuple[str, tuple[int, ...], str, str], ...]:
    """Anchor stereogenic centers to mapped atoms, not unordered descriptors.

    RenumberAtoms adjusts local tetrahedral parity for atom-order changes.
    Bond-based centers are keyed by their mapped endpoint indices, rather
    than RDKit bond indices, which are not invariant under input reordering.
    """
    rank = {index: position for position, index in enumerate(heavy_order)}
    remaining = sorted(
        (atom.GetIdx() for atom in mol.GetAtoms() if atom.GetIdx() not in rank),
        key=lambda index: (
            min(
                (
                    rank.get(neighbor.GetIdx(), mol.GetNumAtoms())
                    for neighbor in _neighbors(mol.GetAtomWithIdx(index))
                ),
                default=mol.GetNumAtoms(),
            ),
            mol.GetAtomWithIdx(index).GetAtomicNum(),
            mol.GetAtomWithIdx(index).GetIsotope(),
            index,
        ),
    )
    aligned = _renumber_atoms(mol, list(heavy_order) + remaining)
    signature: list[tuple[str, tuple[int, ...], str, str]] = []
    for info in _stereos(aligned):
        kind = str(info.type)
        if kind.startswith("Atom_"):
            center = (info.centeredOn,)
        else:
            bond = aligned.GetBondWithIdx(info.centeredOn)
            center = tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
        descriptor = str(info.descriptor)
        if kind == "Bond_Double" and descriptor in ("Bond_Cis", "Bond_Trans"):
            controls = tuple(info.controllingAtoms)
            if len(controls) == 4:
                left, other_left, right, other_right = controls
                # Swapping one endpoint's reference substituent reverses parity.
                if (left > other_left) != (right > other_right):
                    descriptor = (
                        "Bond_Trans" if descriptor == "Bond_Cis" else "Bond_Cis"
                    )
        signature.append((kind, center, str(info.specified), descriptor))
    return tuple(sorted(signature))


def _stereochemistry_changed(source: Mol, product: Mol) -> bool:
    """Conservatively check stereo under heavy-atom graph isomorphisms.

    All possible heavy-atom mappings are considered up to a finite search
    bound. A preserving mapping establishes equivalence under graph symmetry.
    Missing correspondence, an exceeded search bound, or changed descriptors
    requires review. No chemical state is removed by this check.
    """
    if not tuple(_stereos(source)) and not tuple(_stereos(product)):
        return False
    source_graph, source_indices = _heavy_graph_with_indices(source)
    product_graph, product_indices = _heavy_graph_with_indices(product)
    if source_graph.GetNumAtoms() != product_graph.GetNumAtoms():
        return True
    source_signature = _aligned_stereo_signature(source, source_indices)
    # An arbitrary single atom index mapping is unsafe on symmetric graphs.
    matcher = cast(_GraphMatcher, getattr(product_graph, "GetSubstructMatches"))
    mappings = matcher(source_graph, uniquify=False, maxMatches=4096)
    for mapping in mappings:
        product_order = tuple(product_indices[index] for index in mapping)
        if source_signature == _aligned_stereo_signature(product, product_order):
            return False
    return True


def _isotopic_hydrogens(mol: Mol) -> tuple[int, ...]:
    return tuple(
        sorted(
            atom.GetIsotope()
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 1 and atom.GetIsotope()
        )
    )


def _review_reasons(source: Mol, product: Mol) -> tuple[str, ...]:
    reasons: list[str] = []
    if _graph_signature(source) != _graph_signature(product):
        reasons.append("HEAVY_ATOM_CONNECTIVITY_OR_ISOTOPE_CHANGED")
    if _isotopic_hydrogens(source) != _isotopic_hydrogens(product):
        reasons.append("ISOTOPIC_HYDROGEN_INVENTORY_CHANGED")
    if _stereochemistry_changed(source, product):
        reasons.append("STEREOCHEMISTRY_CHANGED_OR_INVALIDATED")
    return tuple(reasons)


def _protonate(smiles: str, *, ph_min: float, ph_max: float, cap: int) -> _Stage:
    """Dimorphite-DL 2.1.0 adapter. Probe one state beyond output cap."""
    try:
        backend = importlib.import_module("dimorphite_dl")
    except ImportError:
        return _Stage((), ("DIMORPHITE_DL_NOT_INSTALLED",), failed=True)
    call = cast(_ProtonationBackend, getattr(backend, "protonate_smiles"))
    try:
        raw = call(
            smiles,
            ph_min=ph_min,
            ph_max=ph_max,
            precision=1.0,
            max_variants=cap + 1,
            label_identifiers=False,
            label_states=False,
            validate_output=True,
        )
    except Exception as error:
        return _Stage(
            (), (f"PROTONATION_BACKEND_ERROR:{type(error).__name__}",), failed=True
        )
    if not isinstance(raw, list):
        return _Stage((), ("PROTONATION_BACKEND_NONLIST_OUTPUT",), failed=True)
    valid: set[str] = set()
    issues: list[str] = []
    items = cast(list[object], raw)
    for item in items:
        if not isinstance(item, str):
            issues.append("PROTONATION_NON_SMILES_OUTPUT")
            continue
        try:
            valid.add(_canonical(item))
        except ValueError:
            issues.append("PROTONATION_INVALID_PRODUCT")
    if not valid:
        return _Stage(
            (),
            tuple(sorted(set(issues + ["PROTONATION_NO_VALID_OUTPUT"]))),
            failed=True,
        )
    ordered = tuple(sorted(valid))
    # cap+1 probe avoids silently claiming success when output exceeds cap.
    truncated = len(ordered) > cap or len(items) >= cap + 1
    if truncated:
        issues.append("PROTONATION_CAP_REACHED_OR_EXCEEDED")
    if len(items) > cap + 1:
        issues.append("PROTONATION_BACKEND_IGNORED_CAP")
    return _Stage(
        ordered[:cap],
        tuple(sorted(set(issues))),
        incomplete=truncated or bool(issues),
    )


def _tautomers(smiles: str, *, max_tautomers: int, max_transforms: int) -> _Stage:
    molecule = _parse(smiles)
    if molecule is None:
        return _Stage((), ("TAUTOMER_INVALID_INPUT",), failed=True)
    enumerator = _make_tautomer_enumerator()
    enumerator.SetMaxTautomers(max_tautomers)
    enumerator.SetMaxTransforms(max_transforms)
    try:
        result = enumerator.Enumerate(molecule)
        status = str(result.status)
        products = tuple(
            sorted({_canonical(_write(m, isomericSmiles=True)) for m in result})
        )
    except Exception as error:
        return _Stage(
            (), (f"TAUTOMER_BACKEND_ERROR:{type(error).__name__}",), failed=True
        )
    if not products:
        return _Stage((), ("TAUTOMER_NO_VALID_OUTPUT",), failed=True)
    complete = result.status == _tautomer_completed
    issues = () if complete else (f"TAUTOMER_STATUS:{status}",)
    return _Stage(products, issues, incomplete=not complete)


def _path(
    source: str,
    sequence: tuple[str, ...],
    *,
    ph_min: float,
    ph_max: float,
    protonation_cap: int,
    tautomer_cap: int,
    transform_cap: int,
    overall_cap: int,
) -> tuple[dict[str, set[str]], tuple[str, ...], bool, bool]:
    """Run an explicit sequence. Every observed failure is retained."""
    current: dict[str, set[str]] = {source: {"SOURCE"}}
    issues: list[str] = []
    incomplete = False
    failed = False
    for action in sequence:
        next_states: dict[str, set[str]] = defaultdict(set)
        for before in sorted(current):
            result = (
                _protonate(before, ph_min=ph_min, ph_max=ph_max, cap=protonation_cap)
                if action == "PROTONATION"
                else _tautomers(
                    before, max_tautomers=tautomer_cap, max_transforms=transform_cap
                )
            )
            incomplete |= result.incomplete
            failed |= result.failed
            issues.extend(f"{action}:{before}:{reason}" for reason in result.issues)
            for after in result.smiles:
                if len(next_states) >= overall_cap and after not in next_states:
                    incomplete = True
                    issues.append(f"{action}:OVERALL_STATE_CAP_REACHED")
                    continue
                for history in current[before]:
                    next_states[after].add(f"{history}>{action}")
        current = next_states
        if not current:
            failed = True
            break
    return current, tuple(sorted(set(issues))), incomplete, failed


def _package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def enumerate_chemical_states(
    parent_id: str,
    source_smiles: str,
    *,
    order: EnumerationOrder,
    ph_reference: float = 7.4,
    ph_half_width: float = 0.0001,
    protonation_cap: int = 128,
    tautomer_cap: int = 128,
    transform_cap: int = 1000,
    overall_cap: int = 512,
) -> EnumerationResult:
    """Enumerate explicit 2D variants without selecting a preferred state.

    pH bounds are a narrow backend-interface approximation around the fixed
    reference value, not measured assay pH or a physiological distribution.

    Enumeration completeness is algorithmic and cap-dependent, not proof that
    all chemically/physiologically plausible species were found.
    """
    if not parent_id.strip():
        raise ValueError("parent_id must be nonempty")
    _validate_order(order)
    if not (0 <= ph_reference <= 14 and 0 < ph_half_width < 0.1):
        raise ValueError("invalid reference pH or backend half-width")
    lo, hi = ph_reference - ph_half_width, ph_reference + ph_half_width
    if lo < 0 or hi > 14:
        raise ValueError("backend pH bounds must stay within [0,14]")
    if not all(
        1 <= value <= 100_000
        for value in (protonation_cap, tautomer_cap, transform_cap, overall_cap)
    ):
        raise ValueError("enumeration caps must be in [1, 100000]")

    input_hash = hashlib.sha256(source_smiles.encode("utf-8")).hexdigest()
    base = _ResultContext(
        parent_id=parent_id,
        source_smiles=source_smiles,
        order=order,
        ph_reference=ph_reference,
        ph_min=lo,
        ph_max=hi,
        protonation_cap=protonation_cap,
        protonation_precision=1.0,
        tautomer_cap=tautomer_cap,
        transform_cap=transform_cap,
        overall_cap=overall_cap,
        source_sha256=input_hash,
        rdkit_version=str(rdBase.rdkitVersion),
        dimorphite_version=_package_version("dimorphite-dl"),
    )
    try:
        standardized = standardize_smiles(source_smiles)
    except ValueError as error:
        return EnumerationResult(
            canonical_source_smiles=None,
            status=EnumerationStatus.FAILED,
            states=(),
            issues=(f"INPUT_INVALID:{error}",),
            only_protonation_first=(),
            only_tautomer_first=(),
            **base,
        )
    canonical = standardized.canonical_input_smiles
    if standardized.status is not StandardizationStatus.PASS_NO_CHANGE:
        return EnumerationResult(
            canonical_source_smiles=canonical,
            status=EnumerationStatus.REVIEW_REQUIRED,
            states=(),
            issues=("INPUT_STANDARDIZATION_REQUIRES_REVIEW",),
            only_protonation_first=(),
            only_tautomer_first=(),
            **base,
        )
    sequences = {
        EnumerationOrder.PROTONATION_ONLY: (("PROTONATION",),),
        EnumerationOrder.TAUTOMER_ONLY: (("TAUTOMER",),),
        EnumerationOrder.PROTONATION_THEN_TAUTOMER: (("PROTONATION", "TAUTOMER"),),
        EnumerationOrder.TAUTOMER_THEN_PROTONATION: (("TAUTOMER", "PROTONATION"),),
        EnumerationOrder.BOTH_FOR_COMPARISON: (
            ("PROTONATION", "TAUTOMER"),
            ("TAUTOMER", "PROTONATION"),
        ),
    }[order]
    source = _parse(canonical)
    assert source is not None
    combined: dict[str, set[str]] = defaultdict(set)
    issues: list[str] = []
    incomplete = failed = False
    route_sets: list[set[str]] = []
    for sequence in sequences:
        states, route_issues, short, bad = _path(
            canonical,
            sequence,
            ph_min=lo,
            ph_max=hi,
            protonation_cap=protonation_cap,
            tautomer_cap=tautomer_cap,
            transform_cap=transform_cap,
            overall_cap=overall_cap,
        )
        route_sets.append(set(states))
        incomplete |= short
        failed |= bad
        issues.extend(f"{'_THEN_'.join(sequence)}:{x}" for x in route_issues)
        for smile, paths in states.items():
            combined[smile].update(paths)
    if len(combined) > overall_cap:
        incomplete = True
        issues.append("BOTH_ROUTES_OVERALL_CAP_EXCEEDED")
    variants: list[ChemicalState] = []
    flagged = False
    for smile in sorted(combined):
        product = _parse(smile)
        if product is None:
            incomplete = True
            issues.append(f"INVALID_FINAL_SMILES:{smile}")
            continue
        review = _review_reasons(source, product)
        if review:
            flagged = True
        digest = hashlib.sha256(f"{parent_id}\0{smile}".encode()).hexdigest()[:24]
        variants.append(
            ChemicalState(
                parent_id=parent_id,
                state_id=f"STATE_{digest}",
                isomeric_smiles=smile,
                formal_charge=_charge(product),
                generation_paths=tuple(sorted(combined[smile])),
                review_reasons=review,
            )
        )
    if incomplete or len(variants) > overall_cap:
        status = EnumerationStatus.INCOMPLETE
    elif failed or not variants:
        status = (
            EnumerationStatus.FAILED if not variants else EnumerationStatus.INCOMPLETE
        )
    elif flagged:
        status = EnumerationStatus.REVIEW_REQUIRED
    else:
        status = EnumerationStatus.COMPLETE
    diff_first: tuple[str, ...] = ()
    diff_second: tuple[str, ...] = ()
    if len(route_sets) == 2:
        diff_first = tuple(sorted(route_sets[0] - route_sets[1]))
        diff_second = tuple(sorted(route_sets[1] - route_sets[0]))
        if diff_first or diff_second:
            issues.append("ENUMERATION_ORDERS_DIFFER")
            if status is EnumerationStatus.COMPLETE:
                status = EnumerationStatus.REVIEW_REQUIRED
    return EnumerationResult(
        canonical_source_smiles=canonical,
        status=status,
        states=tuple(variants),
        issues=tuple(sorted(set(issues))),
        only_protonation_first=diff_first,
        only_tautomer_first=diff_second,
        **base,
    )


def enumerate_protonation_states(
    parent_id: str,
    source_smiles: str,
    *,
    ph_reference: float = 7.4,
    ph_half_width: float = 0.0001,
    protonation_cap: int = 128,
    overall_cap: int = 512,
) -> EnumerationResult:
    """Protonation-only helper, without selecting a preferred state."""
    return enumerate_chemical_states(
        parent_id,
        source_smiles,
        order=EnumerationOrder.PROTONATION_ONLY,
        ph_reference=ph_reference,
        ph_half_width=ph_half_width,
        protonation_cap=protonation_cap,
        overall_cap=overall_cap,
    )


def enumerate_tautomers(
    parent_id: str,
    source_smiles: str,
    *,
    tautomer_cap: int = 128,
    transform_cap: int = 1000,
    overall_cap: int = 512,
) -> EnumerationResult:
    """Tautomer-only helper, without selecting a preferred state."""
    return enumerate_chemical_states(
        parent_id,
        source_smiles,
        order=EnumerationOrder.TAUTOMER_ONLY,
        tautomer_cap=tautomer_cap,
        transform_cap=transform_cap,
        overall_cap=overall_cap,
    )
