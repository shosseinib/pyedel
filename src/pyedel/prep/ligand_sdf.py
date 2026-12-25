"""Engine-independent preparation of declared ligand states and SDF validation."""

from __future__ import annotations

import io
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray
from rdkit import Chem, rdBase
from rdkit.Chem import AllChem
from rdkit.Chem.rdchem import Atom, Bond, Conformer, Mol
from rdkit.Geometry import Point3D

from pyedel.prep.chemical_states import (
    _aligned_stereo_signature,  # pyright: ignore[reportPrivateUsage]
    _heavy_graph_with_indices,  # pyright: ignore[reportPrivateUsage]
)
from pyedel.prep.contracts import LigandPreparationRequest, PreparedChemicalState
from pyedel.prep.provenance import file_sha256

__all__ = [
    "SDFError",
    "SDFFailure",
    "declare_ligand_sdf_state",
    "SDFPreparationResult",
    "prepare_ligand_sdf",
    "validate_ligand_sdf",
]


class SDFFailure(StrEnum):
    INVALID_RECORD = "INVALID_RECORD"
    INVALID_GEOMETRY = "INVALID_GEOMETRY"
    STATE_MISMATCH = "STATE_MISMATCH"
    STEREO_MISMATCH = "STEREO_MISMATCH"
    HYDROGEN_MISMATCH = "HYDROGEN_MISMATCH"
    UNSUPPORTED_STATE_CHANGE = "UNSUPPORTED_STATE_CHANGE"
    EMBEDDING_FAILED = "EMBEDDING_FAILED"
    MMFF_PARAMETERS_MISSING = "MMFF_PARAMETERS_MISSING"
    MMFF_NOT_CONVERGED = "MMFF_NOT_CONVERGED"
    ROUND_TRIP_FAILED = "ROUND_TRIP_FAILED"


class SDFError(ValueError):
    """Classified preparation or validation failure."""

    def __init__(self, reason: SDFFailure, detail: str) -> None:
        super().__init__(detail)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class SDFPreparationResult:
    path: Path
    sha256: str
    source_sha256: str | None
    state_smiles: str
    formal_charge: int
    operation: str
    rdkit_version: str
    mmff_status: int | None
    max_retained_atom_displacement: float | None
    embedding_attempts: int = 0


class _AddHs(Protocol):
    def __call__(self, mol: Mol, *, addCoords: bool = False) -> Mol: ...


class _Matcher(Protocol):
    def __call__(
        self, query: Mol, *, uniquify: bool, maxMatches: int
    ) -> tuple[tuple[int, ...], ...]: ...


class _Stereo(Protocol):
    @property
    def specified(self) -> object: ...


class _Optimize(Protocol):
    def __call__(self, mol: Mol, *, mmffVariant: str, maxIters: int) -> int: ...


class _EmbedParameters(Protocol):
    randomSeed: int
    numThreads: int
    enforceChirality: bool
    pruneRmsThresh: float


class _Writer(Protocol):
    def write(self, mol: Mol) -> None: ...
    def flush(self) -> None: ...


_parse = cast(Callable[[str], Mol | None], getattr(Chem, "MolFromSmiles"))
_smiles = cast(Callable[[Mol], str], getattr(Chem, "MolToSmiles"))
_key = cast(Callable[[Mol], str], getattr(Chem, "MolToInchiKey"))
_charge = cast(Callable[[Mol], int], getattr(Chem, "GetFormalCharge"))
_remove_h = cast(Callable[[Mol], Mol], getattr(Chem, "RemoveHs"))
_add_h = cast(_AddHs, getattr(Chem, "AddHs"))
_clone = cast(Callable[[Mol], Mol], Mol)
_remove_stereo = cast(Callable[[Mol], None], getattr(Chem, "RemoveStereochemistry"))
_infer_stereo = cast(
    Callable[[Mol], None], getattr(Chem, "AssignStereochemistryFrom3D")
)
_potential_stereo = cast(
    Callable[[Mol], Iterable[_Stereo]], getattr(Chem, "FindPotentialStereo")
)
_has_mmff = cast(Callable[[Mol], bool], getattr(AllChem, "MMFFHasAllMoleculeParams"))
_etkdg = cast(Callable[[], _EmbedParameters], getattr(AllChem, "ETKDGv3"))
_embed = cast(Callable[[Mol, _EmbedParameters], int], getattr(AllChem, "EmbedMolecule"))
_positions = cast(
    Callable[[Conformer], NDArray[np.float64]], getattr(Conformer, "GetPositions")
)
_neighbors = cast(Callable[[Atom], tuple[Atom, ...]], getattr(Atom, "GetNeighbors"))
_open_records = cast(
    Callable[..., Iterable[Mol | None]], getattr(Chem, "ForwardSDMolSupplier")
)
_writer = cast(Callable[[io.StringIO], _Writer], getattr(Chem, "SDWriter"))


def _read_record(data: bytes, record: int | None) -> Mol:
    if not data.strip() or record is not None and record < 1:
        raise SDFError(SDFFailure.INVALID_RECORD, "empty SDF or invalid record number")
    records = tuple(_open_records(io.BytesIO(data), sanitize=True, removeHs=False))
    if record is None and len(records) != 1:
        raise SDFError(SDFFailure.INVALID_RECORD, "expected exactly one SDF record")
    index = 0 if record is None else record - 1
    mol = records[index] if index < len(records) else None
    if mol is None:
        raise SDFError(SDFFailure.INVALID_RECORD, "selected SDF record did not parse")
    return mol


def _geometry(mol: Mol) -> NDArray[np.float64]:
    if mol.GetNumConformers() != 1 or not mol.GetConformer().Is3D():
        raise SDFError(SDFFailure.INVALID_GEOMETRY, "expected one 3D conformer")
    xyz = _positions(mol.GetConformer())
    if not np.isfinite(xyz).all() or len(np.unique(xyz, axis=0)) != len(xyz):
        raise SDFError(
            SDFFailure.INVALID_GEOMETRY, "nonfinite or coincident coordinates"
        )
    # Planar molecules can have valid 3D coordinates. Reject collapsed geometry.
    if len(xyz) > 2 and np.linalg.matrix_rank(xyz - xyz.mean(axis=0)) < 2:
        raise SDFError(SDFFailure.INVALID_GEOMETRY, "coordinates collapse to a line")
    return xyz


def _coordinate_graph(mol: Mol) -> str:
    perceived = _clone(mol)
    _remove_stereo(perceived)
    for item in (*perceived.GetAtoms(), *perceived.GetBonds()):
        for name in ("_UnknownStereo", "_MolFileBondStereo", "_MolFileBondCfg"):
            if item.HasProp(name):
                item.ClearProp(name)
    _infer_stereo(perceived)
    return _smiles(_remove_h(perceived))


def _assert_stereo(mol: Mol) -> None:
    # A source unknown marker must not be silently upgraded from coordinates.
    if any(bond.HasProp("_UnknownStereo") for bond in mol.GetBonds()) or any(
        str(site.specified) != "Specified" for site in _potential_stereo(mol)
    ):
        raise SDFError(
            SDFFailure.STEREO_MISMATCH, "undefined or unknown encoded stereo"
        )
    if _coordinate_graph(mol) != _smiles(_remove_h(mol)):
        raise SDFError(
            SDFFailure.STEREO_MISMATCH,
            "coordinate-derived stereo differs from encoded graph",
        )


def declare_ligand_sdf_state(
    compound_id: str, state_id: str, smiles: str, *, provenance: str
) -> LigandPreparationRequest:
    """Construct a declared state from a previously assigned chemical-state graph."""
    molecule = _parse(smiles)
    if molecule is None:
        raise SDFError(SDFFailure.STATE_MISMATCH, "invalid declared chemical state")
    state = PreparedChemicalState(
        compound_id=compound_id,
        state_label=state_id,
        formal_charge=_charge(molecule),
        protonation_note=provenance,
        tautomer_note="declared graph",
        stereochemistry_note="declared graph",
        identity_inchikey=_key(molecule),
    )
    return LigandPreparationRequest(
        compound_id=compound_id, state=state, source_smiles=smiles
    )


def _declared(request: LigandPreparationRequest) -> Mol:
    mol = _parse(request.source_smiles)
    if (
        mol is None
        or _key(mol) != request.state.identity_inchikey
        or _charge(mol) != request.state.formal_charge
    ):
        raise SDFError(
            SDFFailure.STATE_MISMATCH,
            "SMILES, charge and declared state key must agree",
        )
    return mol


def _validate(mol: Mol, declared: Mol) -> None:
    _geometry(mol)
    if _smiles(_remove_h(mol)) != _smiles(declared) or _key(mol) != _key(declared):
        raise SDFError(
            SDFFailure.STATE_MISMATCH, "SDF differs from the declared state graph"
        )
    if any(a.GetNumImplicitHs() or a.GetNumExplicitHs() for a in mol.GetAtoms()):
        raise SDFError(
            SDFFailure.HYDROGEN_MISMATCH,
            "hydrogens must be represented as coordinate-bearing atoms",
        )
    _assert_stereo(mol)


def _protonation_correspondence(source: Mol, target: Mol) -> dict[int, int]:
    """Map isotope-labelled atoms and require charge-only hydrogen changes."""
    left, left_ids = _heavy_graph_with_indices(source)
    right, right_ids = _heavy_graph_with_indices(target)
    if len(left_ids) != len(right_ids):
        raise SDFError(
            SDFFailure.UNSUPPORTED_STATE_CHANGE, "different heavy atom counts"
        )
    matches = cast(_Matcher, getattr(right, "GetSubstructMatches"))(
        left, uniquify=False, maxMatches=4096
    )
    bond_between = cast(
        Callable[[int, int], Bond | None], getattr(target, "GetBondBetweenAtoms")
    )
    source_stereo = _aligned_stereo_signature(source, left_ids)
    for match in matches:
        order = tuple(right_ids[i] for i in match)
        mapping = dict(zip(left_ids, order, strict=True))
        if source_stereo != _aligned_stereo_signature(target, order):
            continue
        if any(
            (
                other := bond_between(
                    mapping[b.GetBeginAtomIdx()], mapping[b.GetEndAtomIdx()]
                )
            )
            is None
            or b.GetBondType() != other.GetBondType()
            for b in source.GetBonds()
            if b.GetBeginAtomIdx() in mapping and b.GetEndAtomIdx() in mapping
        ):
            continue
        compatible = True
        for i, j in zip(left_ids, order, strict=True):
            a, b = source.GetAtomWithIdx(i), target.GetAtomWithIdx(j)
            if (
                a.GetTotalNumHs() - b.GetTotalNumHs()
                != a.GetFormalCharge() - b.GetFormalCharge()
            ):
                compatible = False
                break
            left_h = sorted(
                (n.GetIsotope(), n.GetIdx())
                for n in _neighbors(a)
                if n.GetAtomicNum() == 1
            )
            right_h = sorted(
                (n.GetIsotope(), n.GetIdx())
                for n in _neighbors(b)
                if n.GetAtomicNum() == 1
            )
            if [iso for iso, _ in left_h] != [iso for iso, _ in right_h]:
                compatible = False
                break
            mapping.update((x[1], y[1]) for x, y in zip(left_h, right_h, strict=True))
        if compatible and len(mapping) == source.GetNumAtoms() == target.GetNumAtoms():
            return mapping
    raise SDFError(
        SDFFailure.UNSUPPORTED_STATE_CHANGE,
        "no stereo-preserving, isotope-preserving protonation mapping",
    )


def _mmff(mol: Mol, iterations: int) -> None:
    if not _has_mmff(mol):
        raise SDFError(
            SDFFailure.MMFF_PARAMETERS_MISSING, "MMFF94s parameters unavailable"
        )
    optimize = cast(_Optimize, getattr(AllChem, "MMFFOptimizeMolecule"))
    status = optimize(mol, mmffVariant="MMFF94s", maxIters=iterations)
    if status != 0:
        detail = (
            f"MMFF optimisation did not converge within {iterations} iterations"
            if status == 1
            else f"MMFF optimisation failed: status={status}"
        )
        raise SDFError(SDFFailure.MMFF_NOT_CONVERGED, detail)


def _embed_coordinates(molecule: Mol, seed: int, attempts: int) -> int:
    if attempts < 1 or not -1 <= seed < 2**31 - 1 or seed == -1 and attempts != 1:
        raise ValueError("embedding requires a valid seed and positive attempt bound")
    for attempt in range(1, attempts + 1):
        settings = _etkdg()
        settings.randomSeed = -1 if seed == -1 else (seed + attempt - 1) % (2**31 - 1)
        settings.numThreads = 1
        settings.enforceChirality = True
        settings.pruneRmsThresh = -1.0
        if _embed(molecule, settings) == 0:
            return attempt
    raise SDFError(
        SDFFailure.EMBEDDING_FAILED, f"ETKDG embedding failed after {attempts} attempts"
    )


def _serialize(mol: Mol) -> bytes:
    # A clean clone prevents assay fields leaking into operational records.
    copy = _clone(mol)
    for name in copy.GetPropNames():
        copy.ClearProp(str(name))
    stream = io.StringIO()
    writer = _writer(stream)
    writer.write(copy)
    writer.flush()
    return stream.getvalue().encode()


def validate_ligand_sdf(
    request: LigandPreparationRequest, path: Path
) -> SDFPreparationResult:
    """Validate exactly one complete, declared chemical state from SDF bytes."""
    declared = _declared(request)
    data = path.read_bytes()
    _validate(_read_record(data, None), declared)
    return SDFPreparationResult(
        path,
        file_sha256(path),
        None,
        _smiles(declared),
        request.state.formal_charge,
        "validated",
        str(rdBase.rdkitVersion),
        None,
        None,
    )


def prepare_ligand_sdf(
    request: LigandPreparationRequest,
    *,
    output: Path,
    source: Path | None = None,
    source_record: int | None = None,
    source_smiles: str | None = None,
    embedding_retries: int = 3,
) -> SDFPreparationResult:
    """Reuse a pose, transfer a validated protonation state, or embed explicitly."""
    declared = _declared(request)
    displacement = None
    mmff_status = None
    attempts = 0
    source_hash = None
    if source is None:
        if request.seed < 0:
            raise ValueError("SDF embedding requires a deterministic nonnegative seed")
        if any(
            str(site.specified) != "Specified" for site in _potential_stereo(declared)
        ):
            raise SDFError(
                SDFFailure.STEREO_MISMATCH,
                "embedding requires a complete stereo declaration",
            )
        final = _add_h(declared)
        attempts = _embed_coordinates(final, request.seed, embedding_retries)
        _mmff(final, request.mmff_max_iterations)
        mmff_status = 0
        operation = "embedded"
    else:
        source_hash = file_sha256(source)
        original = _read_record(source.read_bytes(), source_record)
        _geometry(original)
        _assert_stereo(original)
        normalized = _remove_h(original)
        if source_smiles is not None:
            expected = _parse(source_smiles)
            if expected is None or _smiles(expected) != _smiles(normalized):
                raise SDFError(
                    SDFFailure.STATE_MISMATCH,
                    "starting SDF differs from declared source state",
                )
        if _smiles(normalized) == _smiles(declared):
            final = _add_h(original, addCoords=True)
            operation = (
                "coordinates_reused"
                if final.GetNumAtoms() == original.GetNumAtoms()
                else "hydrogens_completed"
            )
            displacement = 0.0
        else:
            mapping = _protonation_correspondence(normalized, declared)
            xyz = _geometry(normalized)
            pose = Conformer(declared.GetNumAtoms())
            pose.Set3D(True)
            set_position = cast(
                Callable[[int, Point3D], None], getattr(pose, "SetAtomPosition")
            )
            for i, j in mapping.items():
                x, y, z = (float(value) for value in xyz[i])
                set_position(j, Point3D(x, y, z))
            declared.AddConformer(pose, assignId=True)
            final = _add_h(declared, addCoords=True)
            _validate(final, declared)
            _mmff(final, request.mmff_max_iterations)
            mmff_status = 0
            operation = "protonation_relaxed"
            optimized = _geometry(final)
            displacement = max(
                float(np.linalg.norm(optimized[j] - xyz[i])) for i, j in mapping.items()
            )
    _validate(final, declared)
    data = _serialize(final)
    try:
        _validate(_read_record(data, None), declared)
    except SDFError as error:
        raise SDFError(SDFFailure.ROUND_TRIP_FAILED, str(error)) from error
    with output.open("xb") as stream:
        stream.write(data)
    return SDFPreparationResult(
        output,
        file_sha256(output),
        source_hash,
        _smiles(declared),
        request.state.formal_charge,
        operation,
        str(rdBase.rdkitVersion),
        mmff_status,
        displacement,
        attempts,
    )
