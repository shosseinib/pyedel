"""Ligand chemical-state representation and Meeko/RDKit preparation adapter.

The SMILES path embeds an RDKit conformer. The SDF path retains an existing
three-dimensional, fully explicit-H chemical state. Both paths use the same
Meeko PDBQT writer, identity mapping, and validated provenance contract.
"""

from __future__ import annotations

import math
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol, TypedDict, cast

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem as AllChem
from rdkit.Chem.rdchem import Mol, StereoSpecified, StereoType

from pyedel.prep.contracts import (
    AtomIdentityMapping,
    LigandPreparationRequest,
    PreparationCheck,
    PreparationProvenance,
    PreparationStatus,
    PreparedLigand,
)
from pyedel.prep.elements import element_from_ad4_type
from pyedel.prep.ligand_sdf import (
    _embed_coordinates,  # pyright: ignore[reportPrivateUsage]
    _mmff,  # pyright: ignore[reportPrivateUsage]
    _read_record,  # pyright: ignore[reportPrivateUsage]
)
from pyedel.prep.provenance import file_sha256


__all__ = ["prepare_ligand", "prepare_ligand_from_sdf"]


cast(Callable[[str], None], getattr(RDLogger, "DisableLog"))("rdApp.*")


class _Point3D(Protocol):
    """Coordinates exposed by RDKit's Boost.Python point object."""

    @property
    def x(self) -> float: ...
    @property
    def y(self) -> float: ...
    @property
    def z(self) -> float: ...


class _AtomTypes(TypedDict):
    """Fields consumed by ligand identity and atom-count validation."""

    element: str
    atom_type: str


class _PdbqtAtom(_AtomTypes):
    """Exact fields produced by the fixed-column ligand parser."""

    serial: int
    name: str
    x: float
    y: float
    z: float
    charge: float


class _SmilesWriter(Protocol):
    def __call__(self, mol: Mol, isomericSmiles: bool = True) -> str: ...


class _SdfWriter(Protocol):
    def write(self, mol: Mol) -> None: ...
    def close(self) -> None: ...


class _StereoInfo(Protocol):
    """Read-only part of RDKit StereoInfo used by the ambiguity guard."""

    @property
    def type(self) -> StereoType: ...

    @property
    def centeredOn(self) -> int: ...

    @property
    def specified(self) -> StereoSpecified: ...


# Narrow the documented call forms used here. The installed RDKit stubs leave
# molecule parameters and StereoInfo properties unresolved, and omit the parser's
# None return. These bindings call RDKit directly; they do not implement chemistry.
_mol_from_smiles = cast(Callable[[str], Mol | None], getattr(Chem, "MolFromSmiles"))
_mol_to_smiles = cast(_SmilesWriter, getattr(Chem, "MolToSmiles"))
_mol_to_inchikey = cast(Callable[[Mol], str], getattr(Chem, "MolToInchiKey"))
_formal_charge = cast(Callable[[Mol], int], getattr(Chem, "GetFormalCharge"))
_remove_hs = cast(Callable[[Mol], Mol], getattr(Chem, "RemoveHs"))
_potential_stereo = cast(
    Callable[[Mol], Sequence[_StereoInfo]], getattr(Chem, "FindPotentialStereo")
)

_add_hs = cast(Callable[[Mol], Mol], getattr(Chem, "AddHs"))
_assign_stereo = cast(
    Callable[[Mol], None], getattr(Chem, "AssignStereochemistryFrom3D")
)
_sdf_writer = cast(Callable[[str], _SdfWriter], getattr(Chem, "SDWriter"))

_specified_stereo = cast(StereoSpecified, getattr(StereoSpecified, "Specified"))


@dataclass(frozen=True, slots=True, kw_only=True)
class _Embedded:
    """Embedded RDKit molecule and the recorded embedding facts."""

    molecule: Mol
    unassigned_centres_before: int
    generated_stereo_centres: tuple[str, ...]


def _engine_script(name: str) -> str:
    """Return the Meeko ligand entry point beside the running interpreter."""
    candidate = Path(sys.executable).parent / name
    if not candidate.exists():
        raise RuntimeError(
            f"{name} is not installed beside {sys.executable}; "
            "install the 'preparation' extra in the Poetry environment"
        )
    return str(candidate)


def _embed(request: LigandPreparationRequest) -> _Embedded:
    """Embed only a fully specified chemical state, without choosing stereochemistry."""
    molecule = _mol_from_smiles(request.source_smiles)
    if molecule is None:
        raise ValueError(f"cannot parse source SMILES for {request.compound_id}")
    # A fixed 3D seed cannot supply missing experimental stereochemistry.
    # FindPotentialStereo covers stereogenic bonds as well as tetrahedral centres.
    unspecified = tuple(
        f"{stereo.type}@{stereo.centeredOn}:{stereo.specified}"
        for stereo in _potential_stereo(molecule)
        if stereo.specified is not _specified_stereo
    )
    if unspecified:
        raise ValueError(
            f"source SMILES has unspecified stereochemistry for {request.compound_id}: "
            + ", ".join(unspecified)
            + "; supply a state-explicit stereoisomer before embedding"
        )
    source_graph = _mol_to_smiles(molecule)
    if _mol_to_inchikey(molecule) != request.state.identity_inchikey:
        raise ValueError("source SMILES InChIKey differs from declared chemical state")
    if _formal_charge(molecule) != request.state.formal_charge:
        raise ValueError(
            "source SMILES formal charge differs from declared chemical state"
        )
    molecule = _add_hs(molecule)
    _embed_coordinates(molecule, request.seed, 1)
    _mmff(molecule, request.mmff_max_iterations)
    _assign_stereo(molecule)
    if _mol_to_smiles(_remove_hs(molecule)) != source_graph:
        raise ValueError(
            "embedded chemical graph or stereochemistry differs from declared SMILES"
        )
    return _Embedded(
        molecule=molecule,
        unassigned_centres_before=0,
        generated_stereo_centres=(),
    )


def _run(command: Iterable[str], log_path: Path) -> None:
    """Run the Meeko ligand command and fail closed."""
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
            f"ligand preparation engine failed with exit code {result.returncode}; "
            f"see {log_path}"
        )


def _parse_pdbqt(path: Path) -> tuple[_PdbqtAtom, ...]:
    """Parse ligand PDBQT atoms by fixed columns."""
    atoms: list[_PdbqtAtom] = []
    for line in path.read_text().splitlines():
        if not line.startswith("ATOM"):
            continue
        atype = line[77:].strip()
        atoms.append(
            {
                "serial": int(line[6:11]),
                "name": line[12:16].strip(),
                "x": float(line[30:38]),
                "y": float(line[38:46]),
                "z": float(line[46:54]),
                "charge": float(line[70:76]),
                "atom_type": atype,
                "element": element_from_ad4_type(atype, line[12:16].strip()),
            }
        )
    if not atoms:
        raise ValueError(f"no ligand atoms parsed from {path}")
    return tuple(atoms)


def _is_auxiliary(atom: _AtomTypes) -> bool:
    """Return whether the atom is a Meeko macrocycle pseudo atom."""
    return str(atom["element"]) == "G"


def _index_map(path: Path) -> dict[int, int]:
    """Return prepared serial -> 0-based source atom index from Meeko remarks."""
    mapping: dict[int, int] = {}
    for line in path.read_text().splitlines():
        if not line.startswith("REMARK INDEX MAP"):
            continue
        values = [int(item) for item in line.split()[3:]]
        if len(values) % 2:
            raise ValueError("malformed INDEX MAP remark")
        for source_1based, serial in zip(values[::2], values[1::2]):
            mapping[serial] = source_1based - 1
    if not mapping:
        raise ValueError("ligand PDBQT has no INDEX MAP remark")
    return mapping


def _torsdof(path: Path) -> int:
    """Return the TORSDOF value, requiring the record."""
    for line in path.read_text().splitlines():
        if line.startswith("TORSDOF"):
            return int(line.split()[1])
    raise ValueError("ligand PDBQT lacks a TORSDOF record")


def _validate(
    *,
    request: LigandPreparationRequest,
    embedded: _Embedded,
    prepared_atoms: tuple[_AtomTypes, ...],
    mapping: tuple[AtomIdentityMapping, ...],
    prepared_inchikey: str,
    prepared_charge: int,
    torsdof: int,
) -> tuple[PreparationCheck, ...]:
    """Run L1-L7 for one prepared ligand."""
    checks: list[PreparationCheck] = []

    def record(check_id: str, passed: bool, detail: str) -> None:
        checks.append(
            PreparationCheck(
                check_id=check_id,
                status=PreparationStatus.PASS if passed else PreparationStatus.FAIL,
                detail=detail,
            )
        )

    source_molecule = _mol_from_smiles(request.source_smiles)
    source_key = (
        _mol_to_inchikey(source_molecule) if source_molecule is not None else None
    )
    skeleton = request.state.identity_inchikey.split("-")[0]
    prepared_skeleton = prepared_inchikey.split("-")[0]
    record(
        "L1",
        source_key == request.state.identity_inchikey,
        f"source InChIKey={source_key}; declared={request.state.identity_inchikey}",
    )
    record(
        "L2",
        prepared_skeleton == skeleton
        and prepared_charge == request.state.formal_charge
        and prepared_inchikey == request.state.identity_inchikey,
        f"prepared InChIKey={prepared_inchikey}; charge={prepared_charge}; "
        f"declared charge={request.state.formal_charge}",
    )
    record(
        "L3",
        embedded.unassigned_centres_before == 0
        and not embedded.generated_stereo_centres,
        f"unassigned centres before embedding={embedded.unassigned_centres_before}; "
        f"generated={list(embedded.generated_stereo_centres)}",
    )
    source_graph = (
        _mol_to_smiles(source_molecule) if source_molecule is not None else None
    )
    # Boost.Python molecule descriptors are also unresolved in the installed stubs.
    prepared_molecule = cast(Mol, getattr(embedded, "molecule"))
    prepared_graph = _mol_to_smiles(_remove_hs(prepared_molecule))
    record(
        "L4",
        source_graph is not None and prepared_graph == source_graph,
        f"declared graph={source_graph}; prepared graph={prepared_graph}",
    )
    heavy_prepared = [
        atom
        for atom in prepared_atoms
        if atom["element"] != "H" and not _is_auxiliary(atom)
    ]
    auxiliary = [atom for atom in prepared_atoms if _is_auxiliary(atom)]
    record(
        "L5",
        len(mapping) + len(auxiliary) == len(prepared_atoms)
        and len(heavy_prepared) == sum(1 for item in mapping if item.element != "H"),
        f"mapped atoms={len(mapping)}; auxiliary={len(auxiliary)}; "
        f"prepared atoms={len(prepared_atoms)}",
    )
    record(
        "L6",
        torsdof >= 0
        and all(atom["atom_type"] for atom in prepared_atoms)
        and len(prepared_atoms) == len(mapping) + len(auxiliary),
        f"torsdof={torsdof}; atom types assigned; auxiliary={len(auxiliary)}",
    )
    record(
        "L7",
        len(heavy_prepared)
        == cast(Mol, getattr(embedded, "molecule")).GetNumHeavyAtoms(),
        f"heavy prepared={len(heavy_prepared)}; source heavy="
        f"{cast(Mol, getattr(embedded, 'molecule')).GetNumHeavyAtoms()}",
    )
    return tuple(checks)


def _complete_preparation(
    request: LigandPreparationRequest,
    *,
    embedded: _Embedded,
    sdf: Path,
    pdbqt: Path,
    coordinate_check: bool,
) -> PreparedLigand:
    """Use the existing Meeko adapter and provenance/validation contracts."""
    input_digest = file_sha256(sdf)
    command = (
        sys.executable,
        _engine_script("mk_prepare_ligand.py"),
        "-i",
        str(sdf),
        "-o",
        str(pdbqt),
        "--add_index_map",
        "--charge_model",
        request.charge_model,
    )
    _run(command, pdbqt.parent / f"{request.compound_id}_prepare.log")
    if file_sha256(sdf) != input_digest:
        raise ValueError("source SDF changed during preparation")

    prepared_atoms = _parse_pdbqt(pdbqt)
    index_map = _index_map(pdbqt)
    mapping_list: list[AtomIdentityMapping] = []
    for atom in prepared_atoms:
        serial = int(atom["serial"])
        if serial in index_map:
            mapping_list.append(
                AtomIdentityMapping(
                    source_index=index_map[serial],
                    prepared_serial=serial,
                    name=str(atom["name"]),
                    element=str(atom["element"]),
                )
            )
        elif not _is_auxiliary(atom):
            raise ValueError(
                f"prepared atom {serial} has no INDEX MAP entry and is not auxiliary"
            )
    mapping = tuple(mapping_list)
    prepared_inchikey = _mol_to_inchikey(cast(Mol, getattr(embedded, "molecule")))
    prepared_charge = _formal_charge(cast(Mol, getattr(embedded, "molecule")))
    torsdof = _torsdof(pdbqt)
    decisions = {
        "prepared_inchikey": prepared_inchikey,
        "generated_stereo_centres": "; ".join(embedded.generated_stereo_centres),
        "unassigned_centres_before": str(embedded.unassigned_centres_before),
    }
    if coordinate_check:
        decisions["coordinate_policy"] = "retain_sdf_coordinates"
    else:
        decisions.update(
            seed=str(request.seed),
            mmff_variant="MMFF94s",
            mmff_max_iterations=str(request.mmff_max_iterations),
        )
    provenance = PreparationProvenance(
        tool="meeko",
        tool_version=_meeko_version(),
        command=tuple(command),
        input_sha256=input_digest,
        output_sha256=file_sha256(pdbqt),
        charge_model=request.charge_model,
        created_utc=datetime.now(timezone.utc).isoformat(),
        templates={"ligand_state": request.state.state_label},
        decisions=decisions,
    )
    checks = _validate(
        request=request,
        embedded=embedded,
        prepared_atoms=prepared_atoms,
        mapping=mapping,
        prepared_inchikey=prepared_inchikey,
        prepared_charge=prepared_charge,
        torsdof=torsdof,
    )
    if coordinate_check:
        checks += (
            _check_sdf_coordinates(
                cast(Mol, getattr(embedded, "molecule")), prepared_atoms, mapping
            ),
            _check_pdbqt_charge_sum(
                cast(Mol, getattr(embedded, "molecule")), prepared_atoms
            ),
        )
    record = PreparedLigand(
        compound_id=request.compound_id,
        state=request.state,
        prepared_inchikey=prepared_inchikey,
        prepared_charge=prepared_charge,
        pdbqt_path=str(pdbqt),
        pdbqt_sha256=file_sha256(pdbqt),
        atoms=len(prepared_atoms),
        heavy_atoms=sum(
            1
            for atom in prepared_atoms
            if atom["element"] != "H" and not _is_auxiliary(atom)
        ),
        torsdof=torsdof,
        mapping=mapping,
        provenance=provenance,
        checks=checks,
    )
    if not record.passed:
        failures = [
            check.check_id for check in checks if check.status is PreparationStatus.FAIL
        ]
        raise ValueError(f"ligand preparation failed checks: {failures}")
    return record


def _check_sdf_coordinates(
    source: Chem.Mol,
    prepared_atoms: tuple[_PdbqtAtom, ...],
    mapping: tuple[AtomIdentityMapping, ...],
) -> PreparationCheck:
    """Require mapped heavy atoms to retain SDF coordinates after PDBQT rounding."""
    source_xyz = source.GetConformer()
    by_serial = {int(atom["serial"]): atom for atom in prepared_atoms}
    source_heavy = {
        atom.GetIdx() for atom in source.GetAtoms() if atom.GetSymbol() != "H"
    }
    mapped_heavy: set[int] = set()
    consistent = True
    max_delta = 0.0
    for entry in mapping:
        if entry.source_index not in source_heavy:
            continue
        atom = by_serial.get(entry.prepared_serial)
        if atom is None or entry.source_index in mapped_heavy:
            consistent = False
            break
        mapped_heavy.add(entry.source_index)
        if entry.element != source.GetAtomWithIdx(entry.source_index).GetSymbol():
            consistent = False
            break
        position = cast(
            Callable[[int], _Point3D], getattr(source_xyz, "GetAtomPosition")
        )(entry.source_index)
        max_delta = max(
            max_delta,
            abs(float(atom["x"]) - position.x),
            abs(float(atom["y"]) - position.y),
            abs(float(atom["z"]) - position.z),
        )
    passed = (
        consistent and len(mapped_heavy) == len(source_heavy) and max_delta <= 0.0011
    )
    return PreparationCheck(
        check_id="L8_SDF_COORDINATES",
        status=PreparationStatus.PASS if passed else PreparationStatus.FAIL,
        detail=f"mapped heavy={len(mapped_heavy)}/{len(source_heavy)}; "
        f"max axis difference={max_delta:.6f} A (tolerance=0.0011 A)",
    )


def _check_pdbqt_charge_sum(
    source: Chem.Mol, prepared_atoms: tuple[_PdbqtAtom, ...]
) -> PreparationCheck:
    """Check numerical partial-charge conservation without conflating charge types."""
    charges = [float(atom["charge"]) for atom in prepared_atoms]
    total = sum(charges)
    formal_charge = _formal_charge(source)
    passed = (
        all(math.isfinite(charge) for charge in charges)
        and abs(total - formal_charge) <= 0.05
    )
    return PreparationCheck(
        check_id="L9_PDBQT_CHARGE_SUM",
        status=PreparationStatus.PASS if passed else PreparationStatus.FAIL,
        detail=f"PDBQT partial charge sum={total:.4f}; "
        f"SDF molecular formal charge={formal_charge}; tolerance=0.05 e",
    )


def _load_prepared_sdf(request: LigandPreparationRequest, path: Path) -> _Embedded:
    """Load one fully hydrogenated 3D species, without altering its graph/pose."""
    if not path.is_file():
        raise FileNotFoundError(path)
    molecule = _read_record(path.read_bytes(), None)
    if molecule.GetNumConformers() != 1 or not molecule.GetConformer().Is3D():
        raise ValueError("source SDF must contain one 3D conformer")
    for atom in molecule.GetAtoms():
        if atom.GetSymbol() != "H" and atom.GetNumImplicitHs() != 0:
            raise ValueError(
                "source SDF contains implicit hydrogens; supply explicit H atoms"
            )
    if not all(
        math.isfinite(float(value))
        for point in cast(
            Callable[[], Iterable[Iterable[float]]],
            getattr(molecule.GetConformer(), "GetPositions"),
        )()
        for value in point
    ):
        raise ValueError("source SDF contains nonfinite coordinates")
    declared = _mol_from_smiles(request.source_smiles)
    if declared is None:
        raise ValueError("invalid declared source SMILES")
    if _mol_to_smiles(_remove_hs(molecule), isomericSmiles=True) != _mol_to_smiles(
        declared, isomericSmiles=True
    ):
        raise ValueError("source SDF chemical state disagrees with declared SMILES")
    if _formal_charge(molecule) != request.state.formal_charge:
        raise ValueError("source SDF formal charge differs from declared state")
    if _mol_to_inchikey(molecule) != request.state.identity_inchikey:
        raise ValueError("source SDF InChIKey differs from declared state")
    return _Embedded(
        molecule=molecule, unassigned_centres_before=0, generated_stereo_centres=()
    )


def prepare_ligand(
    request: LigandPreparationRequest, *, workspace: str | Path
) -> PreparedLigand:
    """Prepare one ligand from SMILES by deterministic embedding and Meeko."""
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)
    embedded = _embed(request)
    sdf = work / f"{request.compound_id}.sdf"
    writer = _sdf_writer(str(sdf))
    writer.write(cast(Mol, getattr(embedded, "molecule")))
    writer.close()
    return _complete_preparation(
        request,
        embedded=embedded,
        sdf=sdf,
        pdbqt=work / f"{request.compound_id}.pdbqt",
        coordinate_check=False,
    )


def prepare_ligand_from_sdf(
    request: LigandPreparationRequest, *, source_sdf: str | Path, workspace: str | Path
) -> PreparedLigand:
    """Prepare a validated explicit-H SDF with its experimental coordinates intact.

    The declared SMILES must encode the *same chemical state* as the supplied SDF.
    No embedding, protonation, tautomer enumeration or MMFF relaxation occurs.
    """
    sdf = Path(source_sdf).resolve(strict=True)
    embedded = _load_prepared_sdf(request, sdf)
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)
    pdbqt = work / f"{request.compound_id}.pdbqt"
    if pdbqt.exists():
        raise FileExistsError(f"refusing to overwrite existing PDBQT: {pdbqt}")
    return _complete_preparation(
        request,
        embedded=embedded,
        sdf=sdf,
        pdbqt=pdbqt,
        coordinate_check=True,
    )


def _meeko_version() -> str:
    """Return the installed Meeko version."""
    import importlib.metadata

    return importlib.metadata.version("meeko")
