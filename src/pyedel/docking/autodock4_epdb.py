"""Rigid-receptor AutoDock4 single-point energy evaluation."""

import json
import math
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from pyedel.config import RuntimeConfig
from pyedel.prep.provenance import file_sha256

from ._autodock4_terms import (
    AUTODOCK4_ELECTROSTATIC_TERM,
    AUTODOCK4_FINAL_INTERNAL_TERM,
    AUTODOCK4_TORSIONAL_FREE_ENERGY_TERM,
    AUTODOCK4_VDW_HBOND_DESOLV_TERM,
)
from .autogrid import pdbqt_atom_types, validate_autogrid_field, validate_autogrid_map
from .autogrid_execution import AutoGridError, AutoGridResult
from .executions import DockingEngineIdentity, InputArtifactDigest, OutputArtifactDigest
from .fixed_pose_scoring import (
    FixedPoseScoringFailure,
    FixedPoseScoringOutcome,
    FixedPoseScoringRequest,
    FixedPoseScoringSuccess,
)
from .poses import CoordinateFrameIdentity
from .results import DockingScore

_LABELS = {
    "VHD": "vdW + Hbond + desolv Energy",
    "ELC": "Electrostatic Energy",
    "TOR": "Torsional Free Energy",
    "INT": "Final Total Internal Energy",
    "inter": "Final Intermolecular Energy",
    "epdb_zero_unbound_reference_binding": "Estimated Free Energy of Binding",
    "epdb_zero_unbound_reference_unbound": "Unbound System's Energy",
}
_TERMS = (
    ("VHD", AUTODOCK4_VDW_HBOND_DESOLV_TERM),
    ("ELC", AUTODOCK4_ELECTROSTATIC_TERM),
    ("TOR", AUTODOCK4_TORSIONAL_FREE_ENERGY_TERM),
    ("INT", AUTODOCK4_FINAL_INTERNAL_TERM),
)
_TOPOLOGY = {"ROOT", "ENDROOT", "BRANCH", "ENDBRANCH", "TORSDOF"}


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4EpdbParameters:
    grid: AutoGridResult
    coordinate_frame: CoordinateFrameIdentity
    atom_map: tuple[tuple[int, int], ...]
    about: tuple[float, float, float]
    seeds: tuple[int, int]


def _parse_energies(text: str) -> dict[str, float]:
    lines = [line for line in text.splitlines() if line.startswith("epdb: USER")]
    values: dict[str, float] = {}
    for key, label in _LABELS.items():
        hits = [line for line in lines if label in line]
        if len(hits) != 1:
            raise ValueError(f"Expected one epdb field: {label}")
        token = hits[0].split("=", 1)[1].split()[0]
        value = float(token)
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite epdb field: {label}")
        values[key] = value
    if abs(values["VHD"] + values["ELC"] - values["inter"]) > 0.05:
        raise ValueError("Inconsistent intermolecular energy")
    if values["epdb_zero_unbound_reference_unbound"] != 0:
        raise ValueError("Unexpected epdb unbound reference")
    return values


def _atoms(lines: list[str]) -> list[str]:
    return [line for line in lines if line.startswith(("ATOM  ", "HETATM"))]


def _xyz(line: str) -> tuple[float, float, float]:
    return float(line[30:38]), float(line[38:46]), float(line[46:54])


def _native_pose(text: str, producer: str, selector: int) -> list[str]:
    name = producer.lower()
    if name not in {"autodock4", "vina"}:
        raise ValueError("Unsupported native pose producer")
    if name == "autodock4":
        text = "\n".join(
            line[8:] for line in text.splitlines() if line.startswith("DOCKED: ")
        )
    matches: list[list[str]] = []
    for match in re.finditer(r"(?ms)^MODEL\s+(\d+)[^\n]*\n(.*?)^ENDMDL\b", text):
        identifier = int(match[1])
        if name == "autodock4":
            run = re.search(r"(?m)^USER\s+Run\s*=\s*(\d+)", match[2])
            if run is None:
                raise ValueError("Missing AutoDock4 run number")
            identifier = int(run[1])
        if identifier == selector:
            matches.append(match[2].splitlines())
    if len(matches) != 1:
        raise ValueError("Native pose selector is missing or ambiguous")
    return matches[0]


def _stage_pose(
    request: FixedPoseScoringRequest, parameters: AutoDock4EpdbParameters
) -> str:
    template = request.prepared_ligand.read_text().splitlines()
    posed = _native_pose(
        request.source_artifact.read_text(),
        request.producer.name,
        request.source_selector,
    )
    if any(line.startswith(("BEGIN_RES", "END_RES")) for line in posed + template):
        raise ValueError("Flexible receptor records are unsupported")

    def tree(lines: list[str]) -> list[list[str]]:
        return [
            line.split()
            for line in lines
            if line.split() and line.split()[0] in _TOPOLOGY
        ]

    if (
        tree(template) != tree(posed)
        or sum(line.strip() == "ROOT" for line in template) != 1
    ):
        raise ValueError("Native torsion tree differs from the prepared ligand")
    original, native = _atoms(template), _atoms(posed)

    def identity(line: str) -> tuple[str, float, list[str]]:
        return (line[:30], float(line[70:76]), line[77:].split())

    if not original or list(map(identity, original)) != list(map(identity, native)):
        raise ValueError(
            "Native atom order or chemistry differs from the prepared ligand"
        )
    coordinates = {int(line[6:11]): _xyz(line) for line in native}
    mapping = dict(parameters.atom_map)
    geometry = request.pose.geometry
    actual = {
        atom.local_atom_index: (atom.x, atom.y, atom.z) for atom in geometry.atoms
    }
    if (
        len(coordinates) != len(native)
        or len(mapping) != len(parameters.atom_map)
        or len(set(mapping.values())) != len(mapping)
        or geometry.coordinate_frame != parameters.coordinate_frame
        or set(mapping.values()) != actual.keys()
        or not mapping.keys() <= coordinates.keys()
        or any(
            coordinates[serial] != actual[index] for serial, index in mapping.items()
        )
    ):
        raise ValueError("Native pose geometry or frame differs from the request")
    box = parameters.grid.plan.geometry
    if any(
        not abs(value - center) < points * box.spacing / 2
        for xyz in coordinates.values()
        for value, center, points in zip(xyz, box.center, box.npts, strict=True)
    ):
        raise ValueError("Native atom outside the validated grid")
    xyz_fields = iter(line[30:54] for line in native)
    return (
        "\n".join(
            line[:30] + next(xyz_fields) + line[54:]
            if line.startswith(("ATOM  ", "HETATM"))
            else line
            for line in template
        )
        + "\n"
    )


def _verify_logged_atoms(text: str, pose: str) -> None:
    section = text.split("Intermolecular Energy Analysis")
    if len(section) != 2:
        raise ValueError("Missing or duplicate native atom table")
    lines = (
        section[1].split("Total Intermolecular Interaction Energy", 1)[0].splitlines()
    )
    logged = [
        line.split() for line in lines if re.match(r"^\s+\d+\s+\S+\s+[+-]?\d+\.", line)
    ]
    for row, atom in zip(logged, _atoms(pose.splitlines()), strict=True):
        if (
            len(row) != 10
            or int(row[0]) != int(atom[6:11])
            or row[1] != atom[77:].strip()
            or float(row[6]) != float(atom[70:76])
            or tuple(map(float, row[7:])) != _xyz(atom)
        ):
            raise ValueError("Native logged coordinates or atom chemistry changed")


@lru_cache(maxsize=4)
def _validate_grid_contents(grid: AutoGridResult) -> None:
    """Validate numeric maps once for the same verified artifact digests."""
    validate_autogrid_field(grid.plan)
    for _, map_path in grid.plan.maps:
        validate_autogrid_map(map_path, grid.plan)


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4EpdbAdapter:
    executable: Path
    executable_sha256: str
    engine: DockingEngineIdentity

    def evaluate(
        self,
        *,
        evaluation_id: str,
        request: FixedPoseScoringRequest,
        parameters: AutoDock4EpdbParameters,
        runtime: RuntimeConfig,
    ) -> FixedPoseScoringOutcome:
        directory = None
        stage = "input_validation"
        started = datetime.now(UTC)
        try:
            if (
                not self.executable.is_absolute()
                or not evaluation_id
                or request.source_selector < 1
            ):
                raise ValueError("Invalid executable, evaluation ID or pose selector")
            if len(parameters.about) != 3 or not all(
                map(math.isfinite, parameters.about)
            ):
                raise ValueError("Invalid ligand center")
            if len(parameters.seeds) != 2 or any(
                type(seed) is not int or seed <= 0 for seed in parameters.seeds
            ):
                raise ValueError("Invalid AutoDock4 seeds")
            grid = parameters.grid
            artifacts = grid.docking_inputs()
            manifest = json.loads(grid.manifest.read_text())
            if manifest["artifacts"] != {
                path.name: digest for path, digest in grid.artifacts
            }:
                raise ValueError("Grid witness does not cover the manifest artifacts")
            _validate_grid_contents(grid)
            reusable = manifest["schema_version"] == 2
            if manifest["receptor_sha256"] != request.receptor_sha256:
                raise ValueError("Grid receptor digest differs")
            requested_types = pdbqt_atom_types(
                request.prepared_ligand.read_text(encoding="ascii"), rigid=False
            )
            if reusable:
                if (
                    manifest["ligand_sha256"] is not None
                    or tuple(manifest["ligand_types"]) != grid.plan.ligand_types
                    or not set(requested_types).issubset(grid.plan.ligand_types)
                ):
                    raise ValueError("Reusable grid does not cover exact ligand types")
            elif (
                manifest["schema_version"] != 1
                or manifest["ligand_sha256"] != request.ligand_sha256
            ):
                raise ValueError(
                    "Grid is not bound to the requested ligand and receptor"
                )
            sources = (
                ("source_pose", request.source_artifact, request.source_sha256),
                ("prepared_ligand", request.prepared_ligand, request.ligand_sha256),
                (
                    "prepared_receptor",
                    request.prepared_receptor,
                    request.receptor_sha256,
                ),
                ("executable", self.executable, self.executable_sha256),
                ("grid_manifest", grid.manifest, grid.manifest_sha256),
            )
            if any(file_sha256(path) != digest for _, path, digest in sources):
                raise ValueError("A frozen input digest differs")
            pose = _stage_pose(request, parameters)
            stage = "staging"
            directory = Path(
                tempfile.mkdtemp(prefix="epdb-", dir=runtime.paths.work_root)
            )
            grid_digests = dict(grid.artifacts)
            inputs = [
                InputArtifactDigest(role=role, sha256=digest)
                for role, _, digest in sources
            ]
            dpf = [
                "autodock_parameter_version 4.2",
                "outlev 1",
                "intelec",
                "seed " + " ".join(map(str, parameters.seeds)),
                "ligand_types " + " ".join(grid.plan.ligand_types),
            ]
            for artifact in artifacts:
                if artifact.role == "ligand":
                    if file_sha256(artifact.path) != request.ligand_sha256:
                        raise ValueError("Grid ligand bytes differ")
                    continue
                path = artifact.path
                target = directory / path.name
                if target.exists() or not re.fullmatch(r"[A-Za-z0-9_.-]+", path.name):
                    raise ValueError("Unsafe or duplicate grid basename")
                if reusable:
                    target.symlink_to(path)
                else:
                    shutil.copyfile(path, target)
                digest = grid_digests[path]
                if file_sha256(target) != digest:
                    raise ValueError("Staged map digest differs")
                role = artifact.role
                keyword = {
                    "grid_field": "fld",
                    "electrostatic_map": "elecmap",
                    "desolvation_map": "desolvmap",
                }.get(role)
                if keyword is None and role.startswith("affinity_map:"):
                    keyword = "map"
                if keyword is None:
                    raise ValueError("Unexpected grid input role")
                dpf.append(f"{keyword} {path.name}")
                inputs.append(InputArtifactDigest(role=role, sha256=digest))
            dpf.extend(
                [
                    "move pose.pdbqt",
                    "about " + " ".join(map(str, parameters.about)),
                    "unbound_model bound",
                    "epdb",
                ]
            )
            (directory / "score.dpf").write_text("\n".join(dpf) + "\n")
            (directory / "pose.pdbqt").write_text(pose)
            staged = {path: file_sha256(path) for path in directory.iterdir()}
            inputs.extend(
                InputArtifactDigest(role=role, sha256=staged[directory / name])
                for role, name in (
                    ("epdb_dpf", "score.dpf"),
                    ("epdb_pose", "pose.pdbqt"),
                )
            )
            stage = "engine_execution"
            with (
                (directory / "stdout.txt").open("wb") as out,
                (directory / "stderr.txt").open("wb") as err,
            ):
                process = subprocess.run(
                    [str(self.executable), "-p", "score.dpf", "-l", "score.dlg"],
                    cwd=directory,
                    stdout=out,
                    stderr=err,
                    timeout=runtime.execution.timeout_seconds,
                    check=False,
                )
            stage = "output_validation"
            text = (directory / "score.dlg").read_text()
            if (
                process.returncode
                or (directory / "stderr.txt").read_bytes().strip()
                or text.count("Successful Completion") != 1
                or re.search(r"\b(?:WARNING|ERROR):", text)
            ):
                raise ValueError("Native epdb completion or diagnostics failed")
            grid.docking_inputs()
            if any(file_sha256(path) != digest for _, path, digest in sources) or any(
                file_sha256(path) != digest for path, digest in staged.items()
            ):
                raise ValueError("Input changed during epdb")
            _verify_logged_atoms(text, pose)
            energies = _parse_energies(text)
            return FixedPoseScoringSuccess(
                evaluation_id=evaluation_id,
                request=request,
                scorer=self.engine,
                scoring_method="autodock4_epdb",
                executable_sha256=self.executable_sha256,
                scores=tuple(
                    DockingScore(term=term, value=energies[key]) for key, term in _TERMS
                ),
                diagnostics=tuple(
                    (key, value)
                    for key, value in energies.items()
                    if key.startswith("epdb_")
                ),
                inputs=tuple(inputs),
                outputs=tuple(
                    OutputArtifactDigest(
                        role=name, sha256=file_sha256(directory / name)
                    )
                    for name in ("score.dlg", "stdout.txt", "stderr.txt")
                ),
                directory=directory,
                started_at=started,
                finished_at=datetime.now(UTC),
            )
        except (
            AutoGridError,
            OSError,
            ValueError,
            KeyError,
            IndexError,
            subprocess.SubprocessError,
        ) as exc:
            return FixedPoseScoringFailure(
                evaluation_id=evaluation_id,
                request=request,
                stage=stage,
                diagnostic=str(exc),
                directory=directory,
            )
