"""Effectful, provenance-bound AutoGrid 4.2.6 execution boundary."""

import hashlib
import math
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pyedel.docking.autogrid import (
    AutoGridGeometry,
    AutoGridPlan,
    pdbqt_atom_types,
    validate_autogrid_field,
    validate_autogrid_map,
)
from pyedel.docking.base import DockingInputArtifact
from pyedel.prep.provenance import file_sha256, write_manifest

__all__ = [
    "AutoGridError",
    "AutoGridFailureStage",
    "AutoGridResult",
    "generate_autogrid",
]


class AutoGridFailureStage(StrEnum):
    INPUT = "input_validation"
    EXECUTION = "engine_execution"
    OUTPUT = "output_validation"


class AutoGridError(RuntimeError):
    """Typed failure; the attempt directory and process logs remain inspectable."""

    def __init__(self, stage: AutoGridFailureStage, message: str) -> None:
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoGridResult:
    """Validated grid witness, bound to the exact staged inputs and outputs."""

    plan: AutoGridPlan
    artifacts: tuple[tuple[Path, str], ...]
    manifest: Path
    manifest_sha256: str

    def docking_inputs(self) -> tuple[DockingInputArtifact, ...]:
        """Project validated artifacts to the existing AutoDock4 direct roles.

        Recheck bytes before handoff. The caller must bind receptor identity to
        the validated source digest; this is not a receptor qualification gate.
        """
        try:
            for path, digest in (
                *self.artifacts,
                (self.manifest, self.manifest_sha256),
            ):
                if not path.is_file() or file_sha256(path) != digest:
                    raise AutoGridError(
                        AutoGridFailureStage.OUTPUT, f"Grid artifact changed: {path}"
                    )
        except OSError as exc:
            raise AutoGridError(AutoGridFailureStage.OUTPUT, str(exc)) from exc
        return (
            *(
                (DockingInputArtifact(role="ligand", path=self.plan.ligand),)
                if any(path == self.plan.ligand for path, _ in self.artifacts)
                else ()
            ),
            DockingInputArtifact(role="grid_field", path=self.plan.field),
            *(
                DockingInputArtifact(role=role, path=path)
                for role, path in self.plan.maps
            ),
        )


def _verified_input(path: Path, expected_sha256: str) -> bytes:
    if not path.is_absolute() or path.suffix.casefold() != ".pdbqt":
        raise ValueError("An absolute prepared PDBQT path is required.")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError(f"Prepared input hash mismatch: {path}.")
    return data


def _run_process(
    argv: tuple[str, ...], directory: Path, stem: str, timeout_seconds: float
) -> tuple[int, Path, Path]:
    stdout = directory / f"{stem}.stdout.txt"
    stderr = directory / f"{stem}.stderr.txt"
    with stdout.open("xb") as out, stderr.open("xb") as err:
        process = subprocess.run(
            argv,
            cwd=directory,
            stdout=out,
            stderr=err,
            timeout=timeout_seconds,
            check=False,
            shell=False,
        )
    return process.returncode, stdout, stderr


def generate_autogrid(
    *,
    receptor: Path,
    receptor_sha256: str,
    ligand: Path | None = None,
    ligand_sha256: str | None = None,
    reusable_ligand_types: tuple[str, ...] = (),
    executable: Path,
    executable_sha256: str,
    directory: Path,
    geometry: AutoGridGeometry,
    timeout_seconds: float,
) -> AutoGridResult:
    """Generate and validate one rigid AD4 grid in a new directory.

    No implicit cache, overwrite, preparation, docking, or parameter-library
    substitution. The expected executable digest binds the built-in parameters.
    The default AD4 smooth and dielectric settings are explicit in the GPF.
    """
    stage = AutoGridFailureStage.INPUT
    started = datetime.now(UTC)
    try:
        if (
            not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
            or isinstance(timeout_seconds, bool)
        ):
            raise ValueError("A finite positive timeout is required.")
        if not executable.is_absolute() or file_sha256(executable) != executable_sha256:
            raise ValueError("AutoGrid executable path or digest mismatch.")
        receptor_bytes = _verified_input(receptor, receptor_sha256)
        if reusable_ligand_types:
            if ligand is not None or ligand_sha256 is not None:
                raise ValueError(
                    "Reusable type coverage and exact ligand are mutually exclusive."
                )
            ligand_bytes = None
            ligand_types = reusable_ligand_types
        else:
            if ligand is None or ligand_sha256 is None:
                raise ValueError(
                    "An exact ligand or reusable type coverage is required."
                )
            ligand_bytes = _verified_input(ligand, ligand_sha256)
            ligand_types = pdbqt_atom_types(ligand_bytes.decode("ascii"), rigid=False)
        plan = AutoGridPlan(
            directory=directory,
            geometry=geometry,
            receptor_types=pdbqt_atom_types(receptor_bytes.decode("ascii"), rigid=True),
            ligand_types=ligand_types,
        )
        # Validate all planned inputs before creating a fresh attempt directory.
        directory.mkdir(exist_ok=False)
        plan.receptor.write_bytes(receptor_bytes)
        if ligand_bytes is not None:
            plan.ligand.write_bytes(ligand_bytes)
        plan.gpf.write_text(plan.gpf_text, encoding="ascii")
        gpf_digest = file_sha256(plan.gpf)
        stage = AutoGridFailureStage.EXECUTION
        version_argv = (str(executable), "--version")
        code, version_out, version_err = _run_process(
            version_argv, directory, "version", timeout_seconds
        )
        version_text = (
            version_out.read_text(errors="replace")
            + "\n"
            + version_err.read_text(errors="replace")
        )
        versions = set(re.findall(r"\bAutoGrid\s+(\d+\.\d+\.\d+)\b", version_text))
        if code != 0 or versions != {"4.2.6"}:
            raise ValueError("AutoGrid 4.2.6 version probe failed.")
        argv = (
            str(executable),
            "-p",
            plan.native_reference(plan.gpf),
            "-l",
            plan.native_reference(plan.glg),
        )
        code, stdout, stderr = _run_process(
            argv, directory, "autogrid", timeout_seconds
        )
        if code != 0:
            raise ValueError(f"AutoGrid exited with code {code}.")
        stage = AutoGridFailureStage.OUTPUT
        if file_sha256(executable) != executable_sha256:
            raise ValueError("AutoGrid executable changed during execution.")
        for path, expected in (
            (plan.receptor, receptor_sha256),
            *(((plan.ligand, ligand_sha256),) if ligand_bytes is not None else ()),
            (plan.gpf, gpf_digest),
        ):
            if file_sha256(path) != expected:
                raise ValueError(
                    f"Staged input changed during AutoGrid execution: {path}."
                )
        log = plan.glg.read_text(encoding="ascii", errors="replace")
        if not re.search(
            r"(?m)^\s*(?:[^\n]*[/\\])?autogrid(?:4)?\s*:\s*Successful Completion\.\s*$",
            log,
            re.IGNORECASE,
        ):
            raise ValueError(
                "AutoGrid GLG lacks the native successful completion marker."
            )
        if re.search(r"(?im)^\s*(?:[^\n]*:\s*)?(?:fatal\s+error|error)\s*:", log):
            raise ValueError("AutoGrid GLG reports an error.")
        validate_autogrid_field(plan)
        for _, path in plan.maps:
            validate_autogrid_map(path, plan)
        artifacts = tuple(
            (path, file_sha256(path))
            for path in (
                plan.receptor,
                *((plan.ligand,) if ligand_bytes is not None else ()),
                plan.gpf,
                *plan.output_paths,
                version_out,
                version_err,
                stdout,
                stderr,
            )
        )
        manifest = directory / "autogrid_manifest.json"
        manifest_sha256 = write_manifest(
            manifest,
            {
                "schema_version": 2 if reusable_ligand_types else 1,
                "engine": "AutoGrid",
                "version": "4.2.6",
                "executable": str(executable),
                "executable_sha256": executable_sha256,
                "parameter_library": "compiled_default_ad4",
                "receptor_source": str(receptor),
                "receptor_sha256": receptor_sha256,
                "ligand_source": str(ligand) if ligand is not None else None,
                "ligand_sha256": ligand_sha256,
                "receptor_types": plan.receptor_types,
                "ligand_types": plan.ligand_types,
                "center": geometry.center,
                "npts": geometry.npts,
                "spacing": geometry.spacing,
                "sample_count_per_map": geometry.sample_count,
                "size": geometry.size,
                "smooth": 0.5,
                "dielectric": -0.1465,
                "version_argv": version_argv,
                "argv": argv,
                "cwd": str(directory),
                "started_at": started.isoformat(),
                "finished_at": datetime.now(UTC).isoformat(),
                "timeout_seconds": timeout_seconds,
                "exit_code": code,
                "map_roles": {role: path.name for role, path in plan.maps},
                "artifacts": {path.name: digest for path, digest in artifacts},
            },
        )
        return AutoGridResult(
            plan=plan,
            artifacts=artifacts,
            manifest=manifest,
            manifest_sha256=manifest_sha256,
        )
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        raise AutoGridError(stage, str(exc)) from exc
