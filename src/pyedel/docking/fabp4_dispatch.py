"""Dispatch the frozen FABP4 workload through the native package adapters."""

import argparse
import csv
import fcntl
import json
import os
import resource
import subprocess
import shutil
import time
from collections import defaultdict
from collections.abc import Iterable
from contextlib import nullcontext
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import asdict
from pathlib import Path
from threading import Semaphore
from typing import NamedTuple, cast

from rdkit import Chem

from pyedel.config import ExecutionPolicy, ResourceBudget, RuntimeConfig, RuntimePaths
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.autodock4_epdb import AutoDock4EpdbAdapter, AutoDock4EpdbParameters
from pyedel.docking.autogrid import AutoGridGeometry, AutoGridPlan
from pyedel.docking.autogrid_execution import AutoGridResult, generate_autogrid
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingEngineIdentity,
    DockingExecutionSuccess,
    InputArtifactDigest,
)
from pyedel.docking.fixed_pose_scoring import (
    FixedPoseScoringRequest,
    FixedPoseScoringSuccess,
)
from pyedel.docking.poses import CoordinateFrameIdentity
from pyedel.docking.vina import VinaAdapter, VinaParameters
from pyedel.docking.vina_gpu import BoundedVinaGpu
from pyedel.docking.vina_pdbqt import parse_vina_pdbqt
from pyedel.docking.vina_results import (
    VinaCompoundAtomReference,
    VinaLigandAtomMap,
    VinaPdbqtResultLoader,
    VinaResultAssemblyContext,
    VinaResultContextResolution,
    assemble_vina_result,
)
from pyedel.prep.provenance import file_sha256
from pyedel.run_manifest_io import load_run_manifest, write_run_manifest
from pyedel.runs import RunIdentity, RunManifest
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


class Job(NamedTuple):
    origin: str
    parent: str
    ligand_id: str
    receptor: Path
    ligand: Path
    receptor_digest: str
    ligand_digest: str
    contexts: tuple[str, ...]


def _json(path: Path) -> object:
    return json.loads(path.read_text())


def _table(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _sync_directory(path: Path) -> None:
    fd = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(
    path: Path,
    value: object,
    *,
    artifacts: Iterable[Path] = (),
    root: Path | None = None,
) -> None:
    directories: set[Path] = set()
    if root is not None:
        for artifact in artifacts:
            if not artifact.is_relative_to(root):
                continue  # Frozen external inputs are already persisted.
            with artifact.open("rb") as stream:
                os.fsync(stream.fileno())
            directories.update(
                parent for parent in artifact.parents if parent.is_relative_to(root)
            )
    for directory in sorted(directories, key=lambda p: -len(p.parts)):
        _sync_directory(directory)

    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        stream.write(json.dumps(value, default=str, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)
    _sync_directory(path.parent)
    if root is not None:
        for directory in path.parent.parents:
            if directory.is_relative_to(root) or directory == root.parent:
                _sync_directory(directory)


def _check(path: Path, digest: str) -> None:
    if file_sha256(path) != digest:
        raise ValueError(f"Frozen digest mismatch: {path}")


def _jobs(path: Path, matrix: Path, folds: Path) -> list[Job]:
    eligible: dict[str, set[str]] = defaultdict(set)
    for row in _table(matrix):
        if row["status"] == "ELIGIBLE":
            eligible[row["origin"]].add(row["context"])
    outer_groups = {
        row["working_compound_id"]: row["outer_test_fold"] for row in _table(folds)
    }
    result: list[Job] = []
    seen: set[tuple[str, str]] = set()
    for row in _table(path):
        origin, parent, ligand_id = row["origin"], row["parent_id"], row["structure_id"]
        allowed = tuple(
            sorted(
                c
                for c in eligible[origin]
                if "::" not in c or c.partition("::")[0] != outer_groups[parent]
            )
        )
        if not allowed or set(row["allowed_contexts"].split(";")) != set(allowed):
            raise ValueError(f"T8 authorization mismatch for {origin}, {ligand_id}")
        if (origin, ligand_id) in seen:
            raise ValueError("Duplicate receptor–ligand job")
        seen.add((origin, ligand_id))
        result.append(
            Job(
                origin,
                parent,
                ligand_id,
                Path(row["receptor_path"]),
                Path(row["ligand_path"]),
                row["receptor_sha256"],
                row["ligand_sha256"],
                allowed,
            )
        )
    return result


def _state(origin: str, receptor_num: int) -> ReceptorStateIdentity:
    pdb, auth, label = origin.split(":")
    target = TargetIdentity(
        target_id="FABP4_P15090_000001",
        canonical_name="FABP4",
        protein_name="Fatty acid-binding protein 4",
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt", value="P15090"
        ),
    )
    return ReceptorStateIdentity(
        receptor_state_id=f"RSTATE_{receptor_num:06d}",
        construct=ConstructIdentity(
            construct_id=f"CONSTRUCT_{receptor_num:06d}",
            target=target,
            extent=ConstructExtent.UNKNOWN,
            variant_state=ConstructVariantState.UNKNOWN,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(namespace="PDB", value=pdb),
            chains=(StructureChainReference(label_asym_id=label, auth_asym_id=auth),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _grid(
    directory: Path,
    geometry: AutoGridGeometry,
    job: Job,
    types: tuple[str, ...],
    exe: Path,
    digest: str,
    timeout: float,
) -> AutoGridResult:
    receipt = directory / "verified.json"
    if receipt.is_file():
        manifest = directory / "autogrid_manifest.json"
        manifest_sha = cast(str, _json(receipt))
        _check(manifest, manifest_sha)
        record = cast(dict[str, object], _json(manifest))
        if (
            record["receptor_sha256"] != job.receptor_digest
            or record["executable_sha256"] != digest
        ):
            raise ValueError("Grid resume identity differs")
        if (
            record["center"] != list(geometry.center)
            or record["npts"] != list(geometry.npts)
            or record["spacing"] != geometry.spacing
            or record["ligand_types"] != list(types)
        ):
            raise ValueError("Grid resume geometry or coverage differs")
        plan = AutoGridPlan(
            directory=directory,
            geometry=geometry,
            ligand_types=types,
            receptor_types=tuple(cast(list[str], record["receptor_types"])),
        )
        artifacts = cast(dict[str, str], record["artifacts"])
        if any(Path(n).name != n for n in artifacts):
            raise ValueError("Unsafe grid artifact path")
        grid = AutoGridResult(
            plan=plan,
            manifest=manifest,
            manifest_sha256=manifest_sha,
            artifacts=tuple((directory / n, h) for n, h in artifacts.items()),
        )
        grid.docking_inputs()
        return grid
    if directory.exists():
        directory.rename(
            directory.with_name(f"{directory.name}-interrupted-{time.time_ns()}")
        )
    grid = generate_autogrid(
        receptor=job.receptor,
        receptor_sha256=job.receptor_digest,
        reusable_ligand_types=types,
        directory=directory,
        geometry=geometry,
        executable=exe,
        executable_sha256=digest,
        timeout_seconds=timeout,
    )
    _write(
        receipt,
        grid.manifest_sha256,
        artifacts=(grid.manifest, *(path for path, _ in grid.artifacts)),
        root=directory.parent.parent,
    )
    return grid


def _vina(
    job: Job,
    box: AutoGridGeometry,
    params: dict[str, object],
    mapping: VinaLigandAtomMap,
    engine: Path,
    engine_sha: str,
    runtime: RuntimeConfig,
    identity: str,
    authorization_sha: str,
    job_num: int,
    receptor_num: int,
    checkpoint: Path,
) -> FixedPoseScoringRequest:
    _check(engine, engine_sha)
    frame = CoordinateFrameIdentity(
        frame_id=f"CFRAME_{receptor_num:06d}", description=job.origin
    )
    request = DockingExecutionRequest(
        compound=CompoundIdentity(compound_id=job.parent, preferred_name=job.parent),
        receptor_state=_state(job.origin, receptor_num),
        inputs=(
            DockingInputArtifact(role="receptor", path=job.receptor),
            DockingInputArtifact(role="ligand", path=job.ligand),
        ),
    )

    def resolver(
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parsed_output: object,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> VinaResultContextResolution:
        from pyedel.docking.vina_pdbqt import VinaPdbqtOutput

        if not isinstance(parsed_output, VinaPdbqtOutput):
            raise ValueError("Vina output not parsed")
        return VinaResultContextResolution(
            context=VinaResultAssemblyContext(
                result_id=f"DRESULT_{job_num:06d}",
                pose_ids=tuple(
                    f"POSE_{job_num * 10 + i + 1:06d}"
                    for i in range(len(parsed_output.poses))
                ),
                coordinate_frame=frame,
                ligand_atom_map=mapping,
            ),
            associated_artifacts=(
                AssociatedArtifactDigest(
                    role="t8_authorization", sha256=authorization_sha
                ),
            ),
        )

    adapter = VinaAdapter(
        executable=engine,
        version="1.2.7",
        result_loader=VinaPdbqtResultLoader(context_resolver=resolver),
    )
    options = VinaParameters(
        center=box.center,
        size=box.size,
        cpu=cast(int, params["cpu"]),
        seed=cast(int, params["seed"]),
        exhaustiveness=cast(int, params["exhaustiveness"]),
        num_modes=cast(int, params["num_modes"]),
        energy_range=cast(float, params["energy_range"]),
        min_rmsd=cast(float, params["min_rmsd"]),
    )
    plan = adapter.plan(
        execution_id=identity, request=request, parameters=options, runtime=runtime
    )
    run = RunIdentity(run_id=f"RUN_{job_num:06d}")
    output_path = plan.output_path
    if checkpoint.exists():
        saved = cast(dict[str, str], _json(checkpoint))
        if saved["config"] != authorization_sha:
            raise ValueError("Vina checkpoint configuration differs")
        manifest = Path(saved["manifest"])
        output_path = Path(saved["output"])
        _check(manifest, saved["manifest_sha256"])
        _check(output_path, saved["output_sha256"])
        persisted = load_run_manifest(manifest)
        if persisted.run != run:
            raise ValueError("Vina checkpoint run differs")
        (result,) = persisted.executions
    else:
        (runtime.paths.work_root / "vina.conf").write_text(
            "".join(
                f"{flag[2:]} = {value}\n"
                for flag, value in zip(plan.argv[1::2], plan.argv[2::2], strict=True)
            )
        )
        result = adapter.execute(
            execution_id=identity, request=request, parameters=options, runtime=runtime
        )
        _write(runtime.paths.work_root / "vina-outcome.json", asdict(result))
        _check(engine, engine_sha)
        if isinstance(result, DockingExecutionSuccess):
            manifest = runtime.paths.work_root / "vina-manifest.json"
            write_run_manifest(manifest, RunManifest(run=run, executions=(result,)))
            _write(
                checkpoint,
                dict(
                    config=authorization_sha,
                    manifest=str(manifest),
                    manifest_sha256=file_sha256(manifest),
                    output=str(output_path),
                    output_sha256=file_sha256(output_path),
                ),
            )
    if (
        not isinstance(result, DockingExecutionSuccess)
        or result.execution_id != identity
    ):
        raise ValueError("Vina execution failed or checkpoint is inconsistent")
    (top,) = (p for p in result.result.pose_results if p.rank == 1)
    fixed = FixedPoseScoringRequest(
        pose=top.pose,
        source_execution_id=identity,
        source_result_id=result.result.result_id,
        source_artifact=output_path,
        source_sha256=file_sha256(output_path),
        source_selector=1,
        producer=DockingEngineIdentity(name="Vina", version="1.2.7"),
        prepared_receptor=job.receptor,
        receptor_sha256=job.receptor_digest,
        prepared_ligand=job.ligand,
        ligand_sha256=job.ligand_digest,
    )
    return fixed


def _gpu_fixed(
    engine: BoundedVinaGpu,
    job: Job,
    box: AutoGridGeometry,
    mapping: VinaLigandAtomMap,
    job_num: int,
    receptor_num: int,
    output: Path,
) -> FixedPoseScoringRequest:
    parsed = engine.readback(job.receptor, job.ligand, box, output)
    compound = CompoundIdentity(compound_id=job.parent, preferred_name=job.parent)
    frame = CoordinateFrameIdentity(
        frame_id=f"CFRAME_{receptor_num:06d}", description=job.origin
    )
    result = assemble_vina_result(
        parsed_output=parsed,
        request=DockingExecutionRequest(
            compound=compound,
            receptor_state=_state(job.origin, receptor_num),
            inputs=(
                DockingInputArtifact(role="receptor", path=job.receptor),
                DockingInputArtifact(role="ligand", path=job.ligand),
            ),
        ),
        context=VinaResultAssemblyContext(
            result_id=f"DRESULT_{job_num:06d}",
            pose_ids=tuple(
                f"POSE_{job_num * 10 + i + 1:06d}" for i in range(len(parsed.poses))
            ),
            coordinate_frame=frame,
            ligand_atom_map=mapping,
        ),
    )
    (top,) = (pose for pose in result.pose_results if pose.rank == 1)
    return FixedPoseScoringRequest(
        pose=top.pose,
        source_execution_id=f"DEXEC_{job_num:06d}",
        source_result_id=result.result_id,
        source_artifact=output,
        source_sha256=file_sha256(output),
        source_selector=1,
        producer=DockingEngineIdentity(name="Vina", version="GPU 2.1"),
        prepared_ligand=job.ligand,
        ligand_sha256=job.ligand_digest,
        prepared_receptor=job.receptor,
        receptor_sha256=job.receptor_digest,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--prior-config", type=Path)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    config_path = Path(args.config).resolve()
    _check(config_path, cast(str, args.config_sha256))
    record = cast(dict[str, object], _json(config_path))
    work = Path(args.work).resolve()
    g0_record = cast(dict[str, object] | None, record.get("g0"))
    gpu: BoundedVinaGpu | None = None
    imports: dict[str, str] = {}
    gpu_slot = Semaphore(1)
    epdb_slots = Semaphore(2)
    if g0_record is not None:
        if args.prior_config is not None:
            raise ValueError("G0 cannot reuse CPU configuration receipts")
        if resource.getrlimit(resource.RLIMIT_STACK)[0] != 8192 * 1024:
            raise ValueError("G0 requires an 8192 KiB stack limit")
        gpu = BoundedVinaGpu(
            executable=Path(cast(str, g0_record["executable"])),
            executable_sha256=cast(str, g0_record["executable_sha256"]),
            cache=Path(cast(str, g0_record["cache"])),
            kernels=tuple(cast(dict[str, str], g0_record["kernels"]).items()),
        )
        gpu.verify_engine()
        imports = cast(dict[str, str], g0_record["search_imports"])
    work.mkdir(parents=True, exist_ok=True)
    inputs = cast(dict[str, str], record["inputs"])
    for path, digest in inputs.items():
        _check(Path(path), digest)
    jobs = _jobs(
        Path(cast(str, record["jobs_path"])),
        Path(cast(str, record["t8_matrix"])),
        Path(cast(str, record["outer_folds"])),
    )
    if len(jobs) != record["job_count"]:
        raise ValueError("Frozen job count differs")
    engines = cast(dict[str, str], record["engine_sha256"])
    for path, digest in engines.items():
        _check(Path(path), digest)
    if (
        int(cast(int, record["job_count"])) != 33088
        or len({job.origin for job in jobs}) != 188
    ):
        raise ValueError("Unexpected frozen workload dimensions")
    types = tuple(cast(list[str], record["grid_types"]))
    if len(types) != 11:
        raise ValueError("Frozen workload requires eleven ligand map types")
    if args.limit is not None and not 1 <= args.limit <= len(jobs):
        raise ValueError("Invalid bounded profile limit")
    timeout = cast(float, record["timeout_seconds"])
    params = cast(dict[str, object], record["vina"])
    box_rows = cast(list[dict[str, object]], record["boxes"])
    boxes = {
        cast(str, r["origin"]): AutoGridGeometry(
            center=cast(
                tuple[float, float, float], tuple(cast(list[float], r["center"]))
            ),
            npts=cast(tuple[int, int, int], tuple(cast(list[int], r["npts"]))),
        )
        for r in box_rows
    }
    resources = cast(dict[str, int], record["resources"])
    if params["cpu"] != 1 or resources["threads_per_worker"] != 1:
        raise ValueError("Frozen Vina and worker allocation must be single-threaded")
    workers = min(
        len(os.sched_getaffinity(0)),
        resources["external_workers"],
    )
    if gpu is not None:
        workers = 3
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    map_path = Path(cast(str, record["ligand_records"]))
    refs: dict[str, tuple[VinaCompoundAtomReference, ...]] = {}
    ligand_digests: dict[str, str] = {}
    with map_path.open() as stream:
        for line in stream:
            row = cast(dict[str, object], json.loads(line))
            ligand_id = cast(str, row["structure_id"])
            if ligand_id in refs or row["status"] != "PASS":
                raise ValueError("Duplicate or unaccepted ligand mapping receipt")
            ligand_digests[ligand_id] = cast(str, row["pdbqt_sha256"])
            package = cast(dict[str, object], row["package_record"])
            refs[ligand_id] = tuple(
                VinaCompoundAtomReference(
                    pdbqt_serial=cast(int, a["prepared_serial"]),
                    local_atom_index=cast(int, a["source_index"]) + 1,
                    atomic_number=Chem.GetPeriodicTable().GetAtomicNumber(
                        cast(str, a["element"])
                    ),
                )
                for a in cast(list[dict[str, object]], package["mapping"])
            )
    if any(ligand_digests.get(job.ligand_id) != job.ligand_digest for job in jobs):
        raise ValueError("Ligand map is not bound to the frozen ligand PDBQT")
    execution_sha = file_sha256(config_path)
    receipt_digests = {execution_sha}
    if args.prior_config is not None:
        prior_path = Path(args.prior_config)
        prior = cast(dict[str, object], _json(prior_path))
        previous_resources = cast(dict[str, object], prior["resources"])
        if (
            previous_resources["external_workers"] != 7
            or resources["external_workers"] != 8
        ):
            raise ValueError(
                "Only the approved seven-to-eight worker transition is supported"
            )
        previous_resources["external_workers"] = 8
        if prior != record:
            raise ValueError(
                "Prior and current configurations must differ only in worker count"
            )
        receipt_digests.add(file_sha256(prior_path))
    exe = Path("/usr/local/bin/autodock4")
    scoring = AutoDock4EpdbAdapter(
        executable=exe,
        executable_sha256=engines[str(exe)],
        engine=DockingEngineIdentity(name="AutoDock4", version="4.2.6"),
    )
    grid_exe = Path("/usr/local/bin/autogrid4")
    vina_exe = Path("/usr/local/bin/vina")

    job_numbers = {job: i for i, job in enumerate(jobs, 1)}
    receptor_numbers = {origin: i for i, origin in enumerate(sorted(boxes), 1)}

    names = {f"{job.origin.replace(':', '_')}_{job.ligand_id}": job for job in jobs}

    def read_gpu(job: Job, output: Path) -> FixedPoseScoringRequest:
        if gpu is None:
            raise ValueError("Missing G0 adapter")
        _check(job.receptor, job.receptor_digest)
        _check(job.ligand, job.ligand_digest)
        return _gpu_fixed(
            gpu,
            job,
            boxes[job.origin],
            VinaLigandAtomMap(references=refs[job.ligand_id]),
            job_numbers[job],
            receptor_numbers[job.origin],
            output,
        )

    if args.preflight:
        for name, value in imports.items():
            output = Path(value)
            if any(
                str(path) not in inputs
                for path in (
                    output,
                    output.parent / "native.stdout",
                    output.parent / "vina-gpu.conf",
                )
            ):
                raise ValueError("G0 import lacks frozen artifact hashes")
            read_gpu(names[name], output)
        print(
            json.dumps(dict(jobs=len(jobs), gpu_search_imports=len(imports))),
            flush=True,
        )
        return 0

    def execute(job: Job, grid: AutoGridResult) -> bool:
        started = time.monotonic()
        identity = f"{job.origin.replace(':', '_')}_{job.ligand_id}"
        home = work / "jobs" / identity
        home.mkdir(parents=True, exist_ok=True)
        marker = home / "receipt.json"
        if marker.is_file():
            _check(job.receptor, job.receptor_digest)
            _check(job.ligand, job.ligand_digest)
            existing = cast(dict[str, object], _json(marker))
            if existing["config_sha256"] not in receipt_digests or existing[
                "contexts"
            ] != list(job.contexts):
                raise ValueError(
                    "Saved receipt belongs to another configuration or context set"
                )
            if (
                gpu is not None
                and existing.get("grid_manifest_sha256") != grid.manifest_sha256
            ):
                raise ValueError("G0 receipt grid differs")
            for path, digest in cast(dict[str, str], existing["artifacts"]).items():
                _check(Path(path), digest)
            return existing["status"] == "PASS"
        attempt = home / f"attempt-{time.time_ns()}"
        attempt.mkdir()
        runtime = RuntimeConfig(
            paths=RuntimePaths(work_root=attempt, output_root=attempt),
            resources=ResourceBudget(
                max_workers=workers, max_external_processes=workers
            ),
            execution=ExecutionPolicy(timeout_seconds=timeout),
        )
        status = "FAIL"
        diagnostic = ""
        try:
            _check(job.ligand, job.ligand_digest)
            _check(job.receptor, job.receptor_digest)
            mapping = VinaLigandAtomMap(references=refs[job.ligand_id])
            if gpu is None:
                fixed = _vina(
                    job,
                    boxes[job.origin],
                    params,
                    mapping,
                    vina_exe,
                    engines[str(vina_exe)],
                    runtime,
                    f"DEXEC_{job_numbers[job]:06d}",
                    execution_sha,
                    job_numbers[job],
                    receptor_numbers[job.origin],
                    home / "vina-checkpoint.json",
                )
            else:
                checkpoint = home / "gpu-checkpoint.json"
                if checkpoint.is_file():
                    saved_gpu = cast(dict[str, str], _json(checkpoint))
                    if saved_gpu["config"] != execution_sha:
                        raise ValueError(
                            "G0 checkpoint belongs to another configuration"
                        )
                    output = Path(saved_gpu["output"])
                    _check(output, saved_gpu["output_sha256"])
                    _check(output.parent / "vina-gpu.conf", saved_gpu["native_config"])
                    _check(output.parent / "native.stdout", saved_gpu["native_log"])
                elif identity in imports:
                    output = Path(imports[identity])
                    for path in (
                        output,
                        output.parent / "vina-gpu.conf",
                        output.parent / "native.stdout",
                    ):
                        _check(path, inputs[str(path)])
                else:
                    with gpu_slot:
                        output = gpu.search(
                            job.receptor,
                            job.ligand,
                            boxes[job.origin],
                            attempt,
                            timeout,
                        )
                fixed = read_gpu(job, output)
                _write(
                    checkpoint,
                    dict(
                        config=execution_sha,
                        output=str(output),
                        output_sha256=fixed.source_sha256,
                        native_config=file_sha256(output.parent / "vina-gpu.conf"),
                        native_log=file_sha256(output.parent / "native.stdout"),
                    ),
                    artifacts=(
                        output,
                        output.parent / "vina-gpu.conf",
                        output.parent / "native.stdout",
                        output.parent / "native.stderr",
                    ),
                    root=work,
                )
            native = parse_vina_pdbqt(fixed.source_artifact.read_text()).poses[0]
            coords = tuple((a.x, a.y, a.z) for a in native.ligand_atoms)
            about = cast(
                tuple[float, float, float],
                tuple(sum(axis) / len(axis) for axis in zip(*coords, strict=True)),
            )
            with epdb_slots if gpu is not None else nullcontext():
                result = scoring.evaluate(
                    evaluation_id=identity,
                    request=fixed,
                    parameters=AutoDock4EpdbParameters(
                        grid=grid,
                        coordinate_frame=fixed.pose.geometry.coordinate_frame,
                        atom_map=tuple(
                            (a.pdbqt_serial, a.local_atom_index)
                            for a in refs[job.ligand_id]
                        ),
                        about=about,
                        seeds=(20261119, 20261120),
                    ),
                    runtime=runtime,
                )
            _write(attempt / "epdb-outcome.json", asdict(result))
            if not isinstance(result, FixedPoseScoringSuccess):
                raise ValueError(f"epdb {result.stage}: {result.diagnostic}")
            status = "PASS"
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
            diagnostic = str(exc)
        artifacts = {
            str(path): file_sha256(path)
            for path in attempt.rglob("*")
            if path.is_file() and not path.is_symlink()
        }
        checkpoint = home / "vina-checkpoint.json"
        if checkpoint.exists():
            saved = cast(dict[str, str], _json(checkpoint))
            artifacts.update(
                {
                    str(checkpoint): file_sha256(checkpoint),
                    saved["manifest"]: saved["manifest_sha256"],
                    saved["output"]: saved["output_sha256"],
                }
            )
        gpu_checkpoint = home / "gpu-checkpoint.json"
        if gpu_checkpoint.exists():
            g0 = cast(dict[str, str], _json(gpu_checkpoint))
            output = Path(g0["output"])
            artifacts.update(
                {
                    str(gpu_checkpoint): file_sha256(gpu_checkpoint),
                    str(output): g0["output_sha256"],
                    str(output.parent / "vina-gpu.conf"): g0["native_config"],
                    str(output.parent / "native.stdout"): g0["native_log"],
                }
            )
        _write(
            marker,
            dict(
                status=status,
                diagnostic=diagnostic,
                origin=job.origin,
                ligand=job.ligand_id,
                config_sha256=execution_sha,
                contexts=job.contexts,
                grid_manifest_sha256=grid.manifest_sha256,
                artifacts=artifacts,
                seconds=time.monotonic() - started,
            ),
            artifacts=map(Path, artifacts),
            root=work,
        )
        print(status, identity, diagnostic, flush=True)
        return status == "PASS"

    with (work / "dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (work / "jobs").mkdir(exist_ok=True)
        (work / "grids").mkdir(exist_ok=True)
        by_origin: dict[str, list[Job]] = defaultdict(list)
        for job in jobs[: cast(int | None, args.limit)]:
            by_origin[job.origin].append(job)
        failures = 0
        paused = work / "pause.request"
        started = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for origin, group in by_origin.items():
                if gpu is not None and paused.exists():
                    return 75
                grid_upper_bytes = boxes[origin].sample_count * (len(types) + 2) * 32
                if shutil.disk_usage(work).free < grid_upper_bytes + 1024**3:
                    raise OSError(
                        "Insufficient disk headroom for grid and job evidence"
                    )
                grid = _grid(
                    work / "grids" / origin.replace(":", "_"),
                    boxes[origin],
                    group[0],
                    types,
                    grid_exe,
                    engines[str(grid_exe)],
                    timeout,
                )
                if gpu is None:
                    futures = [pool.submit(execute, job, grid) for job in group]
                    failures += sum(not future.result() for future in futures)
                    continue
                remaining = iter(group)
                active: set[Future[bool]] = set()
                while True:
                    while len(active) < workers and not paused.exists():
                        job = next(remaining, None)
                        if job is None:
                            break
                        active.add(pool.submit(execute, job, grid))
                    if not active:
                        break
                    done, active = wait(active, return_when=FIRST_COMPLETED)
                    failures += sum(not future.result() for future in done)
                if paused.exists():
                    return 75
        print(
            json.dumps(
                dict(
                    jobs=sum(map(len, by_origin.values())),
                    failures=failures,
                    wall_seconds=time.monotonic() - started,
                )
            ),
            flush=True,
        )
        return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
