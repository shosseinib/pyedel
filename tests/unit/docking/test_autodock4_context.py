"""Unit tests for concrete AutoDock4 result-context resolution."""

import hashlib
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from pyedel.config import ExecutionPolicy, ResourceBudget, RuntimeConfig, RuntimePaths
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.autodock4 import AutoDock4Parameters, AutoDock4Planner
from pyedel.docking.autodock4_context import (
    AutoDock4JsonResultContextResolver,
    AutoDock4LigandMappingProvenance,
    AutoDock4ResultContextManifest,
    parse_autodock4_result_context_manifest,
    render_autodock4_result_context_manifest,
    resolve_autodock4_result_context,
)
from pyedel.docking.autodock4_dlg import parse_autodock4_dlg
from pyedel.docking.autodock4_execution import AutoDock4Adapter
from pyedel.docking.autodock4_results import (
    AutoDock4CompoundAtomReference,
    AutoDock4DlgResultLoader,
    AutoDock4LigandAtomMap,
    AutoDock4ResultContextError,
)
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
from pyedel.docking.executions import (
    DockingExecutionSuccess,
    InputArtifactDigest,
)
from pyedel.docking.poses import CoordinateFrameIdentity
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="example ligand",
    )


def _target() -> TargetIdentity:
    return TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(
            taxonomy_id=9606,
            scientific_name="Homo sapiens",
        ),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt",
            value="P24941",
        ),
    )


def _receptor_state() -> ReceptorStateIdentity:
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=construct,
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=(
                StructureChainReference(
                    label_asym_id="A",
                    auth_asym_id="A",
                ),
            ),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _request(tmp_path: Path) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=(
            DockingInputArtifact(
                role="ligand",
                path=tmp_path / "ligand.pdbqt",
            ),
            DockingInputArtifact(
                role="grid_field",
                path=tmp_path / "receptor.maps.fld",
            ),
            DockingInputArtifact(
                role="affinity_map:C",
                path=tmp_path / "receptor.C.map",
            ),
            DockingInputArtifact(
                role="affinity_map:OA",
                path=tmp_path / "receptor.OA.map",
            ),
            DockingInputArtifact(
                role="electrostatic_map",
                path=tmp_path / "receptor.e.map",
            ),
            DockingInputArtifact(
                role="desolvation_map",
                path=tmp_path / "receptor.d.map",
            ),
        ),
    )


def _parameters() -> AutoDock4Parameters:
    return AutoDock4Parameters(
        ligand_types=("C", "OA"),
        about=(15.19, 53.903, 16.917),
        seeds=(12345, 67890),
    )


def _runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(max_workers=1),
        execution=ExecutionPolicy(timeout_seconds=30.0),
    )


def _atom_map() -> AutoDock4LigandAtomMap:
    return AutoDock4LigandAtomMap(
        references=(
            AutoDock4CompoundAtomReference(
                dlg_serial=1,
                local_atom_index=1,
                atomic_number=6,
            ),
            AutoDock4CompoundAtomReference(
                dlg_serial=2,
                local_atom_index=2,
                atomic_number=8,
            ),
        )
    )


def _input_artifacts() -> tuple[InputArtifactDigest, ...]:
    return (
        InputArtifactDigest(role="ligand", sha256="a" * 64),
        InputArtifactDigest(role="grid_field", sha256="b" * 64),
        InputArtifactDigest(role="affinity_map:C", sha256="c" * 64),
        InputArtifactDigest(role="affinity_map:OA", sha256="d" * 64),
        InputArtifactDigest(role="electrostatic_map", sha256="e" * 64),
        InputArtifactDigest(role="desolvation_map", sha256="f" * 64),
        InputArtifactDigest(
            role="docking_parameter_file",
            sha256="1" * 64,
        ),
    )


def _manifest(
    request: DockingExecutionRequest,
    *,
    input_artifacts: tuple[InputArtifactDigest, ...] | None = None,
    pose_id_pool: tuple[str, ...] = ("POSE_000201", "POSE_000202"),
) -> AutoDock4ResultContextManifest:
    return AutoDock4ResultContextManifest(
        schema_version=1,
        execution_id="DEXEC_000001",
        compound_id=request.compound.compound_id,
        receptor_state_id=request.receptor_state.receptor_state_id,
        input_artifacts=input_artifacts or _input_artifacts(),
        result_id="DRESULT_000101",
        pose_id_pool=pose_id_pool,
        coordinate_frame=CoordinateFrameIdentity(
            frame_id="CFRAME_000301",
            description="AutoGrid receptor-map frame",
        ),
        ligand_atom_map=_atom_map(),
        mapping_provenance=AutoDock4LigandMappingProvenance(
            producer="test-preparation",
            producer_version="1.0",
            method="explicit prepared-ligand serial mapping",
            source_sha256="9" * 64,
        ),
    )


def _energy_block(binding: float) -> tuple[str, ...]:
    return (
        f"USER    Estimated Free Energy of Binding    =   {binding:+.2f} kcal/mol  [=(1)+(2)+(3)-(4)]",
        "USER    Estimated Inhibition Constant, Ki   =  158.19 nM (nanomolar)  [Temperature = 298.15 K]",
        "USER    (1) Final Intermolecular Energy     =  -10.50 kcal/mol",
        "USER        vdW + Hbond + desolv Energy     =   -9.75 kcal/mol",
        "USER        Electrostatic Energy            =   -0.75 kcal/mol",
        "USER    (2) Final Total Internal Energy     =   -1.20 kcal/mol",
        "USER    (3) Torsional Free Energy           =   +2.42 kcal/mol",
        "USER    (4) Unbound System's Energy  [=(2)] =   -1.20 kcal/mol",
    )


def _model(
    *,
    model: int,
    run: int,
    cluster: int,
    cluster_size: int,
    reference_rmsd: float,
    binding: float,
    offset: float,
) -> str:
    return "\n".join(
        (
            f"MODEL        {model}",
            f"USER    Run = {run}",
            f"USER    Cluster Rank = {cluster}",
            f"USER    Number of conformations in this cluster = {cluster_size}",
            f"USER    RMSD from reference structure       = {reference_rmsd:.3f} A",
            *_energy_block(binding),
            (
                "ATOM      1  C1  LIG A   1       "
                f"{1.000 + offset:5.3f}   2.000   3.000 "
                f"-0.25 +0.05    -0.120     {reference_rmsd:0.3f}"
            ),
            (
                "ATOM      2  O1  LIG A   1       "
                f"{2.000 + offset:5.3f}   3.000   4.000 "
                f"-0.40 -0.10    -0.300     {reference_rmsd:0.3f}"
            ),
            "TER",
            "ENDMDL",
        )
    )


def _dlg(*, reverse_models: bool = False) -> str:
    models = [
        _model(
            model=3,
            run=3,
            cluster=1,
            cluster_size=2,
            reference_rmsd=2.224,
            binding=-9.28,
            offset=0.0,
        ),
        _model(
            model=1,
            run=1,
            cluster=2,
            cluster_size=1,
            reference_rmsd=3.400,
            binding=-8.50,
            offset=10.0,
        ),
    ]
    if reverse_models:
        models.reverse()
    return (
        "\n".join(
            (
                " AutoDock 4.2 Release 4.2.6",
                "Number of distinct conformational clusters found = 2, out of 3 runs,",
                "Using an rmsd-tolerance of 2.0 A",
                "\tCLUSTERING HISTOGRAM",
                "   1 |     -9.28 |   3 |     -9.10 |   2 |##",
                "   2 |     -8.50 |   1 |     -8.50 |   1 |#",
                "\tRMSD TABLE",
                "   1    1    3      -9.28     0.00     2.22 RANKING",
                "   1    2    2      -8.92     1.10     2.02 RANKING",
                "   2    1    1      -8.50     0.00     3.40 RANKING",
                *models,
            )
        )
        + "\n"
    )


def _materialize_inputs(request: DockingExecutionRequest) -> None:
    for artifact in request.inputs:
        artifact.path.write_text(f"{artifact.role}\n", encoding="utf-8")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _actual_input_artifacts(
    *,
    request: DockingExecutionRequest,
    dpf_text: str,
) -> tuple[InputArtifactDigest, ...]:
    return (
        *tuple(
            InputArtifactDigest(
                role=artifact.role,
                sha256=_sha256(artifact.path),
            )
            for artifact in request.inputs
        ),
        InputArtifactDigest(
            role="docking_parameter_file",
            sha256=hashlib.sha256(dpf_text.encode("utf-8")).hexdigest(),
        ),
    )


def test_manifest_round_trip_is_deterministic(tmp_path: Path) -> None:
    manifest = _manifest(_request(tmp_path))

    rendered = render_autodock4_result_context_manifest(manifest)
    reparsed = parse_autodock4_result_context_manifest(rendered)

    assert reparsed == manifest
    assert rendered.endswith("\n")
    assert render_autodock4_result_context_manifest(reparsed) == rendered


def test_manifest_rejects_duplicate_json_keys(tmp_path: Path) -> None:
    text = render_autodock4_result_context_manifest(_manifest(_request(tmp_path)))
    obj = json.loads(text)
    malformed = text.replace(
        '  "schema_version": 1',
        '  "schema_version": 1,\n  "schema_version": 1',
        1,
    )
    assert obj["schema_version"] == 1

    with pytest.raises(AutoDock4ResultContextError, match="duplicate"):
        parse_autodock4_result_context_manifest(malformed)


def test_manifest_rejects_nonstandard_json_numbers(tmp_path: Path) -> None:
    text = render_autodock4_result_context_manifest(_manifest(_request(tmp_path)))
    malformed = text.replace('"schema_version": 1', '"schema_version": NaN')

    with pytest.raises(AutoDock4ResultContextError, match="NaN"):
        parse_autodock4_result_context_manifest(malformed)


def test_manifest_rejects_rigid_receptor_as_direct_input(tmp_path: Path) -> None:
    artifacts = (
        *_input_artifacts(),
        InputArtifactDigest(role="receptor", sha256="8" * 64),
    )

    with pytest.raises(ValueError, match="unsupported AutoDock4 roles"):
        _manifest(_request(tmp_path), input_artifacts=artifacts)


def test_manifest_requires_dpf_and_affinity_map_roles(tmp_path: Path) -> None:
    artifacts = tuple(
        artifact
        for artifact in _input_artifacts()
        if artifact.role
        not in {"docking_parameter_file", "affinity_map:C", "affinity_map:OA"}
    )

    with pytest.raises(ValueError, match="missing required AutoDock4 roles"):
        _manifest(_request(tmp_path), input_artifacts=artifacts)


def test_resolution_excludes_generated_dpf_when_matching_request_roles(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    context = resolve_autodock4_result_context(
        manifest=_manifest(request),
        execution_id="DEXEC_000001",
        request=request,
        parsed_output=parse_autodock4_dlg(_dlg()),
        input_artifacts=_input_artifacts(),
    )

    assert context.result_id == "DRESULT_000101"


def test_resolution_binds_pose_ids_by_cluster_rank_not_model_order(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    context = resolve_autodock4_result_context(
        manifest=_manifest(request),
        execution_id="DEXEC_000001",
        request=request,
        parsed_output=parse_autodock4_dlg(_dlg(reverse_models=True)),
        input_artifacts=_input_artifacts(),
    )

    assert tuple(
        (assignment.run_number, assignment.pose_id)
        for assignment in context.pose_assignments
    ) == ((3, "POSE_000201"), (1, "POSE_000202"))


def test_resolution_allows_unused_reserved_pose_ids(tmp_path: Path) -> None:
    request = _request(tmp_path)
    manifest = _manifest(
        request,
        pose_id_pool=(
            "POSE_000201",
            "POSE_000202",
            "POSE_000203",
        ),
    )

    context = resolve_autodock4_result_context(
        manifest=manifest,
        execution_id="DEXEC_000001",
        request=request,
        parsed_output=parse_autodock4_dlg(_dlg()),
        input_artifacts=_input_artifacts(),
    )

    assert len(context.pose_assignments) == 2


def test_resolution_rejects_too_small_pose_id_pool(tmp_path: Path) -> None:
    request = _request(tmp_path)

    with pytest.raises(AutoDock4ResultContextError, match="not contain enough"):
        resolve_autodock4_result_context(
            manifest=_manifest(request, pose_id_pool=("POSE_000201",)),
            execution_id="DEXEC_000001",
            request=request,
            parsed_output=parse_autodock4_dlg(_dlg()),
            input_artifacts=_input_artifacts(),
        )


def test_resolution_rejects_noncontiguous_cluster_ranks(tmp_path: Path) -> None:
    request = _request(tmp_path)
    parsed = parse_autodock4_dlg(_dlg())
    malformed = replace(
        parsed,
        conformations=(
            parsed.conformations[0],
            replace(parsed.conformations[1], cluster_rank=3),
        ),
    )

    with pytest.raises(AutoDock4ResultContextError, match="contiguous"):
        resolve_autodock4_result_context(
            manifest=_manifest(request),
            execution_id="DEXEC_000001",
            request=request,
            parsed_output=malformed,
            input_artifacts=_input_artifacts(),
        )


def test_resolution_rejects_multiple_analyzed_members_per_cluster(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    parsed = parse_autodock4_dlg(_dlg())
    malformed = replace(
        parsed,
        conformations=(
            parsed.conformations[0],
            replace(
                parsed.conformations[1],
                cluster_rank=1,
                run_number=2,
            ),
        ),
    )

    with pytest.raises(AutoDock4ResultContextError, match="one analyzed"):
        resolve_autodock4_result_context(
            manifest=_manifest(request),
            execution_id="DEXEC_000001",
            request=request,
            parsed_output=malformed,
            input_artifacts=_input_artifacts(),
        )


def test_resolution_rejects_execution_input_digest_mismatch(tmp_path: Path) -> None:
    request = _request(tmp_path)
    actual = (
        *_input_artifacts()[:-1],
        InputArtifactDigest(
            role="docking_parameter_file",
            sha256="7" * 64,
        ),
    )

    with pytest.raises(AutoDock4ResultContextError, match="do not match"):
        resolve_autodock4_result_context(
            manifest=_manifest(request),
            execution_id="DEXEC_000001",
            request=request,
            parsed_output=parse_autodock4_dlg(_dlg()),
            input_artifacts=actual,
        )


def test_resolution_requires_runtime_dpf_digest(tmp_path: Path) -> None:
    request = _request(tmp_path)
    actual = tuple(
        artifact
        for artifact in _input_artifacts()
        if artifact.role != "docking_parameter_file"
    )

    with pytest.raises(AutoDock4ResultContextError, match="missing required"):
        resolve_autodock4_result_context(
            manifest=_manifest(request),
            execution_id="DEXEC_000001",
            request=request,
            parsed_output=parse_autodock4_dlg(_dlg()),
            input_artifacts=actual,
        )


def test_json_resolver_hashes_exact_sidecar_bytes(tmp_path: Path) -> None:
    request = _request(tmp_path)
    context_root = tmp_path / "contexts"
    context_root.mkdir()
    content = render_autodock4_result_context_manifest(_manifest(request)).encode(
        "utf-8"
    )
    path = context_root / "DEXEC_000001_autodock4_result_context.json"
    path.write_bytes(content)

    resolution = AutoDock4JsonResultContextResolver(context_root=context_root)(
        execution_id="DEXEC_000001",
        request=request,
        parsed_output=parse_autodock4_dlg(_dlg()),
        input_artifacts=_input_artifacts(),
    )

    assert resolution.associated_artifacts[0].role == "autodock4_result_context"
    assert (
        resolution.associated_artifacts[0].sha256 == hashlib.sha256(content).hexdigest()
    )


def test_json_resolver_reports_missing_sidecar_as_context_failure(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    with pytest.raises(AutoDock4ResultContextError, match="could not be resolved"):
        AutoDock4JsonResultContextResolver(context_root=tmp_path)(
            execution_id="DEXEC_000001",
            request=request,
            parsed_output=parse_autodock4_dlg(_dlg()),
            input_artifacts=_input_artifacts(),
        )


def test_concrete_context_closes_full_autodock4_adapter_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tmp_path)
    _materialize_inputs(request)
    executable = tmp_path / "autodock4"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    runtime = _runtime(tmp_path)
    parameters = _parameters()
    plan = AutoDock4Planner(
        executable=executable,
        version="4.2.6",
    ).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=runtime,
    )
    input_artifacts = _actual_input_artifacts(
        request=request,
        dpf_text=plan.dpf_text,
    )
    context_root = tmp_path / "contexts"
    context_root.mkdir()
    manifest = _manifest(request, input_artifacts=input_artifacts)
    (context_root / "DEXEC_000001_autodock4_result_context.json").write_text(
        render_autodock4_result_context_manifest(manifest),
        encoding="utf-8",
    )

    def run(
        argv: tuple[str, ...],
        **_: object,
    ) -> subprocess.CompletedProcess[str]:
        if argv[1:] == ("-version",):
            return subprocess.CompletedProcess(
                argv,
                0,
                stdout="AutoDock 4.2.6\n",
                stderr="",
            )
        Path(argv[argv.index("-l") + 1]).write_text(
            _dlg(),
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr("pyedel.docking.autodock4_execution.subprocess.run", run)
    adapter = AutoDock4Adapter(
        executable=executable,
        version="4.2.6",
        result_loader=AutoDock4DlgResultLoader(
            context_resolver=AutoDock4JsonResultContextResolver(
                context_root=context_root
            )
        ),
    )

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=runtime,
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert outcome.result.result_id == "DRESULT_000101"
    assert tuple(
        pose_result.pose.pose_id for pose_result in outcome.result.pose_results
    ) == ("POSE_000201", "POSE_000202")
    assert outcome.provenance.associated_artifacts[0].role == (
        "autodock4_result_context"
    )
    assert outcome.provenance.input_artifacts[-1].role == ("docking_parameter_file")
