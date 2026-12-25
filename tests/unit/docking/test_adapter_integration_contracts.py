"""Integration-contract tests for the public docking adapter factories."""

import hashlib
import subprocess
from pathlib import Path

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.docking import (
    AutoDock4Parameters,
    CoordinateFrameIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionRequest,
    DockingExecutionSuccess,
    DockingFailureCategory,
    DockingFailureStage,
    DockingInputArtifact,
    ExecutionPolicy,
    InputArtifactDigest,
    ResourceBudget,
    RuntimeConfig,
    RuntimePaths,
    VinaParameters,
    create_autodock4_adapter,
    create_vina_adapter,
)
from pyedel.docking.autodock4_context import (
    AutoDock4LigandMappingProvenance,
    AutoDock4ResultContextManifest,
    render_autodock4_result_context_manifest,
)
from pyedel.docking.autodock4_results import (
    AutoDock4CompoundAtomReference,
    AutoDock4LigandAtomMap,
)
from pyedel.docking.vina_context import (
    VinaLigandMappingProvenance,
    VinaResultContextManifest,
    render_vina_result_context_manifest,
)
from pyedel.docking.vina_results import (
    VinaCompoundAtomReference,
    VinaLigandAtomMap,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


_EXECUTION_ID = "DEXEC_000001"
_RESULT_ID = "DRESULT_000001"
_POSE_ID = "POSE_000001"
_FRAME_ID = "CFRAME_000001"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="integration ligand",
    )


def _receptor_state() -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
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


def _runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(max_workers=1),
        execution=ExecutionPolicy(
            timeout_seconds=30.0,
            dry_run=False,
        ),
    )


def _materialize_executable(path: Path) -> None:
    path.write_text("#!/bin/sh\n", encoding="utf-8")
    path.chmod(0o755)


def _materialize_inputs(request: DockingExecutionRequest) -> None:
    for artifact in request.inputs:
        artifact.path.write_text(f"{artifact.role}\n", encoding="utf-8")


def _input_digests(
    request: DockingExecutionRequest,
) -> tuple[InputArtifactDigest, ...]:
    return tuple(
        InputArtifactDigest(
            role=artifact.role,
            sha256=_sha256(artifact.path),
        )
        for artifact in request.inputs
    )


def _vina_request(tmp_path: Path) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=(
            DockingInputArtifact(
                role="receptor",
                path=tmp_path / "receptor.pdbqt",
            ),
            DockingInputArtifact(
                role="ligand",
                path=tmp_path / "ligand.pdbqt",
            ),
        ),
    )


def _vina_atom_line() -> str:
    chars = [" "] * 80

    def put(start: int, value: str) -> None:
        chars[start : start + len(value)] = value

    put(0, "ATOM  ")
    put(6, f"{1:5d}")
    put(12, "C1  ")
    put(17, "LIG")
    put(21, "L")
    put(22, f"{1:4d}")
    put(30, f"{1.0:8.3f}")
    put(38, f"{2.0:8.3f}")
    put(46, f"{3.0:8.3f}")
    put(68, f"{0.1:8.3f}")
    put(77, "C")
    return "".join(chars).rstrip()


def _vina_output() -> str:
    return "\n".join(
        (
            "MODEL 1",
            "REMARK VINA RESULT: -8.2 0.0 0.0",
            "REMARK INTER + INTRA: -8.7",
            "REMARK INTER: -8.6",
            "REMARK INTRA: -0.1",
            "REMARK UNBOUND: -0.05",
            "ROOT",
            _vina_atom_line(),
            "ENDROOT",
            "TORSDOF 0",
            "ENDMDL",
        )
    )


def _write_vina_context(
    *,
    context_root: Path,
    request: DockingExecutionRequest,
    stale_compound: bool,
) -> Path:
    input_artifacts = _input_digests(request)
    ligand_digest = next(
        artifact.sha256 for artifact in input_artifacts if artifact.role == "ligand"
    )
    manifest = VinaResultContextManifest(
        schema_version=1,
        execution_id=_EXECUTION_ID,
        compound_id=("CMPD_999999" if stale_compound else request.compound.compound_id),
        receptor_state_id=request.receptor_state.receptor_state_id,
        input_artifacts=input_artifacts,
        result_id=_RESULT_ID,
        pose_id_pool=(_POSE_ID,),
        coordinate_frame=CoordinateFrameIdentity(
            frame_id=_FRAME_ID,
            description="integration-test receptor Cartesian frame",
        ),
        ligand_atom_map=VinaLigandAtomMap(
            references=(
                VinaCompoundAtomReference(
                    pdbqt_serial=1,
                    local_atom_index=1,
                    atomic_number=6,
                ),
            )
        ),
        mapping_provenance=VinaLigandMappingProvenance(
            producer="PyEDEL integration test",
            producer_version="1",
            method="explicit fixture atom identity",
            source_sha256=ligand_digest,
        ),
    )
    context_root.mkdir(parents=True, exist_ok=True)
    path = context_root / f"{_EXECUTION_ID}_vina_result_context.json"
    path.write_text(
        render_vina_result_context_manifest(manifest),
        encoding="utf-8",
    )
    return path


def _run_vina_case(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stale_compound: bool,
) -> tuple[DockingExecutionRequest, Path, DockingExecutionOutcome]:
    request = _vina_request(tmp_path)
    _materialize_inputs(request)
    executable = tmp_path / "vina"
    _materialize_executable(executable)
    context_root = tmp_path / "contexts"
    adapter = create_vina_adapter(
        executable=executable,
        context_root=context_root,
        version="1.2.7",
    )

    def run(
        argv: tuple[str, ...],
        **_: object,
    ) -> subprocess.CompletedProcess[str]:
        output_path = Path(argv[argv.index("--out") + 1])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(_vina_output(), encoding="utf-8")
        _write_vina_context(
            context_root=context_root,
            request=request,
            stale_compound=stale_compound,
        )
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="AutoDock Vina v1.2.7\n",
            stderr="",
        )

    monkeypatch.setattr("pyedel.docking.vina.subprocess.run", run)
    outcome = adapter.execute(
        execution_id=_EXECUTION_ID,
        request=request,
        parameters=VinaParameters(
            center=(15.19, 53.903, 16.917),
            size=(20.0, 20.0, 20.0),
            seed=42,
            cpu=1,
        ),
        runtime=_runtime(tmp_path),
    )
    return request, context_root, outcome


def _autodock4_request(tmp_path: Path) -> DockingExecutionRequest:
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
                role="electrostatic_map",
                path=tmp_path / "receptor.e.map",
            ),
            DockingInputArtifact(
                role="desolvation_map",
                path=tmp_path / "receptor.d.map",
            ),
        ),
    )


def _autodock4_output() -> str:
    return "\n".join(
        (
            " AutoDock 4.2 Release 4.2.6",
            "\tRMSD TABLE",
            "   1    1    1      -9.28     0.00     2.224 RANKING",
            "MODEL        1",
            "USER    Run = 1",
            "USER    Cluster Rank = 1",
            "USER    Number of conformations in this cluster = 1",
            "USER  ",
            "USER    RMSD from reference structure       = 2.224 A",
            "USER  ",
            "USER    Estimated Free Energy of Binding    =   -9.28 kcal/mol  [=(1)+(2)+(3)-(4)]",
            "USER    Estimated Inhibition Constant, Ki   =  158.19 nM (nanomolar)  [Temperature = 298.15 K]",
            "USER    (1) Final Intermolecular Energy     =  -10.50 kcal/mol",
            "USER        vdW + Hbond + desolv Energy     =   -9.75 kcal/mol",
            "USER        Electrostatic Energy            =   -0.75 kcal/mol",
            "USER    (2) Final Total Internal Energy     =   -1.20 kcal/mol",
            "USER    (3) Torsional Free Energy           =   +2.42 kcal/mol",
            "USER    (4) Unbound System's Energy  [=(2)] =   -1.20 kcal/mol",
            "USER    DPF = dock.dpf",
            "USER    NEWDPF move ligand.pdbqt",
            "USER    NEWDPF about 1.000000 2.000000 3.000000",
            "USER    NEWDPF tran0 4.000000 5.000000 6.000000",
            "USER    NEWDPF axisangle0 0.000000 0.000000 1.000000 90.000000",
            "USER    NEWDPF quaternion0 0.000000 0.000000 0.707107 0.707107",
            "ATOM      1  C1  LIG A   1       1.000   2.000   3.000 -0.25 +0.05    -0.120     2.224",
            "TER",
            "ENDMDL",
        )
    )


def _write_autodock4_context(
    *,
    context_root: Path,
    request: DockingExecutionRequest,
    dpf_path: Path,
    stale_compound: bool,
) -> Path:
    input_artifacts = (
        *_input_digests(request),
        InputArtifactDigest(
            role="docking_parameter_file",
            sha256=_sha256(dpf_path),
        ),
    )
    ligand_digest = next(
        artifact.sha256 for artifact in input_artifacts if artifact.role == "ligand"
    )
    manifest = AutoDock4ResultContextManifest(
        schema_version=1,
        execution_id=_EXECUTION_ID,
        compound_id=("CMPD_999999" if stale_compound else request.compound.compound_id),
        receptor_state_id=request.receptor_state.receptor_state_id,
        input_artifacts=input_artifacts,
        result_id=_RESULT_ID,
        pose_id_pool=(_POSE_ID,),
        coordinate_frame=CoordinateFrameIdentity(
            frame_id=_FRAME_ID,
            description="integration-test receptor Cartesian frame",
        ),
        ligand_atom_map=AutoDock4LigandAtomMap(
            references=(
                AutoDock4CompoundAtomReference(
                    dlg_serial=1,
                    local_atom_index=1,
                    atomic_number=6,
                ),
            )
        ),
        mapping_provenance=AutoDock4LigandMappingProvenance(
            producer="PyEDEL integration test",
            producer_version="1",
            method="explicit fixture atom identity",
            source_sha256=ligand_digest,
        ),
    )
    context_root.mkdir(parents=True, exist_ok=True)
    path = context_root / f"{_EXECUTION_ID}_autodock4_result_context.json"
    path.write_text(
        render_autodock4_result_context_manifest(manifest),
        encoding="utf-8",
    )
    return path


def _run_autodock4_case(
    *,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    stale_compound: bool,
) -> tuple[DockingExecutionRequest, Path, DockingExecutionOutcome]:
    request = _autodock4_request(tmp_path)
    _materialize_inputs(request)
    executable = tmp_path / "autodock4"
    _materialize_executable(executable)
    context_root = tmp_path / "contexts"
    adapter = create_autodock4_adapter(
        executable=executable,
        context_root=context_root,
        version="4.2.6",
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

        dpf_path = Path(argv[argv.index("-p") + 1])
        dlg_path = Path(argv[argv.index("-l") + 1])
        dlg_path.write_text(_autodock4_output(), encoding="utf-8")
        _write_autodock4_context(
            context_root=context_root,
            request=request,
            dpf_path=dpf_path,
            stale_compound=stale_compound,
        )
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout="",
            stderr="",
        )

    monkeypatch.setattr(
        "pyedel.docking.autodock4_execution.subprocess.run",
        run,
    )
    outcome = adapter.execute(
        execution_id=_EXECUTION_ID,
        request=request,
        parameters=AutoDock4Parameters(
            ligand_types=("C",),
            about=(1.0, 2.0, 3.0),
            seeds=(12345, 67890),
            runs=1,
        ),
        runtime=_runtime(tmp_path),
    )
    return request, context_root, outcome


def test_vina_public_factory_composes_real_loader_and_context_successfully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, context_root, outcome = _run_vina_case(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stale_compound=False,
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert outcome.result.result_id == _RESULT_ID
    assert outcome.result.compound == request.compound
    assert outcome.result.receptor_state == request.receptor_state
    assert outcome.result.pose_results[0].pose.pose_id == _POSE_ID
    assert outcome.provenance.engine.name == "AutoDock Vina"
    assert outcome.provenance.engine.version == "1.2.7"
    context_path = context_root / f"{_EXECUTION_ID}_vina_result_context.json"
    assert len(outcome.provenance.associated_artifacts) == 1
    assert outcome.provenance.associated_artifacts[0].role == "vina_result_context"
    assert outcome.provenance.associated_artifacts[0].sha256 == _sha256(context_path)
    output_path = tmp_path / "output" / f"{_EXECUTION_ID}_vina_out.pdbqt"
    assert outcome.provenance.output_artifacts[0].role == "vina_poses"
    assert outcome.provenance.output_artifacts[0].sha256 == _sha256(output_path)


def test_vina_version_detection_ignores_the_citation_banner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _vina_request(tmp_path)
    _materialize_inputs(request)
    executable = tmp_path / "vina"
    _materialize_executable(executable)
    context_root = tmp_path / "contexts"
    adapter = create_vina_adapter(
        executable=executable,
        context_root=context_root,
        version="1.2.7",
    )

    def run(
        argv: tuple[str, ...],
        **_: object,
    ) -> subprocess.CompletedProcess[str]:
        output_path = Path(argv[argv.index("--out") + 1])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(_vina_output(), encoding="utf-8")
        _write_vina_context(
            context_root=context_root,
            request=request,
            stale_compound=False,
        )
        return subprocess.CompletedProcess(
            argv,
            0,
            stdout=(
                "AutoDock Vina v1.2.7\n"
                "# AutoDock Vina 1.2.0: New Docking Methods, Expanded Force\n"
                "# Field, and Python Bindings, J. Chem. Inf. Model. (2021)\n"
            ),
            stderr="",
        )

    monkeypatch.setattr("pyedel.docking.vina.subprocess.run", run)
    outcome = adapter.execute(
        execution_id=_EXECUTION_ID,
        request=request,
        parameters=VinaParameters(
            center=(15.19, 53.903, 16.917),
            size=(20.0, 20.0, 20.0),
            seed=42,
            cpu=1,
        ),
        runtime=_runtime(tmp_path),
    )
    assert isinstance(outcome, DockingExecutionSuccess)
    assert outcome.provenance.engine.version == "1.2.7"


def test_vina_public_factory_preserves_context_mismatch_as_typed_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, outcome = _run_vina_case(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stale_compound=True,
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.INVALID_OUTPUT


def test_autodock4_public_factory_composes_real_loader_and_context_successfully(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request, context_root, outcome = _run_autodock4_case(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stale_compound=False,
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert outcome.result.result_id == _RESULT_ID
    assert outcome.result.compound == request.compound
    assert outcome.result.receptor_state == request.receptor_state
    assert outcome.result.pose_results[0].pose.pose_id == _POSE_ID
    assert outcome.provenance.engine.name == "AutoDock4"
    assert outcome.provenance.engine.version == "4.2.6"
    assert outcome.provenance.output_artifacts[0].role == "docking_log"
    context_path = context_root / f"{_EXECUTION_ID}_autodock4_result_context.json"
    assert outcome.provenance.associated_artifacts[0].role == (
        "autodock4_result_context"
    )
    assert outcome.provenance.associated_artifacts[0].sha256 == _sha256(context_path)
    assert "docking_parameter_file" in {
        artifact.role for artifact in outcome.provenance.input_artifacts
    }


def test_autodock4_public_factory_preserves_context_mismatch_as_typed_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, _, outcome = _run_autodock4_case(
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        stale_compound=True,
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage is DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category is DockingFailureCategory.INVALID_OUTPUT
