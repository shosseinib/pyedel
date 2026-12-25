"""Unit tests for the AutoDock Vina process adapter."""

import errno
import subprocess
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Literal, cast

import pytest

import pyedel.docking.vina as vina_module
from pyedel.config import (
    ExecutionPolicy,
    ResourceBudget,
    RuntimeConfig,
    RuntimePaths,
)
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
from pyedel.docking.base import (
    DockingAdapter,
    DockingExecutionRequest,
    DockingInputArtifact,
)
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingExecutionFailure,
    DockingExecutionSuccess,
    DockingLoadedResult,
    DockingFailureCategory,
    DockingFailureStage,
    ExecutionParameter,
    InputArtifactDigest,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.results import (
    DockingPoseResult,
    DockingResultIdentity,
    DockingScore,
    DockingScoreTerm,
    ScoreDirection,
)
from pyedel.docking.vina import (
    VinaAdapter,
    VinaExecutionPlan,
    VinaParameters,
)
from pyedel.docking.vina_results import VinaResultContextError
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


_CENTER = (15.19, 53.903, 16.917)
_SIZE = (20.0, 20.0, 20.0)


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


def _runtime(
    tmp_path: Path,
    *,
    dry_run: bool = False,
    max_workers: int = 1,
) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(max_workers=max_workers),
        execution=ExecutionPolicy(
            timeout_seconds=30.0,
            dry_run=dry_run,
        ),
    )


def _request(
    tmp_path: Path,
    *,
    include_flex: bool = False,
) -> DockingExecutionRequest:
    inputs = [
        DockingInputArtifact(
            role="receptor",
            path=tmp_path / "receptor.pdbqt",
        ),
        DockingInputArtifact(
            role="ligand",
            path=tmp_path / "ligand.pdbqt",
        ),
    ]
    if include_flex:
        inputs.append(
            DockingInputArtifact(
                role="flex",
                path=tmp_path / "flex.pdbqt",
            )
        )

    return DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=tuple(inputs),
    )


def _parameters(
    *,
    seed: int = 0,
    cpu: int = 0,
    scoring: str = "vina",
    local_only: bool = False,
    randomize_only: bool = False,
    autobox: bool = False,
    verbosity: int = 1,
) -> VinaParameters:
    return VinaParameters(
        center=None if autobox else _CENTER,
        size=None if autobox else _SIZE,
        seed=seed,
        cpu=cpu,
        scoring=cast(Literal["vina", "vinardo"], scoring),
        local_only=local_only,
        randomize_only=randomize_only,
        autobox=autobox,
        verbosity=verbosity,
    )


def _result(request: DockingExecutionRequest) -> DockingResultIdentity:
    pose = PoseIdentity(
        pose_id="POSE_000001",
        compound=request.compound,
        receptor_state=request.receptor_state,
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(
                frame_id="CFRAME_000001",
            ),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=1.0,
                    y=2.0,
                    z=3.0,
                ),
            ),
        ),
    )
    return DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=request.compound,
        receptor_state=request.receptor_state,
        pose_results=(DockingPoseResult(pose=pose, rank=1),),
    )


def _loaded_result(
    request: DockingExecutionRequest,
    *,
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = (),
) -> DockingLoadedResult:
    return DockingLoadedResult(
        result=_result(request),
        associated_artifacts=associated_artifacts,
    )


def _adapter(
    tmp_path: Path,
    request: DockingExecutionRequest,
    *,
    version: str | None = "1.2.7",
) -> VinaAdapter:
    executable = tmp_path / "vina"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    def loader(
        *,
        execution_id: str,
        output_path: Path,
        request: DockingExecutionRequest,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> DockingLoadedResult:
        assert execution_id == "DEXEC_000001"
        assert output_path.name == "DEXEC_000001_vina_out.pdbqt"
        assert tuple(map(lambda artifact: artifact.role, input_artifacts)) == tuple(
            map(lambda artifact: artifact.role, request.inputs)
        )
        return _loaded_result(request)

    return VinaAdapter(
        executable=executable,
        version=version,
        result_loader=loader,
    )


def _write_inputs(request: DockingExecutionRequest) -> None:
    tuple(
        map(
            lambda artifact: artifact.path.write_text(
                f"{artifact.role}\n",
                encoding="utf-8",
            ),
            request.inputs,
        )
    )


def _parameter(plan: VinaExecutionPlan, name: str) -> object:
    return next(item.value for item in plan.planned_parameters if item.name == name)


def _completed(
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
    version: str | None = "1.2.7",
) -> subprocess.CompletedProcess[str]:
    version_line = "" if version is None else f"AutoDock Vina v{version}\n"
    return subprocess.CompletedProcess(
        args=("vina",),
        returncode=returncode,
        stdout=f"{version_line}{stdout}",
        stderr=stderr,
    )


def _accepts_vina_adapter(
    adapter: DockingAdapter[VinaParameters],
) -> DockingAdapter[VinaParameters]:
    return adapter


def test_adapter_satisfies_typed_docking_protocol(tmp_path: Path) -> None:
    request = _request(tmp_path)
    adapter = _accepts_vina_adapter(_adapter(tmp_path, request))

    assert isinstance(adapter, DockingAdapter)


def test_adapter_exposes_vina_identity(tmp_path: Path) -> None:
    request = _request(tmp_path)
    adapter = _adapter(tmp_path, request)

    assert adapter.engine.name == "AutoDock Vina"
    assert adapter.engine.version == "1.2.7"


def test_adapter_rejects_non_path_executable(tmp_path: Path) -> None:
    request = _request(tmp_path)

    def load_result(**_: object) -> DockingLoadedResult:
        return _loaded_result(request)

    with pytest.raises(ValueError, match="pathlib.Path"):
        VinaAdapter(
            executable=cast(Path, "/usr/bin/vina"),
            version="1.2.7",
            result_loader=load_result,
        )


def test_adapter_rejects_relative_executable(tmp_path: Path) -> None:
    request = _request(tmp_path)

    def load_result(**_: object) -> DockingLoadedResult:
        return _loaded_result(request)

    with pytest.raises(ValueError, match="absolute"):
        VinaAdapter(
            executable=Path("vina"),
            version="1.2.7",
            result_loader=load_result,
        )


def test_parameters_are_immutable() -> None:
    parameters = _parameters()

    with pytest.raises(FrozenInstanceError):
        parameters.cpu = 4  # type: ignore[misc]


def test_parameters_do_not_expose_generic_provenance_projection() -> None:
    parameters = _parameters(seed=42)

    assert not hasattr(parameters, "provenance")
    assert not hasattr(parameters, "weights")


def test_parameters_normalize_numeric_vectors() -> None:
    parameters = VinaParameters(
        center=(1, 2, 3),
        size=(10, 11, 12),
    )

    assert parameters.center == (1.0, 2.0, 3.0)
    assert parameters.size == (10.0, 11.0, 12.0)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"size": (20.0, -1.0, 20.0)}, "positive"),
        ({"cpu": -1}, "non-negative"),
        ({"exhaustiveness": 0}, "positive integer"),
        ({"max_evals": -1}, "non-negative"),
        ({"num_modes": 0}, "positive integer"),
        ({"min_rmsd": 0.0}, "positive"),
        ({"energy_range": -0.1}, "non-negative"),
        ({"spacing": 0.0}, "positive"),
        ({"verbosity": 3}, "0, 1, or 2"),
    ],
)
def test_parameters_reject_invalid_numeric_values(
    kwargs: dict[str, object],
    message: str,
) -> None:
    values: dict[str, object] = {
        "center": _CENTER,
        "size": _SIZE,
    }
    values.update(kwargs)

    with pytest.raises(ValueError, match=message):
        VinaParameters(**values)  # type: ignore[arg-type]


def test_parameters_reject_ad4_until_map_contract_exists() -> None:
    with pytest.raises(ValueError, match="affinity-map"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            scoring=cast(Literal["vina", "vinardo"], "ad4"),
        )


def test_parameters_require_box_for_global_docking() -> None:
    with pytest.raises(ValueError, match="center and size"):
        VinaParameters()


def test_parameters_allow_local_only_autobox() -> None:
    parameters = VinaParameters(local_only=True, autobox=True)

    assert parameters.mode == "local_only"
    assert parameters.center is None
    assert parameters.size is None


def test_parameters_reject_autobox_for_global_docking() -> None:
    with pytest.raises(ValueError, match="local_only"):
        VinaParameters(autobox=True)


def test_parameters_reject_box_with_autobox() -> None:
    with pytest.raises(ValueError, match="must be omitted"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            local_only=True,
            autobox=True,
        )


def test_parameters_reject_score_only_for_current_result_contract() -> None:
    with pytest.raises(ValueError, match="DockingResultIdentity"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            score_only=True,
        )


def test_parameters_reject_global_override_in_local_mode() -> None:
    with pytest.raises(ValueError, match="Global-search"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            local_only=True,
            exhaustiveness=16,
        )


def test_parameters_reject_nonzero_seed_for_local_only() -> None:
    with pytest.raises(ValueError, match="seed is not used"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            local_only=True,
            seed=42,
        )


def test_parameters_reject_cpu_for_non_docking_modes() -> None:
    with pytest.raises(ValueError, match="cpu is not used"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            local_only=True,
            cpu=2,
        )


def test_parameters_reject_nonzero_seed_for_randomize_only() -> None:
    with pytest.raises(ValueError, match="separate randomization seed"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            randomize_only=True,
            seed=42,
        )


@pytest.mark.parametrize(
    "parameters",
    [
        VinaParameters(center=_CENTER, size=_SIZE, seed=0, verbosity=1),
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            randomize_only=True,
            verbosity=1,
        ),
    ],
)
def test_parameters_require_visible_generated_seed(
    parameters: VinaParameters,
) -> None:
    assert parameters.verbosity > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"verbosity": 0},
        {"randomize_only": True, "verbosity": 0},
    ],
)
def test_parameters_reject_hidden_generated_seed(
    kwargs: dict[str, object],
) -> None:
    values: dict[str, object] = {"center": _CENTER, "size": _SIZE}
    values.update(kwargs)

    with pytest.raises(ValueError, match="recover it for provenance"):
        VinaParameters(**values)  # type: ignore[arg-type]


def test_parameters_reject_unbound_energy_without_score_only_path() -> None:
    with pytest.raises(ValueError, match="unbound_energy"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            unbound_energy=1.0,
        )


def test_parameters_reject_irrelevant_weight_family() -> None:
    with pytest.raises(ValueError, match="not applicable"):
        VinaParameters(
            center=_CENTER,
            size=_SIZE,
            scoring="vina",
            weight_vinardo_gauss1=-0.05,
        )


def test_execution_plan_rejects_duplicate_parameter_names(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="duplicate names"):
        VinaExecutionPlan(
            argv=("/usr/bin/vina",),
            output_path=tmp_path / "out.pdbqt",
            planned_parameters=(
                ExecutionParameter(name="cpu", value=1),
                ExecutionParameter(name="CPU", value=2),
            ),
        )


def test_plan_materializes_pyedel_defaults(tmp_path: Path) -> None:
    request = _request(tmp_path)
    parameters = _parameters()
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=_runtime(tmp_path),
    )

    assert _parameter(plan, "scoring") == "vina"
    assert _parameter(plan, "seed") == 0
    assert _parameter(plan, "cpu") == 1
    assert _parameter(plan, "exhaustiveness") == 1
    assert _parameter(plan, "max_evals") == 0
    assert _parameter(plan, "num_modes") == 9
    assert _parameter(plan, "min_rmsd") == 1.0
    assert _parameter(plan, "energy_range") == 3.0
    assert _parameter(plan, "spacing") == 0.375
    assert _parameter(plan, "verbosity") == 1
    names = {parameter.name for parameter in plan.planned_parameters}
    assert "score_only" not in names
    assert "local_only" not in names
    assert "randomize_only" not in names
    assert "autobox" not in names
    assert "no_refine" not in names
    assert "force_even_voxels" not in names
    cpu_index = plan.argv.index("--cpu")
    assert plan.argv[cpu_index + 1] == "1"


def test_plan_resolves_cpu_zero_to_runtime_worker_budget(tmp_path: Path) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(cpu=0, seed=42),
        runtime=_runtime(tmp_path, max_workers=6),
    )

    assert _parameter(plan, "cpu") == 6
    cpu_index = plan.argv.index("--cpu")
    assert plan.argv[cpu_index + 1] == "6"


def test_plan_preserves_explicit_cpu_within_runtime_budget(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(cpu=2, seed=42),
        runtime=_runtime(tmp_path, max_workers=4),
    )

    assert _parameter(plan, "cpu") == 2


def test_plan_rejects_cpu_above_runtime_worker_budget(tmp_path: Path) -> None:
    request = _request(tmp_path)

    with pytest.raises(ValueError, match="max_workers"):
        _adapter(tmp_path, request).plan(
            execution_id="DEXEC_000001",
            request=request,
            parameters=_parameters(cpu=4, seed=42),
            runtime=_runtime(tmp_path, max_workers=2),
        )


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("weight_gauss1", -0.035579),
        ("weight_gauss2", -0.005156),
        ("weight_repulsion", 0.840245),
        ("weight_hydrophobic", -0.035069),
        ("weight_hydrogen", -0.587439),
        ("weight_glue", 50.0),
        ("weight_rot", 0.05846),
    ],
)
def test_plan_materializes_only_vina_weight_defaults(
    name: str,
    expected: float,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert _parameter(plan, name) == expected


def test_plan_materializes_only_vinardo_weight_defaults(tmp_path: Path) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=VinaParameters(
            center=_CENTER,
            size=_SIZE,
            scoring="vinardo",
        ),
        runtime=_runtime(tmp_path),
    )

    names = {parameter.name for parameter in plan.planned_parameters}
    assert "weight_vinardo_gauss1" in names
    assert "weight_vinardo_rot" in names
    assert "weight_gauss1" not in names
    assert _parameter(plan, "weight_vinardo_gauss1") == -0.045


def test_plan_preserves_typed_weight_overrides(tmp_path: Path) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=VinaParameters(
            center=_CENTER,
            size=_SIZE,
            weight_hydrogen=-1.2,
            weight_glue=40.0,
        ),
        runtime=_runtime(tmp_path),
    )

    assert _parameter(plan, "weight_hydrogen") == -1.2
    assert _parameter(plan, "weight_glue") == 40.0
    index = plan.argv.index("--weight_hydrogen")
    assert plan.argv[index + 1] == "-1.2"


def test_plan_expands_box_vectors_into_cli_axes(tmp_path: Path) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert plan.argv[plan.argv.index("--center_x") + 1] == "15.19"
    assert plan.argv[plan.argv.index("--center_y") + 1] == "53.903"
    assert plan.argv[plan.argv.index("--center_z") + 1] == "16.917"
    assert plan.argv[plan.argv.index("--size_x") + 1] == "20"
    assert plan.argv[plan.argv.index("--size_y") + 1] == "20"
    assert plan.argv[plan.argv.index("--size_z") + 1] == "20"


def test_plan_omits_global_parameters_from_local_only_provenance(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=VinaParameters(local_only=True, autobox=True),
        runtime=_runtime(tmp_path),
    )

    names = {parameter.name for parameter in plan.planned_parameters}
    assert "cpu" not in names
    assert "seed" not in names
    assert "exhaustiveness" not in names
    assert "num_modes" not in names
    assert "energy_range" not in names
    assert "randomize_only" not in names
    assert _parameter(plan, "local_only") is True
    assert _parameter(plan, "autobox") is True
    assert "--cpu" not in plan.argv
    assert "--local_only" in plan.argv
    assert "--autobox" in plan.argv


def test_plan_omits_global_parameters_from_randomize_only_provenance(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=VinaParameters(
            center=_CENTER,
            size=_SIZE,
            randomize_only=True,
        ),
        runtime=_runtime(tmp_path),
    )

    names = {parameter.name for parameter in plan.planned_parameters}
    assert "cpu" not in names
    assert "seed" not in names
    assert "exhaustiveness" not in names
    assert "local_only" not in names
    assert _parameter(plan, "randomize_only") is True
    assert "--cpu" not in plan.argv
    assert "--randomize_only" in plan.argv


def test_plan_accepts_optional_flex_input(tmp_path: Path) -> None:
    request = _request(tmp_path, include_flex=True)
    plan = _adapter(tmp_path, request).plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert "--flex" in plan.argv
    assert plan.argv[plan.argv.index("--flex") + 1].endswith("flex.pdbqt")


def test_plan_rejects_missing_required_input_role(tmp_path: Path) -> None:
    request = DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=(
            DockingInputArtifact(
                role="receptor",
                path=tmp_path / "receptor.pdbqt",
            ),
        ),
    )

    with pytest.raises(ValueError, match="one receptor and one ligand"):
        _adapter(tmp_path, _request(tmp_path)).plan(
            execution_id="DEXEC_000001",
            request=request,
            parameters=_parameters(seed=42),
            runtime=_runtime(tmp_path),
        )


def test_plan_rejects_non_pdbqt_flex(tmp_path: Path) -> None:
    request = DockingExecutionRequest(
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
            DockingInputArtifact(
                role="flex",
                path=tmp_path / "flex.pdb",
            ),
        ),
    )

    with pytest.raises(ValueError, match="flex input"):
        _adapter(tmp_path, _request(tmp_path)).plan(
            execution_id="DEXEC_000001",
            request=request,
            parameters=_parameters(seed=42),
            runtime=_runtime(tmp_path),
        )


def test_dry_run_does_not_launch_process(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    adapter = _adapter(tmp_path, request)

    def fail_run(*args: object, **kwargs: object) -> None:
        raise AssertionError("subprocess.run must not be called")

    monkeypatch.setattr(subprocess, "run", fail_run)

    with pytest.raises(ValueError, match="use plan"):
        adapter.execute(
            execution_id="DEXEC_000001",
            request=request,
            parameters=_parameters(seed=42),
            runtime=_runtime(tmp_path, dry_run=True),
        )


def test_execute_maps_missing_executable_to_input_failure(tmp_path: Path) -> None:
    request = _request(tmp_path)

    def load_result(**_: object) -> DockingLoadedResult:
        return _loaded_result(request)

    adapter = VinaAdapter(
        executable=tmp_path / "missing-vina",
        version="1.2.7",
        result_loader=load_result,
    )

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.INPUT_VALIDATION
    assert outcome.failure.category == DockingFailureCategory.INVALID_INPUT


def test_execute_maps_timeout_to_explicit_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)

    def timeout(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="vina", timeout=30.0)

    monkeypatch.setattr(subprocess, "run", timeout)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.ENGINE_EXECUTION
    assert outcome.failure.category == DockingFailureCategory.TIMEOUT


def test_execute_maps_nonzero_exit_to_engine_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)

    def run_result(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return _completed(
            returncode=2,
            stderr="vina failed",
        )

    monkeypatch.setattr(
        subprocess,
        "run",
        run_result,
    )

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.category == DockingFailureCategory.ENGINE_ERROR
    assert outcome.provenance.exit_code == 2


def test_execute_requires_recoverable_generated_seed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)
    parameters = _parameters()

    def run_without_seed(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        plan = adapter.plan(
            execution_id="DEXEC_000001",
            request=request,
            parameters=parameters,
            runtime=_runtime(tmp_path),
        )
        plan.output_path.parent.mkdir(parents=True, exist_ok=True)
        plan.output_path.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed(stdout="Performing docking")

    monkeypatch.setattr(subprocess, "run", run_without_seed)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category == DockingFailureCategory.INVALID_OUTPUT


def test_execute_resolves_default_seed_into_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)
    parameters = _parameters()

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        plan = adapter.plan(
            execution_id="DEXEC_000001",
            request=request,
            parameters=parameters,
            runtime=_runtime(tmp_path),
        )
        plan.output_path.parent.mkdir(parents=True, exist_ok=True)
        plan.output_path.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed(
            stdout="Performing docking (random seed: 987654321)\n",
        )

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert 987654321 == next(
        parameter.value
        for parameter in outcome.provenance.parameters
        if parameter.name == "seed"
    )


def test_execute_preserves_explicit_seed_without_stdout_parsing(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)
    parameters = _parameters(seed=42)

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        plan = adapter.plan(
            execution_id="DEXEC_000001",
            request=request,
            parameters=parameters,
            runtime=_runtime(tmp_path),
        )
        plan.output_path.parent.mkdir(parents=True, exist_ok=True)
        plan.output_path.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert 42 == next(
        parameter.value
        for parameter in outcome.provenance.parameters
        if parameter.name == "seed"
    )


def test_execute_resolves_randomize_only_seed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)
    parameters = VinaParameters(
        center=_CENTER,
        size=_SIZE,
        randomize_only=True,
    )

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        plan = adapter.plan(
            execution_id="DEXEC_000001",
            request=request,
            parameters=parameters,
            runtime=_runtime(tmp_path),
        )
        plan.output_path.parent.mkdir(parents=True, exist_ok=True)
        plan.output_path.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed(
            stdout="Randomize conformation (random seed: -12345)\n",
        )

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert -12345 == next(
        parameter.value
        for parameter in outcome.provenance.parameters
        if parameter.name == "seed"
    )


def test_execute_maps_missing_output_to_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)

    def run_result(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return _completed(returncode=0)

    monkeypatch.setattr(
        subprocess,
        "run",
        run_result,
    )

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.category == DockingFailureCategory.MISSING_OUTPUT


def test_execute_maps_loader_error_to_parsing_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)

    executable = tmp_path / "vina"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    def loader(**kwargs: object) -> DockingLoadedResult:
        raise ValueError("bad Vina output")

    adapter = VinaAdapter(
        executable=executable,
        version="1.2.7",
        result_loader=loader,
    )

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.OUTPUT_PARSING
    assert outcome.failure.category == DockingFailureCategory.PARSING_ERROR


def test_execute_maps_context_error_to_output_validation_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)

    executable = tmp_path / "vina"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    def loader(**kwargs: object) -> DockingLoadedResult:
        raise VinaResultContextError("stale result context")

    adapter = VinaAdapter(
        executable=executable,
        version="1.2.7",
        result_loader=loader,
    )

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category == DockingFailureCategory.INVALID_OUTPUT
    assert "context" in (outcome.failure.message or "").casefold()


def test_execute_passes_provenance_input_digests_to_result_loader(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path, include_flex=True)
    _write_inputs(request)

    executable = tmp_path / "vina"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    captured: list[tuple[InputArtifactDigest, ...]] = []

    def loader(
        *,
        execution_id: str,
        output_path: Path,
        request: DockingExecutionRequest,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> DockingLoadedResult:
        captured.append(input_artifacts)
        return _loaded_result(request)

    adapter = VinaAdapter(
        executable=executable,
        version="1.2.7",
        result_loader=loader,
    )

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert captured == [outcome.provenance.input_artifacts]


def test_execute_transports_loaded_associated_artifacts_to_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)

    executable = tmp_path / "vina"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)
    artifact = AssociatedArtifactDigest(
        role="vina_result_context",
        sha256="c" * 64,
    )

    def load_result(**_: object) -> DockingLoadedResult:
        return _loaded_result(
            request,
            associated_artifacts=(artifact,),
        )

    adapter = VinaAdapter(
        executable=executable,
        version="1.2.7",
        result_loader=load_result,
    )

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert outcome.provenance.associated_artifacts == (artifact,)


def test_success_records_hashes_and_effective_parameters(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path, include_flex=True)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)
    parameters = _parameters(seed=42)

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert {artifact.role for artifact in outcome.provenance.input_artifacts} == {
        "receptor",
        "ligand",
        "flex",
    }
    assert all(
        len(artifact.sha256) == 64 for artifact in outcome.provenance.input_artifacts
    )
    assert (
        next(
            parameter.value
            for parameter in outcome.provenance.parameters
            if parameter.name == "scoring"
        )
        == "vina"
    )


def test_execute_binds_vinardo_score_terms_from_execution_provenance(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    executable = tmp_path / "vina"
    executable.write_text("#!/bin/sh\n", encoding="utf-8")
    executable.chmod(0o755)

    base_result = _result(request)
    base_pose = base_result.pose_results[0]
    loaded = DockingLoadedResult(
        result=DockingResultIdentity(
            result_id=base_result.result_id,
            compound=base_result.compound,
            receptor_state=base_result.receptor_state,
            pose_results=(
                DockingPoseResult(
                    pose=base_pose.pose,
                    scores=(
                        DockingScore(
                            term=DockingScoreTerm(
                                name="vina_affinity",
                                unit="kcal/mol",
                                direction=ScoreDirection.LOWER_IS_BETTER,
                            ),
                            value=-8.2,
                        ),
                    ),
                    rank=1,
                ),
            ),
        ),
    )

    def load_result(**_: object) -> DockingLoadedResult:
        return loaded

    adapter = VinaAdapter(
        executable=executable,
        version="1.2.7",
        result_loader=load_result,
    )

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42, scoring="vinardo"),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert (
        next(
            parameter.value
            for parameter in outcome.provenance.parameters
            if parameter.name == "scoring"
        )
        == "vinardo"
    )
    assert tuple(
        score.term.name for score in outcome.result.pose_results[0].scores
    ) == ("vinardo_affinity",)


def test_execute_passes_explicit_shell_false(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)
    captured: dict[str, object] = {}

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        captured.update(kwargs)
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed()

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert captured["shell"] is False


def test_execute_records_detected_engine_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request, version=None)

    def run_success(
        *args: object,
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        output = tmp_path / "output" / "DEXEC_000001_vina_out.pdbqt"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("MODEL\nENDMDL\n", encoding="utf-8")
        return _completed(version="1.2.7")

    monkeypatch.setattr(subprocess, "run", run_success)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionSuccess)
    assert outcome.provenance.engine.version == "1.2.7"


def test_execute_rejects_mismatched_engine_version(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request, version="1.2.6")

    def run_result(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return _completed(version="1.2.7")

    monkeypatch.setattr(
        subprocess,
        "run",
        run_result,
    )

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category == DockingFailureCategory.INVALID_OUTPUT
    assert outcome.provenance.engine.version == "1.2.7"


def test_execute_rejects_missing_engine_version_on_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)

    def run_result(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return _completed(version=None)

    monkeypatch.setattr(
        subprocess,
        "run",
        run_result,
    )

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.OUTPUT_VALIDATION
    assert outcome.failure.category == DockingFailureCategory.INVALID_OUTPUT


def test_execute_maps_input_hash_error_to_explicit_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)

    def fail_hash(path: Path) -> str:
        raise PermissionError(errno.EACCES, "cannot read input", path)

    monkeypatch.setattr(vina_module, "_sha256_file", fail_hash)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.INPUT_VALIDATION
    assert outcome.failure.category == DockingFailureCategory.INVALID_INPUT


def test_execute_maps_runtime_directory_exhaustion_to_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)
    work_root = tmp_path / "work"
    original_mkdir = Path.mkdir

    def fail_work_root(
        self: Path,
        mode: int = 0o777,
        parents: bool = False,
        exist_ok: bool = False,
    ) -> None:
        if self == work_root:
            raise OSError(errno.ENOSPC, "no space left on device")
        original_mkdir(self, mode=mode, parents=parents, exist_ok=exist_ok)

    monkeypatch.setattr(Path, "mkdir", fail_work_root)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.INPUT_VALIDATION
    assert outcome.failure.category == DockingFailureCategory.RESOURCE_EXHAUSTED


def test_execute_maps_process_resource_error_to_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    _write_inputs(request)
    adapter = _adapter(tmp_path, request)

    def fail_run(*args: object, **kwargs: object) -> None:
        raise OSError(errno.ENOMEM, "cannot allocate memory")

    monkeypatch.setattr(subprocess, "run", fail_run)

    outcome = adapter.execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_parameters(seed=42),
        runtime=_runtime(tmp_path),
    )

    assert isinstance(outcome, DockingExecutionFailure)
    assert outcome.failure.stage == DockingFailureStage.ENGINE_EXECUTION
    assert outcome.failure.category == DockingFailureCategory.RESOURCE_EXHAUSTED
