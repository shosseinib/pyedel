"""Deterministic end-to-end recovery fixture for Phase 4.5."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from pyedel.config import ExecutionPolicy, ResourceBudget, RuntimeConfig, RuntimePaths
from pyedel.data import (
    CompoundIdentity,
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.docking import (
    AssociatedArtifactDigest,
    CoordinateFrameIdentity,
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionProvenance,
    DockingExecutionRequest,
    DockingExecutionSuccess,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
    DockingInputArtifact,
    DockingPreflightResult,
    DockingPoseResult,
    DockingResultIdentity,
    DockingScore,
    DockingScoreTerm,
    DockingStudyItem,
    DockingStudyPlan,
    ExecutionParameter,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
    ScoreDirection,
    accumulate_study_manifest,
    classify_study_resume_state,
    create_retry_study_item,
    execute_docking_study,
)
from pyedel.features import project_vina_affinity
from pyedel.receptors import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.run_manifest_io import (
    load_run_manifest,
    render_run_manifest,
    write_run_manifest,
)
from pyedel.runs import RunIdentity, RunManifest


pytestmark = pytest.mark.deterministic


@dataclass(frozen=True, slots=True)
class _FixtureParameters:
    seed: int


@dataclass(frozen=True, slots=True)
class _RecoverySnapshot:
    rendered_manifest: str
    failed_execution_ids: tuple[str, ...]
    succeeded_execution_ids: tuple[str, ...]
    pending_execution_ids: tuple[str, ...]
    retry_source_execution_id: str | None
    feature_ids: tuple[str, ...]
    feature_values: tuple[float, ...]
    feature_execution_id: str | None
    feature_result_id: str | None


class _DeterministicRecoveryAdapter:
    @property
    def engine(self) -> DockingEngineIdentity:
        return DockingEngineIdentity(name="AutoDock Vina", version="1.2.7")

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _FixtureParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        del runtime
        provenance = DockingExecutionProvenance(
            engine=self.engine,
            parameters=(
                ExecutionParameter(name="seed", value=parameters.seed),
                ExecutionParameter(name="scoring", value="vina"),
            ),
        )
        if execution_id == "DEXEC_000001":
            return DockingExecutionFailure(
                execution_id=execution_id,
                compound=request.compound,
                receptor_state=request.receptor_state,
                provenance=provenance,
                failure=DockingFailure(
                    stage=DockingFailureStage.ENGINE_EXECUTION,
                    category=DockingFailureCategory.TIMEOUT,
                    message="Deterministic Phase 4.5 timeout fixture.",
                ),
            )
        return DockingExecutionSuccess(
            execution_id=execution_id,
            compound=request.compound,
            receptor_state=request.receptor_state,
            provenance=provenance,
            result=_result(request),
        )


def _accepted_preflight(
    *,
    request: DockingExecutionRequest,
    associated_artifacts: tuple[AssociatedArtifactDigest, ...],
) -> DockingPreflightResult:
    del request, associated_artifacts
    return DockingPreflightResult(accepted=True)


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
                namespace="fixture_structure",
                value="phase4_5_receptor_1",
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


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="phase4-5-fixture-ligand",
    )


def _request(root: Path) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=(
            DockingInputArtifact(
                role="receptor",
                path=root / "receptor.pdbqt",
            ),
            DockingInputArtifact(
                role="ligand",
                path=root / "ligand.pdbqt",
            ),
        ),
    )


def _result(request: DockingExecutionRequest) -> DockingResultIdentity:
    geometry = PoseGeometry(
        coordinate_frame=CoordinateFrameIdentity(
            frame_id="CFRAME_000001",
            description="Phase 4.5 deterministic fixture frame",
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
    )
    pose = PoseIdentity(
        pose_id="POSE_000001",
        compound=request.compound,
        receptor_state=request.receptor_state,
        geometry=geometry,
    )
    return DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=request.compound,
        receptor_state=request.receptor_state,
        pose_results=(
            DockingPoseResult(
                pose=pose,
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
    )


def _runtime(root: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=root / "work",
            output_root=root / "output",
        ),
        resources=ResourceBudget(
            max_workers=1,
            max_external_processes=1,
        ),
        execution=ExecutionPolicy(dry_run=False),
    )


def _workflow(root: Path) -> _RecoverySnapshot:
    root.mkdir(parents=True, exist_ok=True)
    request = _request(root)
    adapter = _DeterministicRecoveryAdapter()
    source = DockingStudyItem(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_FixtureParameters(seed=41),
    )
    run = RunIdentity(run_id="RUN_000045")
    initial_plan = DockingStudyPlan(
        run=run,
        engine=adapter.engine,
        items=(source,),
    )
    initial_manifest = RunManifest(run=run)
    first_result = execute_docking_study(
        plan=initial_plan,
        manifest=initial_manifest,
        validator=_accepted_preflight,
        adapter=adapter,
        runtime=_runtime(root),
    )
    failed_manifest = accumulate_study_manifest(
        plan=initial_plan,
        manifest=initial_manifest,
        result=first_result,
    )
    failed_path = root / "failed_manifest.json"
    write_run_manifest(failed_path, failed_manifest)
    failed_loaded = load_run_manifest(failed_path)
    source_failure = failed_loaded.executions[0]
    assert isinstance(source_failure, DockingExecutionFailure)

    retry = create_retry_study_item(
        source_item=source,
        source_failure=source_failure,
        execution_id="DEXEC_000002",
        request=request,
        parameters=_FixtureParameters(seed=42),
    )
    retry_plan = DockingStudyPlan(
        run=run,
        engine=adapter.engine,
        items=(source, retry),
    )
    retry_result = execute_docking_study(
        plan=retry_plan,
        manifest=failed_loaded,
        validator=_accepted_preflight,
        adapter=adapter,
        runtime=_runtime(root),
    )
    final_manifest = accumulate_study_manifest(
        plan=retry_plan,
        manifest=failed_loaded,
        result=retry_result,
    )
    final_path = root / "final_manifest.json"
    write_run_manifest(final_path, final_manifest)
    loaded = load_run_manifest(final_path)
    resume = classify_study_resume_state(plan=retry_plan, manifest=loaded)

    retry_success = loaded.executions[-1]
    assert isinstance(retry_success, DockingExecutionSuccess)
    structural = project_vina_affinity(retry_success)

    return _RecoverySnapshot(
        rendered_manifest=render_run_manifest(loaded),
        failed_execution_ids=tuple(item.execution_id for item in resume.failed),
        succeeded_execution_ids=tuple(item.execution_id for item in resume.succeeded),
        pending_execution_ids=tuple(item.execution_id for item in resume.pending),
        retry_source_execution_id=retry_success.provenance.retry_of_execution_id,
        feature_ids=tuple(term.feature_id for term in structural.schema.terms),
        feature_values=tuple(map(float, structural.values)),
        feature_execution_id=structural.provenance.execution_id,
        feature_result_id=structural.provenance.result_id,
    )


def test_failure_retry_persistence_and_projection_are_deterministic(
    tmp_path: Path,
) -> None:
    first = _workflow(tmp_path / "first")
    second = _workflow(tmp_path / "second")

    assert first == second
    assert first.failed_execution_ids == ("DEXEC_000001",)
    assert first.succeeded_execution_ids == ("DEXEC_000002",)
    assert first.pending_execution_ids == ()
    assert first.retry_source_execution_id == "DEXEC_000001"
    assert first.feature_values == (-8.2,)
    assert first.feature_execution_id == "DEXEC_000002"
    assert first.feature_result_id == "DRESULT_000001"
