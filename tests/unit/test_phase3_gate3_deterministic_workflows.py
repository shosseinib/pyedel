"""Protocol-level deterministic workflow witnesses for Phase 3 exit Gate 3."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

import numpy as np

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
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionProvenance,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
    DockingInputArtifact,
    DockingStudyItem,
    DockingStudyPlan,
    ExecutionParameter,
    accumulate_study_manifest,
    classify_retry_disposition,
    classify_study_resume_state,
    execute_docking_study,
)
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.preflight import DockingPreflightResult
from pyedel.evaluation import (
    CompoundGrouping,
    EvaluationCell,
    EvaluationInformation,
    EvaluationLearningMode,
    FoldScore,
    GroupingAxis,
    GroupingConstraint,
    MetricDirection,
    FoldGainDecomposition,
    MetricSpec,
    NestedEvaluationPlan,
    build_grouped_fold_plan,
    build_nested_evaluation_plan,
    decompose_fold_scores,
)
from pyedel.features import (
    FoundationLigandValues,
    FoundationReceptorRecord,
    FoundationReceptorValues,
    build_early_fusion_view,
    build_ligand_only_view,
    project_supplied_foundation_representation,
)
from pyedel.modeling import (
    DecisionTreeRegressorFactory,
    FoldPlan,
    LearnerCandidate,
    RegressionTarget,
    build_oof_predictions,
    fit_super_learner,
    materialize_modeling_matrix,
)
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
class _ExecutionSnapshot:
    rendered_manifest: str
    execution_ids: tuple[str, ...]
    parameter_bindings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ModelingSnapshot:
    outer_plan: FoldPlan
    nested_plan: NestedEvaluationPlan
    oof_compound_ids: tuple[str, ...]
    oof_values: tuple[tuple[float, ...], ...]
    weights: tuple[float, ...]
    gains: FoldGainDecomposition


class _DeterministicFailureAdapter:
    @property
    def engine(self) -> DockingEngineIdentity:
        return DockingEngineIdentity(name="FixtureDock", version="1.0")

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _FixtureParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionFailure:
        del runtime
        return DockingExecutionFailure(
            execution_id=execution_id,
            compound=request.compound,
            receptor_state=request.receptor_state,
            provenance=DockingExecutionProvenance(
                engine=self.engine,
                parameters=(ExecutionParameter(name="seed", value=parameters.seed),),
            ),
            failure=DockingFailure(
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.TIMEOUT,
                message="Deterministic fixture timeout.",
            ),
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
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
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
                value="gate3_receptor_1",
            ),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _compounds() -> tuple[CompoundIdentity, ...]:
    return tuple(
        CompoundIdentity(
            compound_id=f"CMPD_{serial:06d}",
            preferred_name=f"gate3-fixture-{serial}",
        )
        for serial in range(1, 7)
    )


def _execution_protocol(tmp_path: Path) -> _ExecutionSnapshot:
    tmp_path.mkdir(parents=True, exist_ok=True)
    receptor_state = _receptor_state()
    items = tuple(
        DockingStudyItem(
            execution_id=f"DEXEC_{serial:06d}",
            request=DockingExecutionRequest(
                compound=compound,
                receptor_state=receptor_state,
                inputs=(
                    DockingInputArtifact(
                        role="receptor",
                        path=tmp_path / f"receptor-{serial}.pdbqt",
                    ),
                    DockingInputArtifact(
                        role="ligand",
                        path=tmp_path / f"ligand-{serial}.pdbqt",
                    ),
                ),
            ),
            parameters=_FixtureParameters(seed=100 + serial),
        )
        for serial, compound in enumerate(_compounds()[:2], start=1)
    )
    plan = DockingStudyPlan(
        run=RunIdentity(run_id="RUN_000001"),
        engine=DockingEngineIdentity(name="FixtureDock", version="1.0"),
        items=items,
    )
    manifest = RunManifest(run=plan.run)
    runtime = RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(max_workers=2, max_external_processes=2),
        execution=ExecutionPolicy(dry_run=False),
    )
    result = execute_docking_study(
        plan=plan,
        manifest=manifest,
        validator=_accepted_preflight,
        adapter=_DeterministicFailureAdapter(),
        runtime=runtime,
    )
    accumulated = accumulate_study_manifest(plan=plan, manifest=manifest, result=result)
    rendered = render_run_manifest(accumulated)
    path = tmp_path / "manifest.json"
    write_run_manifest(path, accumulated)
    loaded = load_run_manifest(path)
    resume = classify_study_resume_state(plan=plan, manifest=loaded)

    assert render_run_manifest(loaded) == rendered
    assert tuple(record.item.execution_id for record in result.records) == (
        "DEXEC_000001",
        "DEXEC_000002",
    )
    assert resume.pending == ()
    assert resume.succeeded == ()
    assert resume.failed == items
    assert all(
        classify_retry_disposition(execution).value == "retry_eligible"
        for execution in loaded.executions
        if isinstance(execution, DockingExecutionFailure)
    )

    return _ExecutionSnapshot(
        rendered_manifest=rendered,
        execution_ids=tuple(execution.execution_id for execution in loaded.executions),
        parameter_bindings=tuple(
            parameter.name + "=" + str(parameter.value)
            for execution in loaded.executions
            for parameter in execution.provenance.parameters
        ),
    )


def _groupings(
    compounds: tuple[CompoundIdentity, ...],
) -> tuple[CompoundGrouping, ...]:
    return tuple(
        CompoundGrouping(
            compound=compound,
            constraints=(
                GroupingConstraint(
                    axis=GroupingAxis.CANONICAL_PARENT,
                    group_id=f"fixture_parent_{(index - 1) // 2 + 1}",
                ),
            ),
        )
        for index, compound in enumerate(compounds, start=1)
    )


def _matched_scores(
    test_compounds: tuple[CompoundIdentity, ...],
) -> tuple[FoldScore, ...]:
    metric = MetricSpec(
        metric_id="fixture_rmse",
        direction=MetricDirection.LOWER_IS_BETTER,
        unit="fixture",
        description="Contract-only deterministic fixture metric.",
    )
    cells = (
        EvaluationCell(
            information=EvaluationInformation.LIGAND_ONLY,
            learning=EvaluationLearningMode.SINGLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_ONLY,
            learning=EvaluationLearningMode.ENSEMBLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            learning=EvaluationLearningMode.SINGLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            learning=EvaluationLearningMode.ENSEMBLE,
        ),
    )
    return tuple(
        FoldScore(
            outer_fold_id="fold_01",
            target_id="fixture_affinity",
            metric=metric,
            cell=cell,
            test_compounds=test_compounds,
            value=value,
        )
        for cell, value in zip(cells, (1.00, 0.90, 0.80, 0.65), strict=True)
    )


def _modeling_protocol() -> _ModelingSnapshot:
    compounds = _compounds()
    receptor_state = _receptor_state()
    representations = tuple(
        project_supplied_foundation_representation(
            compound=compound,
            ligand_values=FoundationLigandValues(
                molecular_weight=300.0 + serial,
                alogp=1.0 + serial / 10.0,
                polar_surface_area=50.0 + serial,
                hydrogen_bond_acceptor_count=serial % 4 + 1,
                hydrogen_bond_donor_count=serial % 2,
                rotatable_bond_count=serial % 3 + 1,
                aromatic_ring_count=1,
                heavy_atom_count=20 + serial,
            ),
            receptor_records=(
                FoundationReceptorRecord(
                    receptor_state=receptor_state,
                    values=FoundationReceptorValues(
                        vdw_hbond_desolv_energy=-7.0 - serial / 10.0,
                        electrostatic_energy=-1.0 - serial / 20.0,
                        torsional_free_energy=0.5 + serial / 100.0,
                        final_total_internal_energy=-0.2 - serial / 50.0,
                    ),
                ),
            ),
            source_reference="gate3-deterministic-fixture",
        )
        for serial, compound in enumerate(compounds, start=1)
    )
    ligand_vectors = tuple(map(build_ligand_only_view, representations))
    structural_vectors = tuple(map(build_early_fusion_view, representations))
    ligand_matrix = materialize_modeling_matrix(ligand_vectors)
    structural_matrix = materialize_modeling_matrix(structural_vectors)
    target = RegressionTarget(
        target_id="fixture_affinity",
        compounds=tuple(reversed(compounds)),
        values=tuple(float(serial) for serial in reversed(range(1, 7))),
        unit="fixture",
        description="Synthetic deterministic identity-alignment target.",
    )
    groupings = _groupings(compounds)
    outer_plan = build_grouped_fold_plan(
        groupings,
        n_splits=3,
        seed=17,
        plan_id="gate3_outer",
    )
    inner_plans = tuple(
        build_grouped_fold_plan(
            tuple(
                grouping
                for grouping in groupings
                if grouping.compound in outer_fold.training_compounds
            ),
            n_splits=2,
            seed=17 + index,
            plan_id=f"gate3_inner_{index}",
        )
        for index, outer_fold in enumerate(outer_plan.folds, start=1)
    )
    nested = build_nested_evaluation_plan(
        plan_id="gate3_nested",
        outer_plan=outer_plan,
        inner_plans=inner_plans,
    )
    candidates = (
        LearnerCandidate(
            candidate_id="ligand_tree",
            matrix=ligand_matrix,
            factory=DecisionTreeRegressorFactory(max_depth=2),
        ),
        LearnerCandidate(
            candidate_id="structural_tree",
            matrix=structural_matrix,
            factory=DecisionTreeRegressorFactory(max_depth=2),
        ),
    )
    oof = build_oof_predictions(candidates, target, outer_plan, seed=23)
    super_learner = fit_super_learner(candidates, target, outer_plan, seed=23)
    gains = decompose_fold_scores(
        _matched_scores(outer_plan.folds[0].validation_compounds)
    )

    assert ligand_matrix.coordinate_ids != structural_matrix.coordinate_ids
    assert ligand_matrix.compounds == structural_matrix.compounds
    assert all(
        {
            compound.compound_id
            for inner_fold in nested_fold.inner_plan.folds
            for compound in (
                *inner_fold.training_compounds,
                *inner_fold.validation_compounds,
            )
        }
        == {
            compound.compound_id
            for compound in nested_fold.outer_fold.training_compounds
        }
        for nested_fold in nested.folds
    )

    return _ModelingSnapshot(
        outer_plan=outer_plan,
        nested_plan=nested,
        oof_compound_ids=tuple(compound.compound_id for compound in oof.compounds),
        oof_values=tuple(tuple(map(float, row)) for row in oof.values.tolist()),
        weights=super_learner.weights,
        gains=gains,
    )


def test_fixture_scale_execution_provenance_and_persistence_are_deterministic(
    tmp_path: Path,
) -> None:
    first = _execution_protocol(tmp_path / "first")
    second = _execution_protocol(tmp_path / "second")

    assert first == second


def test_fixture_scale_modeling_and_evaluation_are_deterministic() -> None:
    first = _modeling_protocol()
    second = _modeling_protocol()

    assert first.outer_plan == second.outer_plan
    assert first.nested_plan == second.nested_plan
    assert first.oof_compound_ids == second.oof_compound_ids
    assert np.array_equal(
        np.asarray(first.oof_values),
        np.asarray(second.oof_values),
    )
    assert first.weights == second.weights
    assert first.gains == second.gains
