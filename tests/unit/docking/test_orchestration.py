"""Unit tests for pure docking-study planning and resume classification."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, dataclass
from pathlib import Path
from typing import cast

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
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
)
from pyedel.docking.orchestration import (
    DockingStudyItem,
    DockingStudyPlan,
    DockingStudyResumeState,
    classify_study_resume_state,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.results import DockingPoseResult, DockingResultIdentity
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.runs import RunIdentity, RunManifest


@dataclass(frozen=True, slots=True)
class _FakeParameters:
    seed: int = 1


def _compound(
    compound_id: str = "CMPD_000001",
) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=compound_id,
        preferred_name=f"ligand {compound_id}",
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


def _receptor_state(
    receptor_state_id: str = "RSTATE_000001",
    pdb_id: str = "1HCK",
) -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id=receptor_state_id,
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value=pdb_id,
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


def _request(
    tmp_path: Path,
    *,
    compound: CompoundIdentity | None = None,
    receptor_state: ReceptorStateIdentity | None = None,
) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=compound or _compound(),
        receptor_state=receptor_state or _receptor_state(),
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


def _engine(
    name: str = "AutoDock Vina",
    version: str = "1.2.7",
) -> DockingEngineIdentity:
    return DockingEngineIdentity(name=name, version=version)


def _item(
    tmp_path: Path,
    *,
    execution_id: str = "DEXEC_000001",
    request: DockingExecutionRequest | None = None,
    seed: int = 1,
    associated_artifacts: tuple[AssociatedArtifactDigest, ...] = (),
    retry_of_execution_id: str | None = None,
    retry_context_changed: bool = False,
) -> DockingStudyItem[_FakeParameters]:
    return DockingStudyItem(
        execution_id=execution_id,
        request=request or _request(tmp_path),
        parameters=_FakeParameters(seed=seed),
        associated_artifacts=associated_artifacts,
        retry_of_execution_id=retry_of_execution_id,
        retry_context_changed=retry_context_changed,
    )


def _plan(
    tmp_path: Path,
    *,
    run: RunIdentity | None = None,
    engine: DockingEngineIdentity | None = None,
    items: tuple[DockingStudyItem[_FakeParameters], ...] | None = None,
) -> DockingStudyPlan[_FakeParameters]:
    return DockingStudyPlan(
        run=run or RunIdentity(run_id="RUN_000001"),
        engine=engine or _engine(),
        items=items or (_item(tmp_path),),
    )


def _provenance(
    engine: DockingEngineIdentity | None = None,
) -> DockingExecutionProvenance:
    return DockingExecutionProvenance(engine=engine or _engine())


def _failure(
    *,
    execution_id: str,
    request: DockingExecutionRequest,
    engine: DockingEngineIdentity | None = None,
) -> DockingExecutionFailure:
    return DockingExecutionFailure(
        execution_id=execution_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        provenance=_provenance(engine),
        failure=DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=DockingFailureCategory.ENGINE_ERROR,
            message="Synthetic engine failure.",
        ),
    )


def _success(
    *,
    execution_id: str,
    request: DockingExecutionRequest,
    engine: DockingEngineIdentity | None = None,
) -> DockingExecutionSuccess:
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
                    x=0.0,
                    y=0.0,
                    z=0.0,
                ),
            ),
        ),
    )
    result = DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=request.compound,
        receptor_state=request.receptor_state,
        pose_results=(DockingPoseResult(pose=pose),),
    )
    return DockingExecutionSuccess(
        execution_id=execution_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        provenance=_provenance(engine),
        result=result,
    )


def test_study_item_preserves_execution_contracts(tmp_path: Path) -> None:
    artifact = AssociatedArtifactDigest(
        role="result_context",
        sha256="a" * 64,
    )
    request = _request(tmp_path)
    parameters = _FakeParameters(seed=7)

    item = DockingStudyItem(
        execution_id="DEXEC_000001",
        request=request,
        parameters=parameters,
        associated_artifacts=(artifact,),
    )

    assert item.execution_id == "DEXEC_000001"
    assert item.request is request
    assert item.parameters is parameters
    assert item.associated_artifacts == (artifact,)


@pytest.mark.parametrize(
    "execution_id",
    (
        "",
        "DEXEC_000000",
        "DEXEC_1",
        "DEXEC_000001 ",
        " DEXEC_000001",
        "dexec_000001",
        "RUN_000001",
    ),
)
def test_study_item_rejects_invalid_execution_id(
    tmp_path: Path,
    execution_id: str,
) -> None:
    with pytest.raises(ValueError):
        _item(tmp_path, execution_id=execution_id)


def test_study_item_rejects_non_string_execution_id(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        DockingStudyItem(
            execution_id=cast(str, 1),
            request=_request(tmp_path),
            parameters=_FakeParameters(),
        )


def test_study_item_rejects_wrong_request_contract(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DockingExecutionRequest"):
        DockingStudyItem(
            execution_id="DEXEC_000001",
            request=cast(DockingExecutionRequest, object()),
            parameters=_FakeParameters(),
        )


def test_study_item_requires_associated_artifact_tuple(
    tmp_path: Path,
) -> None:
    artifact = AssociatedArtifactDigest(
        role="result_context",
        sha256="a" * 64,
    )

    with pytest.raises(ValueError, match="must be a tuple"):
        DockingStudyItem(
            execution_id="DEXEC_000001",
            request=_request(tmp_path),
            parameters=_FakeParameters(),
            associated_artifacts=cast(
                tuple[AssociatedArtifactDigest, ...],
                [artifact],
            ),
        )


def test_study_item_rejects_invalid_associated_artifact_member(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="AssociatedArtifactDigest"):
        DockingStudyItem(
            execution_id="DEXEC_000001",
            request=_request(tmp_path),
            parameters=_FakeParameters(),
            associated_artifacts=cast(
                tuple[AssociatedArtifactDigest, ...],
                (object(),),
            ),
        )


def test_study_item_leaves_duplicate_artifact_policy_to_preflight(
    tmp_path: Path,
) -> None:
    artifact = AssociatedArtifactDigest(
        role="result_context",
        sha256="a" * 64,
    )

    item = _item(
        tmp_path,
        associated_artifacts=(artifact, artifact),
    )

    assert item.associated_artifacts == (artifact, artifact)


def test_study_item_is_immutable(tmp_path: Path) -> None:
    item = _item(tmp_path)

    with pytest.raises(FrozenInstanceError):
        item.execution_id = "DEXEC_000002"  # type: ignore[misc]


def test_study_plan_preserves_run_engine_and_order(tmp_path: Path) -> None:
    first = _item(tmp_path, execution_id="DEXEC_000003")
    second = _item(tmp_path, execution_id="DEXEC_000001")
    engine = _engine()
    run = RunIdentity(run_id="RUN_000001")

    plan = DockingStudyPlan(
        run=run,
        engine=engine,
        items=(first, second),
    )

    assert plan.run is run
    assert plan.engine is engine
    assert plan.items == (first, second)


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("run", object()),
        ("engine", object()),
    ),
)
def test_study_plan_rejects_wrong_identity_contracts(
    tmp_path: Path,
    field_name: str,
    value: object,
) -> None:
    values: dict[str, object] = {
        "run": RunIdentity(run_id="RUN_000001"),
        "engine": _engine(),
    }
    values[field_name] = value

    with pytest.raises(ValueError):
        DockingStudyPlan(
            run=cast(RunIdentity, values["run"]),
            engine=cast(DockingEngineIdentity, values["engine"]),
            items=(_item(tmp_path),),
        )


def test_study_plan_requires_item_tuple(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="items must be a tuple"):
        DockingStudyPlan(
            run=RunIdentity(run_id="RUN_000001"),
            engine=_engine(),
            items=cast(
                tuple[DockingStudyItem[_FakeParameters], ...],
                [_item(tmp_path)],
            ),
        )


def test_study_plan_rejects_empty_items() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        DockingStudyPlan[_FakeParameters](
            run=RunIdentity(run_id="RUN_000001"),
            engine=_engine(),
            items=(),
        )


def test_study_plan_rejects_invalid_item_member(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DockingStudyItem"):
        DockingStudyPlan(
            run=RunIdentity(run_id="RUN_000001"),
            engine=_engine(),
            items=cast(
                tuple[DockingStudyItem[_FakeParameters], ...],
                (object(),),
            ),
        )


def test_study_plan_rejects_duplicate_execution_ids(tmp_path: Path) -> None:
    first = _item(tmp_path, execution_id="DEXEC_000001", seed=1)
    second = _item(tmp_path, execution_id="DEXEC_000001", seed=2)

    with pytest.raises(ValueError, match="duplicate execution IDs"):
        _plan(tmp_path, items=(first, second))


def test_study_plan_allows_scientific_replicates_with_distinct_ids(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    first = _item(
        tmp_path,
        execution_id="DEXEC_000001",
        request=request,
        seed=11,
    )
    second = _item(
        tmp_path,
        execution_id="DEXEC_000002",
        request=request,
        seed=29,
    )

    plan = _plan(tmp_path, items=(first, second))

    assert plan.items[0].request == plan.items[1].request
    assert plan.items[0].parameters != plan.items[1].parameters


def test_study_plan_is_immutable(tmp_path: Path) -> None:
    plan = _plan(tmp_path)

    with pytest.raises(FrozenInstanceError):
        plan.items = ()  # type: ignore[misc]


def test_resume_state_accepts_disjoint_groups(tmp_path: Path) -> None:
    pending = _item(tmp_path, execution_id="DEXEC_000001")
    succeeded = _item(tmp_path, execution_id="DEXEC_000002")
    failed = _item(tmp_path, execution_id="DEXEC_000003")

    state = DockingStudyResumeState(
        pending=(pending,),
        succeeded=(succeeded,),
        failed=(failed,),
    )

    assert state.pending == (pending,)
    assert state.succeeded == (succeeded,)
    assert state.failed == (failed,)


def test_resume_state_requires_tuple_groups(tmp_path: Path) -> None:
    item = _item(tmp_path)

    with pytest.raises(ValueError, match="must all be tuples"):
        DockingStudyResumeState(
            pending=cast(tuple[DockingStudyItem[_FakeParameters], ...], [item]),
        )


def test_resume_state_rejects_invalid_member(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="DockingStudyItem"):
        DockingStudyResumeState(
            pending=cast(
                tuple[DockingStudyItem[_FakeParameters], ...],
                (object(),),
            ),
        )


def test_resume_state_rejects_item_in_multiple_groups(tmp_path: Path) -> None:
    item = _item(tmp_path)

    with pytest.raises(ValueError, match="more than one"):
        DockingStudyResumeState(
            pending=(item,),
            failed=(item,),
        )


def test_resume_state_is_immutable(tmp_path: Path) -> None:
    state = DockingStudyResumeState(
        pending=(_item(tmp_path),),
    )

    with pytest.raises(FrozenInstanceError):
        state.pending = ()  # type: ignore[misc]


def test_classification_marks_absent_execution_as_pending(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))

    state = classify_study_resume_state(
        plan=plan,
        manifest=RunManifest(run=plan.run),
    )

    assert state.pending == (item,)
    assert state.succeeded == ()
    assert state.failed == ()


def test_classification_marks_success_without_reexecution(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))
    success = _success(
        execution_id=item.execution_id,
        request=item.request,
    )

    state = classify_study_resume_state(
        plan=plan,
        manifest=RunManifest(run=plan.run, executions=(success,)),
    )

    assert state.pending == ()
    assert state.succeeded == (item,)
    assert state.failed == ()


def test_classification_keeps_failure_distinct_from_pending(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))
    failure = _failure(
        execution_id=item.execution_id,
        request=item.request,
    )

    state = classify_study_resume_state(
        plan=plan,
        manifest=RunManifest(run=plan.run, executions=(failure,)),
    )

    assert state.pending == ()
    assert state.succeeded == ()
    assert state.failed == (item,)


def test_classification_partitions_mixed_study_and_preserves_order(
    tmp_path: Path,
) -> None:
    items = tuple(
        _item(tmp_path, execution_id=execution_id)
        for execution_id in (
            "DEXEC_000005",
            "DEXEC_000003",
            "DEXEC_000004",
            "DEXEC_000001",
            "DEXEC_000002",
        )
    )
    plan = _plan(tmp_path, items=items)
    outcomes = (
        _failure(
            execution_id="DEXEC_000003",
            request=items[1].request,
        ),
        _success(
            execution_id="DEXEC_000001",
            request=items[3].request,
        ),
        _success(
            execution_id="DEXEC_000005",
            request=items[0].request,
        ),
    )

    state = classify_study_resume_state(
        plan=plan,
        manifest=RunManifest(run=plan.run, executions=outcomes),
    )

    assert tuple(map(lambda item: item.execution_id, state.pending)) == (
        "DEXEC_000004",
        "DEXEC_000002",
    )
    assert tuple(map(lambda item: item.execution_id, state.succeeded)) == (
        "DEXEC_000005",
        "DEXEC_000001",
    )
    assert tuple(map(lambda item: item.execution_id, state.failed)) == ("DEXEC_000003",)


def test_classification_ignores_manifest_outcomes_from_other_studys(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path, execution_id="DEXEC_000001")
    plan = _plan(tmp_path, items=(item,))
    other_request = _request(
        tmp_path,
        compound=_compound("CMPD_000002"),
    )
    unrelated = _failure(
        execution_id="DEXEC_000999",
        request=other_request,
        engine=DockingEngineIdentity(name="AutoDock4", version="4.2.6"),
    )

    state = classify_study_resume_state(
        plan=plan,
        manifest=RunManifest(run=plan.run, executions=(unrelated,)),
    )

    assert state.pending == (item,)


def test_classification_rejects_different_run_manifest(tmp_path: Path) -> None:
    plan = _plan(tmp_path)

    with pytest.raises(ValueError, match="run identity"):
        classify_study_resume_state(
            plan=plan,
            manifest=RunManifest(run=RunIdentity(run_id="RUN_000002")),
        )


@pytest.mark.parametrize(
    ("plan", "manifest"),
    (
        (object(), RunManifest(run=RunIdentity(run_id="RUN_000001"))),
        (
            None,
            object(),
        ),
    ),
)
def test_classification_rejects_wrong_top_level_contracts(
    tmp_path: Path,
    plan: object | None,
    manifest: object,
) -> None:
    actual_plan: object = plan if plan is not None else _plan(tmp_path)

    with pytest.raises(ValueError):
        classify_study_resume_state(
            plan=cast(DockingStudyPlan[_FakeParameters], actual_plan),
            manifest=cast(RunManifest, manifest),
        )


def test_classification_rejects_execution_id_compound_collision(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))
    wrong_request = _request(
        tmp_path,
        compound=_compound("CMPD_000002"),
    )
    collision = _failure(
        execution_id=item.execution_id,
        request=wrong_request,
    )

    with pytest.raises(ValueError, match="compound identity"):
        classify_study_resume_state(
            plan=plan,
            manifest=RunManifest(run=plan.run, executions=(collision,)),
        )


def test_classification_rejects_execution_id_receptor_collision(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))
    wrong_request = _request(
        tmp_path,
        receptor_state=_receptor_state("RSTATE_000002", "2HCK"),
    )
    collision = _failure(
        execution_id=item.execution_id,
        request=wrong_request,
    )

    with pytest.raises(ValueError, match="receptor-state identity"):
        classify_study_resume_state(
            plan=plan,
            manifest=RunManifest(run=plan.run, executions=(collision,)),
        )


def test_classification_rejects_execution_id_engine_collision(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(tmp_path, items=(item,))
    collision = _failure(
        execution_id=item.execution_id,
        request=item.request,
        engine=DockingEngineIdentity(name="AutoDock4", version="4.2.6"),
    )

    with pytest.raises(ValueError, match="engine identity"):
        classify_study_resume_state(
            plan=plan,
            manifest=RunManifest(run=plan.run, executions=(collision,)),
        )


def test_classification_preserves_associated_artifacts_on_pending_item(
    tmp_path: Path,
) -> None:
    artifact = AssociatedArtifactDigest(
        role="result_context",
        sha256="b" * 64,
    )
    item = _item(tmp_path, associated_artifacts=(artifact,))
    plan = _plan(tmp_path, items=(item,))

    state = classify_study_resume_state(
        plan=plan,
        manifest=RunManifest(run=plan.run),
    )

    assert state.pending[0].associated_artifacts == (artifact,)


def test_classification_is_deterministic_for_equal_inputs(
    tmp_path: Path,
) -> None:
    first = _item(tmp_path, execution_id="DEXEC_000001")
    second = _item(tmp_path, execution_id="DEXEC_000002")
    plan = _plan(tmp_path, items=(first, second))
    manifest = RunManifest(
        run=plan.run,
        executions=(
            _success(
                execution_id=first.execution_id,
                request=first.request,
            ),
        ),
    )

    first_state = classify_study_resume_state(
        plan=plan,
        manifest=manifest,
    )
    second_state = classify_study_resume_state(
        plan=plan,
        manifest=manifest,
    )

    assert first_state == second_state


def test_classification_accepts_observed_version_when_plan_version_is_open(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(
        tmp_path,
        engine=DockingEngineIdentity(name="AutoDock Vina", version=None),
        items=(item,),
    )
    success = _success(
        execution_id=item.execution_id,
        request=item.request,
        engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.7"),
    )

    state = classify_study_resume_state(
        plan=plan,
        manifest=RunManifest(run=plan.run, executions=(success,)),
    )

    assert state.succeeded == (item,)


def test_classification_rejects_observed_version_mismatch_when_plan_is_pinned(
    tmp_path: Path,
) -> None:
    item = _item(tmp_path)
    plan = _plan(
        tmp_path,
        engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.7"),
        items=(item,),
    )
    collision = _failure(
        execution_id=item.execution_id,
        request=item.request,
        engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.6"),
    )

    with pytest.raises(ValueError, match="engine identity"):
        classify_study_resume_state(
            plan=plan,
            manifest=RunManifest(run=plan.run, executions=(collision,)),
        )


def test_study_item_preserves_explicit_retry_intent(tmp_path: Path) -> None:
    item = _item(
        tmp_path,
        execution_id="DEXEC_000002",
        retry_of_execution_id="DEXEC_000001",
        retry_context_changed=True,
    )

    assert item.retry_of_execution_id == "DEXEC_000001"
    assert item.retry_context_changed is True


def test_study_item_rejects_self_retry(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must not retry itself"):
        _item(
            tmp_path,
            execution_id="DEXEC_000001",
            retry_of_execution_id="DEXEC_000001",
        )


@pytest.mark.parametrize(
    "retry_of_execution_id",
    ["", "DEXEC_000000", "DEXEC_1", " DEXEC_000001"],
)
def test_study_item_rejects_invalid_retry_source_identity(
    tmp_path: Path,
    retry_of_execution_id: str,
) -> None:
    with pytest.raises(ValueError):
        _item(
            tmp_path,
            execution_id="DEXEC_000002",
            retry_of_execution_id=retry_of_execution_id,
        )


def test_study_item_rejects_context_change_without_retry_source(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="requires retry_of_execution_id"):
        _item(tmp_path, retry_context_changed=True)


def test_study_item_requires_boolean_retry_context_flag(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be a bool"):
        DockingStudyItem(
            execution_id="DEXEC_000002",
            request=_request(tmp_path),
            parameters=_FakeParameters(seed=2),
            retry_of_execution_id="DEXEC_000001",
            retry_context_changed=cast(bool, "yes"),
        )
