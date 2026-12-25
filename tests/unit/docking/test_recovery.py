"""Unit tests for explicit docking retry/recovery policy and planning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
)
from pyedel.docking.orchestration import DockingStudyItem, DockingStudyPlan
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.recovery import (
    DockingRetryDisposition,
    classify_retry_disposition,
    create_retry_study_item,
    validate_study_retry_requests,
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


def _compound(serial: int = 1) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand {serial}",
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


def _receptor_state(serial: int = 1) -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id=f"RSTATE_{serial:06d}",
        construct=ConstructIdentity(
            construct_id=f"CONSTRUCT_{serial:06d}",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value=f"{serial:04d}",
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


def _request(tmp_path: Path, serial: int = 1) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=_compound(serial),
        receptor_state=_receptor_state(serial),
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
    )


def _engine() -> DockingEngineIdentity:
    return DockingEngineIdentity(name="AutoDock Vina", version="1.2.7")


def _item(
    tmp_path: Path,
    serial: int = 1,
    *,
    request: DockingExecutionRequest | None = None,
    retry_of_execution_id: str | None = None,
    retry_context_changed: bool = False,
) -> DockingStudyItem[_FakeParameters]:
    return DockingStudyItem(
        execution_id=f"DEXEC_{serial:06d}",
        request=request or _request(tmp_path, serial),
        parameters=_FakeParameters(seed=serial),
        retry_of_execution_id=retry_of_execution_id,
        retry_context_changed=retry_context_changed,
    )


def _failure(
    *,
    item: DockingStudyItem[_FakeParameters],
    category: DockingFailureCategory,
    stage: DockingFailureStage = DockingFailureStage.ENGINE_EXECUTION,
) -> DockingExecutionFailure:
    return DockingExecutionFailure(
        execution_id=item.execution_id,
        compound=item.request.compound,
        receptor_state=item.request.receptor_state,
        provenance=DockingExecutionProvenance(engine=_engine()),
        failure=DockingFailure(
            stage=stage,
            category=category,
            message="Synthetic failure.",
        ),
    )


def _success(item: DockingStudyItem[_FakeParameters]) -> DockingExecutionSuccess:
    pose = PoseIdentity(
        pose_id="POSE_000001",
        compound=item.request.compound,
        receptor_state=item.request.receptor_state,
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000001"),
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
    return DockingExecutionSuccess(
        execution_id=item.execution_id,
        compound=item.request.compound,
        receptor_state=item.request.receptor_state,
        provenance=DockingExecutionProvenance(engine=_engine()),
        result=DockingResultIdentity(
            result_id="DRESULT_000001",
            compound=item.request.compound,
            receptor_state=item.request.receptor_state,
            pose_results=(DockingPoseResult(pose=pose),),
        ),
    )


def _plan(
    *items: DockingStudyItem[_FakeParameters],
) -> DockingStudyPlan[_FakeParameters]:
    return DockingStudyPlan(
        run=RunIdentity(run_id="RUN_000001"),
        engine=_engine(),
        items=items,
    )


@pytest.mark.parametrize(
    "category",
    [DockingFailureCategory.TIMEOUT, DockingFailureCategory.CANCELLED],
)
def test_retry_policy_allows_transient_engine_failures(
    tmp_path: Path,
    category: DockingFailureCategory,
) -> None:
    failure = _failure(item=_item(tmp_path), category=category)

    assert classify_retry_disposition(failure) is DockingRetryDisposition.RETRY_ELIGIBLE


@pytest.mark.parametrize(
    "category",
    [
        DockingFailureCategory.INVALID_INPUT,
        DockingFailureCategory.RESOURCE_EXHAUSTED,
        DockingFailureCategory.MISSING_OUTPUT,
        DockingFailureCategory.PARSING_ERROR,
        DockingFailureCategory.INVALID_OUTPUT,
    ],
)
def test_retry_policy_requires_context_change_for_nontransient_failures(
    tmp_path: Path,
    category: DockingFailureCategory,
) -> None:
    failure = _failure(item=_item(tmp_path), category=category)

    assert (
        classify_retry_disposition(failure)
        is DockingRetryDisposition.CONTEXT_CHANGE_REQUIRED
    )


@pytest.mark.parametrize(
    "category",
    [DockingFailureCategory.ENGINE_ERROR, DockingFailureCategory.UNKNOWN],
)
def test_retry_policy_blocks_ambiguous_failures(
    tmp_path: Path,
    category: DockingFailureCategory,
) -> None:
    failure = _failure(item=_item(tmp_path), category=category)

    assert classify_retry_disposition(failure) is DockingRetryDisposition.RETRY_BLOCKED


def test_retry_policy_does_not_allow_timeout_outside_engine_execution(
    tmp_path: Path,
) -> None:
    failure = _failure(
        item=_item(tmp_path),
        category=DockingFailureCategory.TIMEOUT,
        stage=DockingFailureStage.OUTPUT_PARSING,
    )

    assert classify_retry_disposition(failure) is DockingRetryDisposition.RETRY_BLOCKED


def test_retry_policy_rejects_wrong_contract_type() -> None:
    with pytest.raises(ValueError, match="DockingExecutionFailure"):
        classify_retry_disposition(cast(DockingExecutionFailure, object()))


def test_create_retry_item_preserves_source_lineage(tmp_path: Path) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.TIMEOUT,
    )

    retry = create_retry_study_item(
        source_item=source,
        source_failure=failure,
        execution_id="DEXEC_000002",
        request=source.request,
        parameters=_FakeParameters(seed=2),
    )

    assert retry.execution_id == "DEXEC_000002"
    assert retry.retry_of_execution_id == source.execution_id
    assert retry.retry_context_changed is False
    assert retry.request.compound == source.request.compound
    assert retry.request.receptor_state == source.request.receptor_state


def test_create_retry_item_requires_context_change_acknowledgement(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.RESOURCE_EXHAUSTED,
    )

    with pytest.raises(ValueError, match="explicit context/input change"):
        create_retry_study_item(
            source_item=source,
            source_failure=failure,
            execution_id="DEXEC_000002",
            request=source.request,
            parameters=_FakeParameters(seed=2),
        )

    retry = create_retry_study_item(
        source_item=source,
        source_failure=failure,
        execution_id="DEXEC_000002",
        request=source.request,
        parameters=_FakeParameters(seed=2),
        context_changed=True,
    )

    assert retry.retry_context_changed is True


def test_create_retry_item_rejects_blocked_failure(tmp_path: Path) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.ENGINE_ERROR,
    )

    with pytest.raises(ValueError, match="not retry-eligible"):
        create_retry_study_item(
            source_item=source,
            source_failure=failure,
            execution_id="DEXEC_000002",
            request=source.request,
            parameters=_FakeParameters(seed=2),
        )


def test_create_retry_item_rejects_changed_scientific_identity(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.TIMEOUT,
    )

    with pytest.raises(ValueError, match="compound identity"):
        create_retry_study_item(
            source_item=source,
            source_failure=failure,
            execution_id="DEXEC_000002",
            request=_request(tmp_path, 2),
            parameters=_FakeParameters(seed=2),
        )


def test_validate_retry_requires_source_in_same_plan(tmp_path: Path) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.TIMEOUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )

    with pytest.raises(ValueError, match="represented in the study plan"):
        validate_study_retry_requests(
            plan=_plan(retry),
            manifest=RunManifest(
                run=RunIdentity(run_id="RUN_000001"),
                executions=(failure,),
            ),
        )


def test_validate_retry_requires_source_to_precede_retry(tmp_path: Path) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.TIMEOUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )

    with pytest.raises(ValueError, match="must precede"):
        validate_study_retry_requests(
            plan=_plan(retry, source),
            manifest=RunManifest(
                run=RunIdentity(run_id="RUN_000001"),
                executions=(failure,),
            ),
        )


def test_validate_retry_requires_failed_manifest_source(tmp_path: Path) -> None:
    source = _item(tmp_path, 1)
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )

    with pytest.raises(ValueError, match="failed execution in the manifest"):
        validate_study_retry_requests(
            plan=_plan(source, retry),
            manifest=RunManifest(
                run=RunIdentity(run_id="RUN_000001"),
                executions=(_success(source),),
            ),
        )


def test_validate_retry_accepts_explicit_transient_retry(tmp_path: Path) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.TIMEOUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )

    validate_study_retry_requests(
        plan=_plan(source, retry),
        manifest=RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=(failure,),
        ),
    )


def test_validate_retry_requires_context_change_flag_when_policy_demands_it(
    tmp_path: Path,
) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.INVALID_INPUT,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
    )

    with pytest.raises(ValueError, match="explicit context/input change"):
        validate_study_retry_requests(
            plan=_plan(source, retry),
            manifest=RunManifest(
                run=RunIdentity(run_id="RUN_000001"),
                executions=(failure,),
            ),
        )


def test_validate_retry_rejects_blocked_policy(tmp_path: Path) -> None:
    source = _item(tmp_path, 1)
    failure = _failure(
        item=source,
        category=DockingFailureCategory.ENGINE_ERROR,
    )
    retry = _item(
        tmp_path,
        2,
        request=source.request,
        retry_of_execution_id=source.execution_id,
        retry_context_changed=True,
    )

    with pytest.raises(ValueError, match="not retry-eligible"):
        validate_study_retry_requests(
            plan=_plan(source, retry),
            manifest=RunManifest(
                run=RunIdentity(run_id="RUN_000001"),
                executions=(failure,),
            ),
        )
