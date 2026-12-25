"""Unit tests for engine-neutral docking preflight contracts and gating"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from pyedel.config import RuntimeConfig, RuntimePaths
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
    DockingExecutionRequest,
    DockingInputArtifact,
)
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionProvenance,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
)
from pyedel.docking.preflight import (
    DockingPreflightFailure,
    DockingPreflightGateOutcome,
    DockingPreflightResult,
    execute_with_preflight,
)
from pyedel.docking.provenance_preflight import (
    GenericProvenancePreflightValidator,
)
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


def _request(tmp_path: Path) -> DockingExecutionRequest:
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


def _runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        )
    )


@dataclass(frozen=True, slots=True)
class _FakeParameters:
    effort: int = 1


class _RecordingAdapter:
    def __init__(self) -> None:
        self.calls = 0

    @property
    def engine(self) -> DockingEngineIdentity:
        return DockingEngineIdentity(
            name="Test docking engine",
            version="1.0",
        )

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _FakeParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        self.calls += 1
        return DockingExecutionFailure(
            execution_id=execution_id,
            compound=request.compound,
            receptor_state=request.receptor_state,
            provenance=DockingExecutionProvenance(
                engine=self.engine,
            ),
            failure=DockingFailure(
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.ENGINE_ERROR,
                message="Synthetic engine failure after accepted preflight.",
            ),
        )


def test_preflight_failure_preserves_explicit_semantics() -> None:
    failure = DockingPreflightFailure(
        category="ARTIFACT_DIGEST_MISMATCH",
        message="Artifact digest mismatch.",
        subject="vina_context.json",
        expected="abc",
        observed="def",
    )

    assert failure.category == "ARTIFACT_DIGEST_MISMATCH"
    assert failure.subject == "vina_context.json"
    assert failure.expected == "abc"
    assert failure.observed == "def"


@pytest.mark.parametrize(
    ("field", "value"),
    (
        ("category", " ARTIFACT_MISSING"),
        ("message", "message "),
        ("subject", " context.json"),
        ("expected", " expected"),
        ("observed", "observed "),
    ),
)
def test_preflight_failure_rejects_surrounding_whitespace(
    field: str,
    value: str,
) -> None:
    kwargs = {
        "category": "ARTIFACT_MISSING",
        "message": "Required artifact is missing.",
        "subject": "context.json",
        "expected": None,
        "observed": None,
    }
    kwargs[field] = value

    with pytest.raises(ValueError, match="surrounding whitespace"):
        DockingPreflightFailure(**kwargs)  # type: ignore[arg-type]


def test_preflight_result_accepts_success_without_failures() -> None:
    result = DockingPreflightResult(
        accepted=True,
        failures=(),
    )

    assert result.accepted is True
    assert result.failures == ()


def test_preflight_result_accepts_failure_state() -> None:
    failure = DockingPreflightFailure(
        category="ARTIFACT_MISSING",
        message="Required artifact is missing.",
        subject="manifest.json",
    )

    result = DockingPreflightResult(
        accepted=False,
        failures=(failure,),
    )

    assert result.accepted is False
    assert result.failures == (failure,)


def test_preflight_result_rejects_success_with_failures() -> None:
    failure = DockingPreflightFailure(
        category="INVALID_CONTEXT",
        message="Invalid execution context.",
        subject="execution",
    )

    with pytest.raises(ValueError):
        DockingPreflightResult(
            accepted=True,
            failures=(failure,),
        )


def test_preflight_result_rejects_failure_without_failure_records() -> None:
    with pytest.raises(ValueError):
        DockingPreflightResult(
            accepted=False,
            failures=(),
        )


def test_preflight_failure_rejects_empty_category() -> None:
    with pytest.raises(ValueError):
        DockingPreflightFailure(
            category="",
            message="Invalid category.",
            subject="execution",
        )


def test_gate_executes_adapter_after_accepted_preflight(tmp_path: Path) -> None:
    adapter = _RecordingAdapter()
    request = _request(tmp_path)
    artifact = AssociatedArtifactDigest(
        role="result_context",
        sha256="a" * 64,
    )

    outcome = execute_with_preflight(
        validator=GenericProvenancePreflightValidator(),
        adapter=adapter,
        execution_id="DEXEC_000001",
        request=request,
        parameters=_FakeParameters(),
        runtime=_runtime(tmp_path),
        associated_artifacts=(artifact,),
    )

    assert outcome.preflight.accepted is True
    assert isinstance(outcome.execution, DockingExecutionFailure)
    assert adapter.calls == 1


def test_gate_does_not_execute_adapter_after_rejected_preflight(
    tmp_path: Path,
) -> None:
    adapter = _RecordingAdapter()
    request = _request(tmp_path)
    artifact = AssociatedArtifactDigest(
        role="result_context",
        sha256="a" * 64,
    )

    outcome = execute_with_preflight(
        validator=GenericProvenancePreflightValidator(),
        adapter=adapter,
        execution_id="DEXEC_000001",
        request=request,
        parameters=_FakeParameters(),
        runtime=_runtime(tmp_path),
        associated_artifacts=(artifact, artifact),
    )

    assert outcome.preflight.accepted is False
    assert outcome.execution is None
    assert outcome.preflight.failures[0].category == "ARTIFACT_DUPLICATE"
    assert adapter.calls == 0


def test_gate_outcome_rejects_accepted_preflight_without_execution() -> None:
    with pytest.raises(ValueError, match="accepted preflight"):
        DockingPreflightGateOutcome(
            preflight=DockingPreflightResult(
                accepted=True,
                failures=(),
            ),
            execution=None,
        )


def test_gate_outcome_rejects_execution_after_rejected_preflight(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    execution = _RecordingAdapter().execute(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_FakeParameters(),
        runtime=_runtime(tmp_path),
    )
    failure = DockingPreflightFailure(
        category="ARTIFACT_DUPLICATE",
        message="Duplicate artifact.",
        subject="result_context",
    )

    with pytest.raises(ValueError, match="rejected preflight"):
        DockingPreflightGateOutcome(
            preflight=DockingPreflightResult(
                accepted=False,
                failures=(failure,),
            ),
            execution=execution,
        )
