"""Gate 2 regression tests for shared docking scientific semantics."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
from pyedel.docking import (
    DockingAdapter,
    DockingAdapterFactory,
    create_docking_adapter,
)
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionProvenance,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
)
from pyedel.docking.preflight import execute_with_preflight
from pyedel.docking.provenance_preflight import GenericProvenancePreflightValidator
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)

import pyedel.docking.autodock4_results as autodock4_results
import pyedel.docking.poses as pose_contracts
import pyedel.docking.vina_results as vina_results


def test_result_assemblers_share_exact_atom_mapping_coverage_contract() -> None:
    """Keep exact mapping coverage owned by the shared pose domain layer."""
    shared_contract = getattr(
        pose_contracts,
        "require_exact_atom_mapping_coverage",
    )

    assert (
        getattr(
            vina_results,
            "require_exact_atom_mapping_coverage",
        )
        is shared_contract
    )
    assert (
        getattr(
            autodock4_results,
            "require_exact_atom_mapping_coverage",
        )
        is shared_contract
    )


def test_shared_mapping_coverage_contract_is_not_public_api() -> None:
    """Centralizing an internal invariant must not expand the public surface."""
    assert "require_exact_atom_mapping_coverage" not in pose_contracts.__all__


def test_context_resolvers_share_result_context_binding_contract() -> None:
    """Keep engine-neutral result-context binding under one implementation owner."""
    import pyedel.docking.autodock4_context as autodock4_context
    import pyedel.docking.context_binding as context_binding
    import pyedel.docking.vina_context as vina_context

    shared_contract = getattr(
        context_binding,
        "require_result_context_bindings",
    )

    assert (
        getattr(
            vina_context,
            "require_result_context_bindings",
        )
        is shared_contract
    )
    assert (
        getattr(
            autodock4_context,
            "require_result_context_bindings",
        )
        is shared_contract
    )


def test_shared_result_context_binding_contract_is_not_public_api() -> None:
    """Centralizing provenance binding must not expand the public surface."""
    import pyedel.docking.context_binding as context_binding

    assert context_binding.__all__ == []


@dataclass(frozen=True, slots=True)
class _FutureParameters:
    """Minimal parameters for a third-adapter closure witness."""

    effort: int = 1


class _FutureAdapter:
    """Third-engine fixture that uses only the common adapter contract."""

    def __init__(self) -> None:
        self.calls = 0

    @property
    def engine(self) -> DockingEngineIdentity:
        return DockingEngineIdentity(name="FutureDock", version="1.0")

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _FutureParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        del parameters, runtime
        self.calls += 1
        return DockingExecutionFailure(
            execution_id=execution_id,
            compound=request.compound,
            receptor_state=request.receptor_state,
            provenance=DockingExecutionProvenance(engine=self.engine),
            failure=DockingFailure(
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.ENGINE_ERROR,
                message="Synthetic FutureDock failure after accepted preflight.",
            ),
        )


def _future_request(tmp_path: Path) -> DockingExecutionRequest:
    target = TargetIdentity(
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
    receptor_state = ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=target,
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
    return DockingExecutionRequest(
        compound=CompoundIdentity(
            compound_id="CMPD_000001",
            preferred_name="future-engine ligand",
        ),
        receptor_state=receptor_state,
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


def test_third_adapter_flows_through_generic_factory_and_preflight(
    tmp_path: Path,
) -> None:
    """Close Gate 2 without teaching the core a third engine name."""
    factory: DockingAdapterFactory[_FutureAdapter] = _FutureAdapter
    adapter = create_docking_adapter(factory)

    assert isinstance(adapter, DockingAdapter)
    assert adapter.engine == DockingEngineIdentity(
        name="FutureDock",
        version="1.0",
    )

    outcome = execute_with_preflight(
        validator=GenericProvenancePreflightValidator(),
        adapter=adapter,
        execution_id="DEXEC_000001",
        request=_future_request(tmp_path),
        parameters=_FutureParameters(),
        runtime=RuntimeConfig(
            paths=RuntimePaths(
                work_root=tmp_path / "work",
                output_root=tmp_path / "output",
            )
        ),
    )

    assert outcome.preflight.accepted is True
    assert isinstance(outcome.execution, DockingExecutionFailure)
    assert outcome.execution.provenance.engine == adapter.engine
    assert adapter.calls == 1
