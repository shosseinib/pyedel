"""Unit tests for the docking-engine adapter boundary."""

from dataclasses import FrozenInstanceError, dataclass, fields
from pathlib import Path
from typing import cast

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
    DockingAdapter,
    DockingExecutionRequest,
    DockingInputArtifact,
)
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionOutcome,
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
                role="receptor",
                path=tmp_path / "receptor.pdbqt",
            ),
            DockingInputArtifact(
                role="ligand",
                path=tmp_path / "ligand.pdbqt",
            ),
        ),
    )


def test_input_artifact_preserves_role_and_absolute_path(
    tmp_path: Path,
) -> None:
    path = tmp_path / "receptor.pdbqt"
    artifact = DockingInputArtifact(role="receptor", path=path)

    assert artifact.role == "receptor"
    assert artifact.path == path


@pytest.mark.parametrize("role", ["", " receptor", "receptor "])
def test_input_artifact_rejects_invalid_role(
    role: str,
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError):
        DockingInputArtifact(role=role, path=tmp_path / "input")


def test_input_artifact_rejects_non_path_value() -> None:
    with pytest.raises(ValueError, match="pathlib.Path"):
        DockingInputArtifact(
            role="receptor",
            path=cast(Path, "/tmp/receptor.pdbqt"),
        )


def test_input_artifact_rejects_relative_path() -> None:
    with pytest.raises(ValueError, match="absolute"):
        DockingInputArtifact(
            role="receptor",
            path=Path("receptor.pdbqt"),
        )


def test_input_artifact_does_not_require_existing_file(
    tmp_path: Path,
) -> None:
    path = tmp_path / "missing" / "receptor.pdbqt"

    artifact = DockingInputArtifact(role="receptor", path=path)

    assert artifact.path == path
    assert not path.exists()


def test_execution_request_preserves_context_and_inputs(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    assert request.compound.compound_id == "CMPD_000001"
    assert request.receptor_state.receptor_state_id == "RSTATE_000001"
    assert tuple(map(lambda item: item.role, request.inputs)) == (
        "receptor",
        "ligand",
    )


def test_execution_request_contains_only_engine_independent_fields() -> None:
    assert tuple(
        map(
            lambda field: field.name,
            fields(DockingExecutionRequest),
        )
    ) == (
        "compound",
        "receptor_state",
        "inputs",
    )


def test_execution_request_allows_same_role_for_distinct_paths(
    tmp_path: Path,
) -> None:
    request = DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=(
            DockingInputArtifact(
                role="receptor_part",
                path=tmp_path / "a.pdbqt",
            ),
            DockingInputArtifact(
                role="receptor_part",
                path=tmp_path / "b.pdbqt",
            ),
        ),
    )

    assert len(request.inputs) == 2


def test_execution_request_rejects_invalid_compound(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="CompoundIdentity"):
        DockingExecutionRequest(
            compound=cast(CompoundIdentity, object()),
            receptor_state=_receptor_state(),
            inputs=(
                DockingInputArtifact(
                    role="ligand",
                    path=tmp_path / "ligand.pdbqt",
                ),
            ),
        )


def test_execution_request_rejects_invalid_receptor_state(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="ReceptorStateIdentity"):
        DockingExecutionRequest(
            compound=_compound(),
            receptor_state=cast(ReceptorStateIdentity, object()),
            inputs=(
                DockingInputArtifact(
                    role="ligand",
                    path=tmp_path / "ligand.pdbqt",
                ),
            ),
        )


def test_execution_request_requires_tuple_inputs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="inputs must be a tuple"):
        DockingExecutionRequest(
            compound=_compound(),
            receptor_state=_receptor_state(),
            inputs=cast(
                tuple[DockingInputArtifact, ...],
                [
                    DockingInputArtifact(
                        role="ligand",
                        path=tmp_path / "ligand.pdbqt",
                    )
                ],
            ),
        )


def test_execution_request_requires_at_least_one_input() -> None:
    with pytest.raises(ValueError, match="must not be empty"):
        DockingExecutionRequest(
            compound=_compound(),
            receptor_state=_receptor_state(),
            inputs=(),
        )


def test_execution_request_rejects_invalid_input_item(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="DockingInputArtifact"):
        DockingExecutionRequest(
            compound=_compound(),
            receptor_state=_receptor_state(),
            inputs=cast(
                tuple[DockingInputArtifact, ...],
                (object(),),
            ),
        )


def test_execution_request_rejects_exact_input_duplicate(
    tmp_path: Path,
) -> None:
    artifact = DockingInputArtifact(
        role="receptor",
        path=tmp_path / "receptor.pdbqt",
    )

    with pytest.raises(ValueError, match="role/path duplicates"):
        DockingExecutionRequest(
            compound=_compound(),
            receptor_state=_receptor_state(),
            inputs=(artifact, artifact),
        )


def test_execution_request_treats_duplicate_role_case_insensitively(
    tmp_path: Path,
) -> None:
    path = tmp_path / "receptor.pdbqt"

    with pytest.raises(ValueError, match="role/path duplicates"):
        DockingExecutionRequest(
            compound=_compound(),
            receptor_state=_receptor_state(),
            inputs=(
                DockingInputArtifact(role="receptor", path=path),
                DockingInputArtifact(role="RECEPTOR", path=path),
            ),
        )


def test_execution_request_is_immutable(tmp_path: Path) -> None:
    request = _request(tmp_path)

    with pytest.raises(FrozenInstanceError):
        request.inputs = ()  # type: ignore[misc]


@dataclass(frozen=True, slots=True)
class _FakeParameters:
    effort: int = 1


class _FakeAdapter:
    @property
    def engine(self) -> DockingEngineIdentity:
        return DockingEngineIdentity(
            name="AutoDock Vina",
            version="1.2.7",
        )

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _FakeParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        raise NotImplementedError


class _MissingExecute:
    @property
    def engine(self) -> DockingEngineIdentity:
        return DockingEngineIdentity(name="Incomplete")


class _MissingEngine:
    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: _FakeParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        raise NotImplementedError


def _accepts_fake_adapter(
    adapter: DockingAdapter[_FakeParameters],
) -> DockingAdapter[_FakeParameters]:
    return adapter


def test_protocol_accepts_structurally_compatible_typed_adapter() -> None:
    adapter = _accepts_fake_adapter(_FakeAdapter())

    assert isinstance(adapter, DockingAdapter)


def test_protocol_rejects_object_missing_execute() -> None:
    assert not isinstance(_MissingExecute(), DockingAdapter)


def test_protocol_rejects_object_missing_engine_identity() -> None:
    assert not isinstance(_MissingEngine(), DockingAdapter)


def test_adapter_exposes_source_faithful_engine_identity() -> None:
    engine = _FakeAdapter().engine

    assert engine.name == "AutoDock Vina"
    assert engine.version == "1.2.7"


def test_runtime_config_can_be_supplied_at_protocol_boundary(
    tmp_path: Path,
) -> None:
    runtime = RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        )
    )

    assert runtime.paths.work_root == tmp_path / "work"
