"""Unit tests for durable versioned RunManifest persistence."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    AminoAcidSubstitution,
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
    TargetSequenceSegment,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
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
    ExecutionParameter,
    InputArtifactDigest,
    OutputArtifactDigest,
)
from pyedel.docking.orchestration import (
    DockingStudyItem,
    DockingStudyPlan,
    classify_study_resume_state,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.recovery import create_retry_study_item
from pyedel.docking.results import (
    DockingPoseResult,
    DockingResultIdentity,
    DockingScore,
    DockingScoreTerm,
    PoseMetric,
    PoseMetricTerm,
    ScoreDirection,
)
from pyedel.receptors.states import (
    BoundComponent,
    BoundComponentRole,
    ModificationState,
    ReceptorStateAnnotation,
    ReceptorStateIdentity,
    ResidueModification,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.run_manifest_io import (
    RunManifestFormatError,
    load_run_manifest,
    parse_run_manifest,
    render_run_manifest,
    write_run_manifest,
)
from pyedel.runs import RunIdentity, RunManifest


@dataclass(frozen=True, slots=True)
class _FakeParameters:
    seed: int = 17


def _external(namespace: str, value: str) -> ExternalIdentifier:
    return ExternalIdentifier(namespace=namespace, value=value)


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="example ligand",
        preferred_external_identifier=_external("ChEMBL", "CHEMBL1"),
        external_identifiers=(_external("BindingDB", "BDBM1"),),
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
        preferred_external_identifier=_external("UniProt", "P24941"),
        external_identifiers=(_external("HGNC", "1771"),),
    )


def _receptor_state() -> ReceptorStateIdentity:
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=ConstructExtent.PARTIAL,
        variant_state=ConstructVariantState.MUTANT,
        sequence_segments=(TargetSequenceSegment(start=1, end=100),),
        mutations=(
            AminoAcidSubstitution(
                position=42,
                reference_residue="K",
                alternate_residue="A",
            ),
        ),
    )
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=construct,
        structure_reference=StructureReference(
            structure_identifier=_external("PDB", "1HCK"),
            chains=(
                StructureChainReference(
                    label_asym_id="A",
                    auth_asym_id="A",
                ),
            ),
            version="2026-09-22",
        ),
        completeness=StructureCompleteness.INCOMPLETE,
        modification_state=ModificationState.MODIFIED,
        unresolved_segments=(TargetSequenceSegment(start=50, end=55),),
        residue_modifications=(
            ResidueModification(
                position=12,
                residue="S",
                modification="phosphorylation",
            ),
        ),
        bound_components=(
            BoundComponent(
                component_identifier=_external("CCD", "ATP"),
                role=BoundComponentRole.NUCLEOTIDE,
                instance_count=1,
            ),
        ),
        state_annotations=(
            ReceptorStateAnnotation(
                dimension="activation_state",
                value="inactive",
            ),
        ),
    )


def _provenance(
    *,
    retry_of_execution_id: str | None = None,
) -> DockingExecutionProvenance:
    return DockingExecutionProvenance(
        engine=DockingEngineIdentity(
            name="AutoDock Vina",
            version="1.2.7",
        ),
        parameters=(
            ExecutionParameter(name="seed", value=17),
            ExecutionParameter(name="exhaustiveness", value=8),
            ExecutionParameter(name="center", value=(1.5, 2.5, 3.5)),
            ExecutionParameter(name="flag", value=True),
        ),
        input_artifacts=(
            InputArtifactDigest(role="receptor", sha256="a" * 64),
            InputArtifactDigest(role="ligand", sha256="b" * 64),
        ),
        output_artifacts=(OutputArtifactDigest(role="poses", sha256="c" * 64),),
        associated_artifacts=(
            AssociatedArtifactDigest(role="context", sha256="d" * 64),
        ),
        started_at=datetime(2026, 9, 22, 8, 0, tzinfo=UTC),
        finished_at=datetime(2026, 9, 22, 8, 1, tzinfo=UTC),
        exit_code=0,
        retry_of_execution_id=retry_of_execution_id,
    )


def _success(
    *,
    execution_id: str = "DEXEC_000002",
    retry_of_execution_id: str | None = None,
) -> DockingExecutionSuccess:
    compound = _compound()
    receptor_state = _receptor_state()
    pose = PoseIdentity(
        pose_id="POSE_000001",
        compound=compound,
        receptor_state=receptor_state,
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(
                frame_id="CFRAME_000001",
                description="Vina output frame",
            ),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=0,
                    y=1.25,
                    z=-2.5,
                ),
                PoseAtomCoordinate(
                    local_atom_index=2,
                    atomic_number=8,
                    x=3.0,
                    y=4.0,
                    z=5.0,
                ),
            ),
        ),
    )
    result = DockingResultIdentity(
        result_id="DRESULT_000001",
        compound=compound,
        receptor_state=receptor_state,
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
                metrics=(
                    PoseMetric(
                        term=PoseMetricTerm(
                            name="vina_rmsd_lower_bound_from_best_mode",
                            unit="angstrom",
                        ),
                        value=0.0,
                    ),
                ),
                rank=1,
            ),
        ),
    )
    return DockingExecutionSuccess(
        execution_id=execution_id,
        compound=compound,
        receptor_state=receptor_state,
        provenance=_provenance(
            retry_of_execution_id=retry_of_execution_id,
        ),
        result=result,
    )


def _failure(
    *,
    execution_id: str = "DEXEC_000001",
    retry_of_execution_id: str | None = None,
    category: DockingFailureCategory = DockingFailureCategory.TIMEOUT,
) -> DockingExecutionFailure:
    provenance = _provenance(
        retry_of_execution_id=retry_of_execution_id,
    )
    return DockingExecutionFailure(
        execution_id=execution_id,
        compound=_compound(),
        receptor_state=_receptor_state(),
        provenance=DockingExecutionProvenance(
            engine=provenance.engine,
            parameters=provenance.parameters,
            input_artifacts=provenance.input_artifacts,
            output_artifacts=(),
            associated_artifacts=provenance.associated_artifacts,
            started_at=provenance.started_at,
            finished_at=provenance.finished_at,
            exit_code=124,
            retry_of_execution_id=retry_of_execution_id,
        ),
        failure=DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=category,
            message="Engine execution timed out.",
            diagnostics=("wall-clock limit reached",),
        ),
    )


def _manifest() -> RunManifest:
    return RunManifest(
        run=RunIdentity(run_id="RUN_000002"),
        parent_run=RunIdentity(run_id="RUN_000001"),
        executions=(
            _failure(execution_id="DEXEC_000001"),
            _success(
                execution_id="DEXEC_000002",
                retry_of_execution_id="DEXEC_000001",
            ),
        ),
    )


def _json_document(manifest: RunManifest | None = None) -> dict[str, object]:
    return cast(
        dict[str, object],
        json.loads(render_run_manifest(manifest or _manifest())),
    )


def test_render_parse_render_is_byte_stable_for_lossless_manifest() -> None:
    rendered = render_run_manifest(_manifest())

    reparsed = parse_run_manifest(rendered)

    assert render_run_manifest(reparsed) == rendered


def test_render_is_deterministic_for_same_manifest() -> None:
    manifest = _manifest()

    assert render_run_manifest(manifest) == render_run_manifest(manifest)


def test_render_normalizes_real_valued_fields_to_json_floats() -> None:
    rendered = render_run_manifest(_manifest())

    assert '"x": 0.0' in rendered


def test_parse_preserves_failure_retry_success_history() -> None:
    loaded = parse_run_manifest(render_run_manifest(_manifest()))

    assert len(loaded.executions) == 2
    assert isinstance(loaded.executions[0], DockingExecutionFailure)
    assert isinstance(loaded.executions[1], DockingExecutionSuccess)
    assert loaded.executions[1].provenance.retry_of_execution_id == "DEXEC_000001"


def test_write_and_load_round_trip_on_filesystem(tmp_path: Path) -> None:
    path = tmp_path / "run-manifest.json"

    write_run_manifest(path, _manifest())
    loaded = load_run_manifest(path)

    assert render_run_manifest(loaded) == path.read_text(encoding="utf-8")


def test_write_replaces_existing_manifest_without_appending(tmp_path: Path) -> None:
    path = tmp_path / "run-manifest.json"
    path.write_text("old content", encoding="utf-8")

    write_run_manifest(path, _manifest())

    assert path.read_text(encoding="utf-8") == render_run_manifest(_manifest())


def test_write_does_not_create_missing_parent_directory(tmp_path: Path) -> None:
    path = tmp_path / "missing" / "run-manifest.json"

    with pytest.raises(FileNotFoundError):
        write_run_manifest(path, _manifest())

    assert not path.parent.exists()


def test_write_preserves_previous_file_when_replace_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "run-manifest.json"
    path.write_text("previous\n", encoding="utf-8")

    def _fail_replace(source: Path, destination: Path) -> None:
        raise OSError("synthetic replace failure")

    monkeypatch.setattr("pyedel.run_manifest_io.os.replace", _fail_replace)

    with pytest.raises(OSError, match="synthetic replace failure"):
        write_run_manifest(path, _manifest())

    assert path.read_text(encoding="utf-8") == "previous\n"
    assert not tuple(tmp_path.glob(".run-manifest.json.*.tmp"))


def test_load_propagates_missing_file_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_run_manifest(tmp_path / "missing.json")


def test_load_rejects_invalid_utf8_as_format_error(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_bytes(b"\xff\xfe")

    with pytest.raises(RunManifestFormatError, match="UTF-8"):
        load_run_manifest(path)


@pytest.mark.parametrize("text", ["", "   ", "[]", "null"])
def test_parse_rejects_non_manifest_documents(text: str) -> None:
    with pytest.raises(RunManifestFormatError):
        parse_run_manifest(text)


def test_parse_rejects_duplicate_json_keys() -> None:
    text = render_run_manifest(_manifest())
    malformed = text.replace(
        '  "run": {',
        '  "run": null,\n  "run": {',
        1,
    )

    with pytest.raises(RunManifestFormatError, match="Duplicate"):
        parse_run_manifest(malformed)


def test_parse_rejects_unknown_schema_version() -> None:
    document = _json_document()
    document["schema_version"] = 2

    with pytest.raises(RunManifestFormatError, match="schema_version"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_missing_top_level_key() -> None:
    document = _json_document()
    del document["executions"]

    with pytest.raises(RunManifestFormatError, match="missing keys"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_unexpected_top_level_key() -> None:
    document = _json_document()
    document["unexpected"] = True

    with pytest.raises(RunManifestFormatError, match="unexpected keys"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_non_finite_json_constants() -> None:
    text = render_run_manifest(_manifest())
    malformed = text.replace('"value": -8.2', '"value": NaN', 1)

    with pytest.raises(RunManifestFormatError, match="Non-finite"):
        parse_run_manifest(malformed)


def test_parse_rejects_unknown_outcome_kind() -> None:
    document = _json_document()
    executions = cast(list[dict[str, object]], document["executions"])
    executions[0]["kind"] = "mystery"

    with pytest.raises(RunManifestFormatError, match="kind"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_naive_timestamp() -> None:
    document = _json_document()
    executions = cast(list[dict[str, object]], document["executions"])
    provenance = cast(dict[str, object], executions[0]["provenance"])
    provenance["started_at"] = "2026-09-22T08:00:00"

    with pytest.raises(RunManifestFormatError, match="timezone-aware"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_invalid_enum_value() -> None:
    document = _json_document()
    executions = cast(list[dict[str, object]], document["executions"])
    failure = cast(dict[str, object], executions[0]["failure"])
    failure["category"] = "not_a_failure_category"

    with pytest.raises(RunManifestFormatError, match="Invalid run manifest"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_broken_retry_lineage() -> None:
    document = _json_document()
    executions = cast(list[dict[str, object]], document["executions"])
    provenance = cast(dict[str, object], executions[1]["provenance"])
    provenance["retry_of_execution_id"] = "DEXEC_000999"

    with pytest.raises(RunManifestFormatError, match="retry source"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_retry_of_success() -> None:
    manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
        executions=(_success(execution_id="DEXEC_000001"),),
    )
    document = _json_document(manifest)
    success_record = cast(
        dict[str, object],
        cast(list[object], document["executions"])[0],
    )
    second = _json_document(
        RunManifest(
            run=RunIdentity(run_id="RUN_000001"),
            executions=(_failure(execution_id="DEXEC_000002"),),
        )
    )
    retry_record = cast(
        dict[str, object],
        cast(list[object], second["executions"])[0],
    )
    retry_provenance = cast(dict[str, object], retry_record["provenance"])
    retry_provenance["retry_of_execution_id"] = "DEXEC_000001"
    document["executions"] = [success_record, retry_record]

    with pytest.raises(RunManifestFormatError, match="failed execution"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_wrong_nested_scalar_type() -> None:
    document = _json_document()
    run = cast(dict[str, object], document["run"])
    run["run_id"] = 7

    with pytest.raises(RunManifestFormatError, match="JSON string"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_invalid_parameter_nested_value() -> None:
    document = _json_document()
    executions = cast(list[dict[str, object]], document["executions"])
    provenance = cast(dict[str, object], executions[0]["provenance"])
    parameters = cast(list[dict[str, object]], provenance["parameters"])
    parameters[0]["value"] = {"nested": "object"}

    with pytest.raises(RunManifestFormatError, match="must be a string"):
        parse_run_manifest(json.dumps(document))


def test_parse_rejects_extra_nested_result_key() -> None:
    document = _json_document()
    executions = cast(list[dict[str, object]], document["executions"])
    result = cast(dict[str, object], executions[1]["result"])
    result["unexpected"] = "value"

    with pytest.raises(RunManifestFormatError, match="unexpected keys"):
        parse_run_manifest(json.dumps(document))


def test_path_contract_rejects_non_path_values(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="path must be a pathlib.Path"):
        write_run_manifest(cast(Path, str(tmp_path / "x.json")), _manifest())

    with pytest.raises(ValueError, match="path must be a pathlib.Path"):
        load_run_manifest(cast(Path, str(tmp_path / "x.json")))


def test_render_rejects_non_manifest_value() -> None:
    with pytest.raises(ValueError, match="manifest must be a RunManifest"):
        render_run_manifest(cast(RunManifest, object()))


def test_parse_rejects_non_string_value() -> None:
    with pytest.raises(RunManifestFormatError, match="must be a string"):
        parse_run_manifest(cast(str, object()))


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


def test_loaded_manifest_is_directly_usable_by_resume_classifier(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    source_item = DockingStudyItem(
        execution_id="DEXEC_000001",
        request=request,
        parameters=_FakeParameters(),
    )
    failure = _failure(execution_id="DEXEC_000001")
    manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
        executions=(failure,),
    )
    path = tmp_path / "manifest.json"
    write_run_manifest(path, manifest)
    loaded = load_run_manifest(path)
    retry_item = create_retry_study_item(
        source_item=source_item,
        source_failure=cast(DockingExecutionFailure, loaded.executions[0]),
        execution_id="DEXEC_000002",
        request=request,
        parameters=_FakeParameters(seed=18),
    )
    plan = DockingStudyPlan(
        run=loaded.run,
        engine=DockingEngineIdentity(name="AutoDock Vina", version="1.2.7"),
        items=(source_item, retry_item),
    )

    state = classify_study_resume_state(plan=plan, manifest=loaded)

    assert state.failed == (source_item,)
    assert state.pending == (retry_item,)
    assert state.succeeded == ()


def test_persist_reload_retry_success_history_remains_resumable(
    tmp_path: Path,
) -> None:
    first_path = tmp_path / "manifest-1.json"
    second_path = tmp_path / "manifest-2.json"
    first_manifest = RunManifest(
        run=RunIdentity(run_id="RUN_000001"),
        executions=(_failure(execution_id="DEXEC_000001"),),
    )
    write_run_manifest(first_path, first_manifest)
    reloaded_failure = load_run_manifest(first_path)
    retry_success = _success(
        execution_id="DEXEC_000002",
        retry_of_execution_id="DEXEC_000001",
    )
    recovered = RunManifest(
        run=reloaded_failure.run,
        executions=reloaded_failure.executions + (retry_success,),
    )

    write_run_manifest(second_path, recovered)
    reloaded_recovered = load_run_manifest(second_path)

    assert len(reloaded_recovered.executions) == 2
    assert isinstance(reloaded_recovered.executions[0], DockingExecutionFailure)
    assert isinstance(reloaded_recovered.executions[1], DockingExecutionSuccess)
    assert render_run_manifest(reloaded_recovered) == second_path.read_text(
        encoding="utf-8"
    )
