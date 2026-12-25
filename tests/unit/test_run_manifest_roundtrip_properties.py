"""Generated round-trip tests for the PyEDEL-owned RunManifest codec."""

from datetime import UTC, datetime

from hypothesis import given
from hypothesis import strategies as st

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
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
    ExecutionParameterValue,
    InputArtifactDigest,
    OutputArtifactDigest,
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
    PoseMetric,
    PoseMetricTerm,
    ScoreDirection,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.run_manifest_io import parse_run_manifest, render_run_manifest
from pyedel.runs import RunIdentity, RunManifest

_SAFE_TEXT = st.text(
    alphabet="abcXYZ012_-αβγ",
    min_size=1,
    max_size=12,
)
_DYADIC_FLOAT = st.integers(
    min_value=-8_000,
    max_value=8_000,
).map(lambda value: value / 8.0)
_PARAMETER_SCALAR = st.one_of(
    st.booleans(),
    st.integers(min_value=-10_000, max_value=10_000),
    _DYADIC_FLOAT,
    _SAFE_TEXT,
)
_PARAMETER_VALUE = st.one_of(
    _PARAMETER_SCALAR,
    st.lists(_PARAMETER_SCALAR, min_size=1, max_size=3).map(tuple),
)
_RUN_SHAPES = st.sampled_from(("empty", "failure", "success", "retry_success"))
_FAILURE_CATEGORIES = st.sampled_from(tuple(DockingFailureCategory))


def _serial_id(prefix: str, serial: int) -> str:
    return f"{prefix}_{serial:06d}"


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="generated-ligand",
    )


def _receptor_state() -> ReceptorStateIdentity:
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
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=target,
        extent=ConstructExtent.PARTIAL,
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
            chains=(StructureChainReference(label_asym_id="A"),),
        ),
        completeness=StructureCompleteness.COMPLETE,
        modification_state=ModificationState.UNMODIFIED,
    )


def _provenance(
    *,
    parameter_value: ExecutionParameterValue,
    retry_of_execution_id: str | None,
    success: bool,
) -> DockingExecutionProvenance:
    return DockingExecutionProvenance(
        engine=DockingEngineIdentity(
            name="AutoDock Vina",
            version="1.2.7",
        ),
        parameters=(
            ExecutionParameter(
                name="generated_parameter",
                value=parameter_value,
            ),
        ),
        input_artifacts=(
            InputArtifactDigest(role="receptor", sha256="a" * 64),
            InputArtifactDigest(role="ligand", sha256="b" * 64),
        ),
        output_artifacts=(
            (OutputArtifactDigest(role="poses", sha256="c" * 64),) if success else ()
        ),
        associated_artifacts=(
            AssociatedArtifactDigest(role="context", sha256="d" * 64),
        ),
        started_at=datetime(2026, 9, 30, 0, 0, tzinfo=UTC),
        finished_at=datetime(2026, 9, 30, 0, 1, tzinfo=UTC),
        exit_code=0 if success else 124,
        retry_of_execution_id=retry_of_execution_id,
    )


def _success(
    *,
    execution_serial: int,
    parameter_value: ExecutionParameterValue,
    score_value: float,
    retry_of_execution_id: str | None = None,
) -> DockingExecutionSuccess:
    compound = _compound()
    receptor_state = _receptor_state()
    pose = PoseIdentity(
        pose_id=_serial_id("POSE", execution_serial),
        compound=compound,
        receptor_state=receptor_state,
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(
                frame_id=_serial_id("CFRAME", execution_serial),
                description="generated Vina output frame",
            ),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=score_value,
                    y=1.25,
                    z=-2.5,
                ),
            ),
        ),
    )
    result = DockingResultIdentity(
        result_id=_serial_id("DRESULT", execution_serial),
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
                        value=score_value,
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
        execution_id=_serial_id("DEXEC", execution_serial),
        compound=compound,
        receptor_state=receptor_state,
        provenance=_provenance(
            parameter_value=parameter_value,
            retry_of_execution_id=retry_of_execution_id,
            success=True,
        ),
        result=result,
    )


def _failure(
    *,
    execution_serial: int,
    parameter_value: ExecutionParameterValue,
    category: DockingFailureCategory,
) -> DockingExecutionFailure:
    return DockingExecutionFailure(
        execution_id=_serial_id("DEXEC", execution_serial),
        compound=_compound(),
        receptor_state=_receptor_state(),
        provenance=_provenance(
            parameter_value=parameter_value,
            retry_of_execution_id=None,
            success=False,
        ),
        failure=DockingFailure(
            stage=DockingFailureStage.ENGINE_EXECUTION,
            category=category,
            message="Generated engine failure.",
            diagnostics=("generated diagnostic",),
        ),
    )


@st.composite
def _run_manifests(draw: st.DrawFn) -> RunManifest:
    run_serial = draw(st.integers(min_value=1, max_value=999_998))
    execution_serial = draw(st.integers(min_value=1, max_value=999_998))
    parameter_value = draw(_PARAMETER_VALUE)
    score_value = draw(_DYADIC_FLOAT)
    category = draw(_FAILURE_CATEGORIES)
    shape = draw(_RUN_SHAPES)
    has_parent = draw(st.booleans())

    parent_run = (
        RunIdentity(run_id=_serial_id("RUN", run_serial + 1)) if has_parent else None
    )
    if shape == "empty":
        executions = ()
    elif shape == "failure":
        executions = (
            _failure(
                execution_serial=execution_serial,
                parameter_value=parameter_value,
                category=category,
            ),
        )
    elif shape == "success":
        executions = (
            _success(
                execution_serial=execution_serial,
                parameter_value=parameter_value,
                score_value=score_value,
            ),
        )
    else:
        failure_id = _serial_id("DEXEC", execution_serial)
        executions = (
            _failure(
                execution_serial=execution_serial,
                parameter_value=parameter_value,
                category=category,
            ),
            _success(
                execution_serial=execution_serial + 1,
                parameter_value=parameter_value,
                score_value=score_value,
                retry_of_execution_id=failure_id,
            ),
        )

    return RunManifest(
        run=RunIdentity(run_id=_serial_id("RUN", run_serial)),
        parent_run=parent_run,
        executions=executions,
    )


@given(manifest=_run_manifests())
def test_generated_run_manifest_render_parse_render_is_byte_stable(
    manifest: RunManifest,
) -> None:
    rendered = render_run_manifest(manifest)

    reparsed = parse_run_manifest(rendered)

    assert render_run_manifest(reparsed) == rendered
