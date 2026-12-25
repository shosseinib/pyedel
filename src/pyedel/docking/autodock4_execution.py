"""Effectful AutoDock4 execution and provenance boundary."""

import errno
import hashlib
import os
import re
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from pyedel.config import RuntimeConfig
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.autodock4 import (
    AutoDock4ExecutionPlan,
    AutoDock4Parameters,
    AutoDock4Planner,
)
from pyedel.docking.autodock4_results import AutoDock4ResultContextError
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
    DockingLoadedResult,
    ExecutionParameter,
    InputArtifactDigest,
    OutputArtifactDigest,
)


__all__ = [
    "AutoDock4Adapter",
    "AutoDock4ResultLoader",
]


_AFFINITY_MAP_ROLE_PREFIX = "affinity_map:"
_AUTODOCK4_VERSION_PATTERN = re.compile(
    r"\bAutoDock\s+([0-9]+(?:\.[0-9]+){1,2}(?:[-+][A-Za-z0-9._-]+)?)\b",
    re.IGNORECASE,
)
_DLG_RELEASE_PATTERN = re.compile(
    r"\bAutoDock\s+[0-9.]+\s+Release\s+"
    r"([0-9]+(?:\.[0-9]+){1,2}(?:[-+][A-Za-z0-9._-]+)?)\b",
    re.IGNORECASE,
)
_RESOURCE_ERRNOS = frozenset(
    {
        errno.ENOMEM,
        errno.ENOSPC,
        errno.EMFILE,
        errno.ENFILE,
        getattr(errno, "EDQUOT", -1),
    }
)


class AutoDock4ResultLoader(Protocol):
    """Convert one completed AutoDock4 DLG into a docking result identity."""

    def __call__(
        self,
        *,
        execution_id: str,
        output_path: Path,
        request: DockingExecutionRequest,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> DockingLoadedResult:
        """Load and validate one completed AutoDock4 docking log."""
        ...


def _canonical_version(value: str) -> str:
    """Normalize one version token for identity comparison only."""
    return value.strip().lstrip("vV")


def _detected_engine_identity(
    stdout: str | None,
    stderr: str | None,
) -> DockingEngineIdentity | None:
    """Recover one unambiguous AutoDock4 identity from version output."""
    text = "\n".join(filter(None, (stdout or "", stderr or "")))
    versions = tuple(
        dict.fromkeys(
            map(
                _canonical_version,
                _AUTODOCK4_VERSION_PATTERN.findall(text),
            )
        )
    )
    if len(versions) != 1:
        return None

    return DockingEngineIdentity(
        name="AutoDock4",
        version=versions[0],
    )


def _engine_matches_expected_version(
    *,
    expected: DockingEngineIdentity,
    detected: DockingEngineIdentity,
) -> bool:
    """Return whether the observed AutoDock4 version matches expectation."""
    if expected.version is None:
        return True
    if detected.version is None:
        return False
    return _canonical_version(expected.version) == _canonical_version(detected.version)


def _resource_failure_category(exc: OSError) -> DockingFailureCategory:
    """Classify operating-system resource failures explicitly."""
    if exc.errno in _RESOURCE_ERRNOS:
        return DockingFailureCategory.RESOURCE_EXHAUSTED
    return DockingFailureCategory.ENGINE_ERROR


def _sha256_file(path: Path) -> str:
    """Compute a SHA-256 digest for one execution artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _diagnostics(
    stdout: str | None,
    stderr: str | None,
) -> tuple[str, ...]:
    """Build bounded diagnostics from captured process streams."""
    items: list[str] = []
    for label, value in (("stdout", stdout), ("stderr", stderr)):
        if value is None:
            continue
        stripped = value.strip()
        if not stripped:
            continue
        items.append(f"{label}: {stripped[:4000]}")
    return tuple(items)


def _exception_diagnostics(exc: BaseException) -> tuple[str, ...]:
    """Return one valid diagnostic tuple for a caught exception."""
    text = str(exc).strip()
    if not text:
        return ()
    return (text,)


def _timeout_text(value: str | bytes | None) -> str | None:
    """Normalize TimeoutExpired captured streams for diagnostics."""
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _input_path(
    request: DockingExecutionRequest,
    role: str,
) -> Path:
    """Return the unique path for one role already validated by planning."""
    matches = tuple(
        artifact.path
        for artifact in request.inputs
        if artifact.role.casefold() == role.casefold()
    )
    if len(matches) != 1:
        raise ValueError(f"AutoDock4 execution requires exactly one {role!r} input.")
    return matches[0]


def _ordered_engine_input_paths(
    *,
    request: DockingExecutionRequest,
    parameters: AutoDock4Parameters,
) -> tuple[tuple[str, Path], ...]:
    """Return direct AutoDock4 inputs in deterministic DPF-consumption order."""
    return (
        ("ligand", _input_path(request, "ligand")),
        ("grid_field", _input_path(request, "grid_field")),
        *tuple(
            (
                f"{_AFFINITY_MAP_ROLE_PREFIX}{atom_type}",
                _input_path(
                    request,
                    f"{_AFFINITY_MAP_ROLE_PREFIX}{atom_type}",
                ),
            )
            for atom_type in parameters.ligand_types
        ),
        (
            "electrostatic_map",
            _input_path(request, "electrostatic_map"),
        ),
        (
            "desolvation_map",
            _input_path(request, "desolvation_map"),
        ),
    )


def _hash_engine_inputs(
    *,
    request: DockingExecutionRequest,
    parameters: AutoDock4Parameters,
) -> tuple[InputArtifactDigest, ...]:
    """Hash direct external inputs in the same semantic order as the DPF."""
    return tuple(
        InputArtifactDigest(role=role, sha256=_sha256_file(path))
        for role, path in _ordered_engine_input_paths(
            request=request,
            parameters=parameters,
        )
    )


def _materialize_dpf(plan: AutoDock4ExecutionPlan) -> InputArtifactDigest:
    """Create the planned DPF exactly once and return its engine-input digest."""
    with plan.dpf_path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(plan.dpf_text)

    return InputArtifactDigest(
        role="docking_parameter_file",
        sha256=_sha256_file(plan.dpf_path),
    )


def _detected_dlg_engine(path: Path) -> DockingEngineIdentity | None:
    """Recover the AutoDock4 release banner without parsing scientific results."""
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        prefix = handle.read(64 * 1024)

    versions = tuple(
        dict.fromkeys(
            map(
                _canonical_version,
                _DLG_RELEASE_PATTERN.findall(prefix),
            )
        )
    )
    if len(versions) != 1:
        return None

    return DockingEngineIdentity(
        name="AutoDock4",
        version=versions[0],
    )


class AutoDock4Adapter:
    """External-process adapter for one planned AutoDock4 execution."""

    __slots__ = ("_planner", "_result_loader")

    def __init__(
        self,
        *,
        executable: Path,
        version: str | None,
        result_loader: AutoDock4ResultLoader,
    ) -> None:
        """Configure AutoDock4 planning, expected identity, and result loading."""
        if not callable(result_loader):
            raise ValueError("result_loader must be callable.")

        self._planner = AutoDock4Planner(
            executable=executable,
            version=version,
        )
        self._result_loader = result_loader

    @property
    def engine(self) -> DockingEngineIdentity:
        """Return the configured AutoDock4 identity expectation."""
        return self._planner.engine

    def plan(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: AutoDock4Parameters,
        runtime: RuntimeConfig,
    ) -> AutoDock4ExecutionPlan:
        """Delegate deterministic planning to the pure AutoDock4 planner."""
        return self._planner.plan(
            execution_id=execution_id,
            request=request,
            parameters=parameters,
            runtime=runtime,
        )

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: AutoDock4Parameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        """Execute one AutoDock4 plan and preserve explicit I/O provenance."""
        plan = self.plan(
            execution_id=execution_id,
            request=request,
            parameters=parameters,
            runtime=runtime,
        )

        if runtime.execution.dry_run:
            raise ValueError(
                "dry_run execution does not create a docking outcome; "
                "use plan() to inspect the AutoDock4 command and DPF."
            )

        started_at = datetime.now(UTC)
        validation_failure = self._validate_effectful_inputs(
            execution_id=execution_id,
            request=request,
            parameters=parameters,
            plan=plan,
            started_at=started_at,
        )
        if validation_failure is not None:
            return validation_failure

        try:
            runtime.paths.work_root.mkdir(parents=True, exist_ok=True)
            runtime.paths.output_root.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            category = (
                DockingFailureCategory.RESOURCE_EXHAUSTED
                if exc.errno in _RESOURCE_ERRNOS
                else DockingFailureCategory.INVALID_INPUT
            )
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=category,
                message=("PyEDEL could not prepare the AutoDock4 runtime directories."),
                diagnostics=_exception_diagnostics(exc),
            )

        detected_engine, probe_failure = self._probe_engine(
            execution_id=execution_id,
            request=request,
            plan=plan,
            runtime=runtime,
            started_at=started_at,
        )
        if probe_failure is not None:
            return probe_failure
        if detected_engine is None:
            raise RuntimeError("AutoDock4 version probe returned no outcome.")

        try:
            input_artifacts = _hash_engine_inputs(
                request=request,
                parameters=parameters,
            )
        except OSError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="An AutoDock4 input artifact could not be hashed.",
                diagnostics=_exception_diagnostics(exc),
                engine=detected_engine,
            )

        try:
            dpf_artifact = _materialize_dpf(plan)
        except FileExistsError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="The planned AutoDock4 DPF path already exists.",
                diagnostics=_exception_diagnostics(exc),
                engine=detected_engine,
            )
        except OSError as exc:
            category = (
                DockingFailureCategory.RESOURCE_EXHAUSTED
                if exc.errno in _RESOURCE_ERRNOS
                else DockingFailureCategory.INVALID_INPUT
            )
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=category,
                message="PyEDEL could not materialize the AutoDock4 DPF.",
                diagnostics=_exception_diagnostics(exc),
                engine=detected_engine,
            )

        input_artifacts = (*input_artifacts, dpf_artifact)

        try:
            completed = subprocess.run(
                plan.argv,
                cwd=runtime.paths.work_root,
                capture_output=True,
                text=True,
                timeout=runtime.execution.timeout_seconds,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.TIMEOUT,
                message="AutoDock4 exceeded the configured timeout.",
                diagnostics=_diagnostics(
                    _timeout_text(exc.stdout),
                    _timeout_text(exc.stderr),
                ),
                engine=detected_engine,
            )
        except OSError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=_resource_failure_category(exc),
                message="AutoDock4 could not be started.",
                diagnostics=_exception_diagnostics(exc),
                engine=detected_engine,
            )

        finished_at = datetime.now(UTC)
        diagnostics = _diagnostics(completed.stdout, completed.stderr)

        if completed.returncode != 0:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.ENGINE_ERROR,
                message="AutoDock4 exited with a non-zero status.",
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        if not plan.dlg_path.is_file():
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.MISSING_OUTPUT,
                message="AutoDock4 did not produce the expected DLG output.",
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        try:
            dlg_engine = _detected_dlg_engine(plan.dlg_path)
        except OSError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message="The AutoDock4 DLG could not be read for validation.",
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )

        if dlg_engine is None or not _engine_matches_expected_version(
            expected=detected_engine,
            detected=dlg_engine,
        ):
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=(
                    "The AutoDock4 DLG release banner is missing or "
                    "inconsistent with the executed binary."
                ),
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        try:
            output_artifacts = (
                OutputArtifactDigest(
                    role="docking_log",
                    sha256=_sha256_file(plan.dlg_path),
                ),
            )
        except OSError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=(),
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message="The AutoDock4 DLG could not be hashed.",
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )

        try:
            loaded_result = self._result_loader(
                execution_id=execution_id,
                output_path=plan.dlg_path,
                request=request,
                input_artifacts=input_artifacts,
            )
        except AutoDock4ResultContextError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=output_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message="AutoDock4 result context could not be applied.",
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )
        except (OSError, ValueError) as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=output_artifacts,
                stage=DockingFailureStage.OUTPUT_PARSING,
                category=DockingFailureCategory.PARSING_ERROR,
                message="AutoDock4 DLG output could not be parsed.",
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )

        if not has_runtime_type(loaded_result, DockingLoadedResult):
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                output_artifacts=output_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=("AutoDock4 result loader must return a DockingLoadedResult."),
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        provenance = DockingExecutionProvenance(
            engine=detected_engine,
            parameters=plan.planned_parameters,
            input_artifacts=input_artifacts,
            output_artifacts=output_artifacts,
            associated_artifacts=loaded_result.associated_artifacts,
            started_at=started_at,
            finished_at=finished_at,
            exit_code=completed.returncode,
        )

        try:
            return DockingExecutionSuccess(
                execution_id=execution_id,
                compound=request.compound,
                receptor_state=request.receptor_state,
                provenance=provenance,
                result=loaded_result.result,
            )
        except ValueError as exc:
            return DockingExecutionFailure(
                execution_id=execution_id,
                compound=request.compound,
                receptor_state=request.receptor_state,
                provenance=provenance,
                failure=DockingFailure(
                    stage=DockingFailureStage.OUTPUT_VALIDATION,
                    category=DockingFailureCategory.INVALID_OUTPUT,
                    message=(
                        "AutoDock4 result identity is inconsistent with the "
                        "execution context."
                    ),
                    diagnostics=diagnostics + _exception_diagnostics(exc),
                ),
            )

    def _validate_effectful_inputs(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: AutoDock4Parameters,
        plan: AutoDock4ExecutionPlan,
        started_at: datetime,
    ) -> DockingExecutionFailure | None:
        """Validate executable, direct inputs, and output-path collisions."""
        executable = Path(plan.argv[0])
        if not executable.is_file() or not os.access(executable, os.X_OK):
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="AutoDock4 executable is missing or not executable.",
                diagnostics=(),
            )

        try:
            engine_inputs = _ordered_engine_input_paths(
                request=request,
                parameters=parameters,
            )
        except ValueError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="AutoDock4 direct input roles could not be resolved.",
                diagnostics=_exception_diagnostics(exc),
            )

        missing_inputs = tuple(
            (role, path) for role, path in engine_inputs if not path.is_file()
        )
        if missing_inputs:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="One or more AutoDock4 input artifacts are missing.",
                diagnostics=tuple(f"{role}: {path}" for role, path in missing_inputs),
            )

        existing_paths = tuple(
            filter(
                Path.exists,
                (plan.dpf_path, plan.dlg_path),
            )
        )
        if existing_paths:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message=(
                    "One or more planned AutoDock4 execution paths already exist."
                ),
                diagnostics=tuple(map(str, existing_paths)),
            )

        return None

    def _probe_engine(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        plan: AutoDock4ExecutionPlan,
        runtime: RuntimeConfig,
        started_at: datetime,
    ) -> tuple[DockingEngineIdentity | None, DockingExecutionFailure | None]:
        """Verify the executable identity before starting the docking run."""
        try:
            completed = subprocess.run(
                (plan.argv[0], "-version"),
                cwd=runtime.paths.work_root,
                capture_output=True,
                text=True,
                timeout=runtime.execution.timeout_seconds,
                check=False,
                shell=False,
            )
        except subprocess.TimeoutExpired as exc:
            return None, self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.TIMEOUT,
                message="AutoDock4 version discovery exceeded the timeout.",
                diagnostics=_diagnostics(
                    _timeout_text(exc.stdout),
                    _timeout_text(exc.stderr),
                ),
            )
        except OSError as exc:
            return None, self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=_resource_failure_category(exc),
                message="AutoDock4 version discovery could not be started.",
                diagnostics=_exception_diagnostics(exc),
            )

        diagnostics = _diagnostics(completed.stdout, completed.stderr)
        if completed.returncode != 0:
            return None, self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=completed.returncode,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.ENGINE_ERROR,
                message="AutoDock4 version discovery exited non-zero.",
                diagnostics=diagnostics,
            )

        detected_engine = _detected_engine_identity(
            completed.stdout,
            completed.stderr,
        )
        if detected_engine is None:
            return None, self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=completed.returncode,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message=(
                    "PyEDEL could not recover the AutoDock4 version from "
                    "the executable version output."
                ),
                diagnostics=diagnostics,
            )

        if not _engine_matches_expected_version(
            expected=self.engine,
            detected=detected_engine,
        ):
            return None, self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=completed.returncode,
                input_artifacts=(),
                output_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message=(
                    "The detected AutoDock4 version does not match the "
                    "configured installation identity."
                ),
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        return detected_engine, None

    def _failure(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: tuple[ExecutionParameter, ...],
        started_at: datetime,
        finished_at: datetime,
        exit_code: int | None,
        input_artifacts: tuple[InputArtifactDigest, ...],
        output_artifacts: tuple[OutputArtifactDigest, ...],
        stage: DockingFailureStage,
        category: DockingFailureCategory,
        message: str,
        diagnostics: tuple[str, ...],
        engine: DockingEngineIdentity | None = None,
    ) -> DockingExecutionFailure:
        """Build one AutoDock4 failure with consistent provenance."""
        provenance = DockingExecutionProvenance(
            engine=self.engine if engine is None else engine,
            parameters=parameters,
            input_artifacts=input_artifacts,
            output_artifacts=output_artifacts,
            started_at=started_at,
            finished_at=finished_at,
            exit_code=exit_code,
        )
        return DockingExecutionFailure(
            execution_id=execution_id,
            compound=request.compound,
            receptor_state=request.receptor_state,
            provenance=provenance,
            failure=DockingFailure(
                stage=stage,
                category=category,
                message=message,
                diagnostics=diagnostics,
            ),
        )
