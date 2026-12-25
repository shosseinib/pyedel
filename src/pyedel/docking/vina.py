"""AutoDock Vina command planning and external-process adapter."""

import errno
import hashlib
import math
import os
import re
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, Protocol, cast

from pyedel.config import RuntimeConfig
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.executions import (
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    DockingLoadedResult,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
    ExecutionParameter,
    InputArtifactDigest,
    OutputArtifactDigest,
)
from pyedel.docking.vina_results import (
    VinaResultContextError,
    apply_vina_scoring_provenance,
)


__all__ = [
    "VinaAdapter",
    "VinaParameters",
    "VinaExecutionPlan",
    "VinaResultLoader",
]


_EXECUTION_ID_PATTERN = re.compile(r"DEXEC_[0-9]{6}")
_RANDOM_SEED_PATTERN = re.compile(r"random seed:\s*(-?[0-9]+)", re.IGNORECASE)
_VINA_VERSION_PATTERN = re.compile(
    r"^\s*AutoDock Vina\s+v?([0-9]+(?:\.[0-9]+){1,2}(?:[-+][A-Za-z0-9._-]+)?)\s*$",
    re.IGNORECASE | re.MULTILINE,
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

_VINA_WEIGHT_DEFAULTS = (
    ("weight_gauss1", -0.035579),
    ("weight_gauss2", -0.005156),
    ("weight_repulsion", 0.840245),
    ("weight_hydrophobic", -0.035069),
    ("weight_hydrogen", -0.587439),
    ("weight_glue", 50.0),
    ("weight_rot", 0.05846),
)
_VINARDO_WEIGHT_DEFAULTS = (
    ("weight_vinardo_gauss1", -0.045),
    ("weight_vinardo_repulsion", 0.8),
    ("weight_vinardo_hydrophobic", -0.035),
    ("weight_vinardo_hydrogen", -0.600),
    ("weight_glue", 50.0),
    ("weight_vinardo_rot", 0.05846),
)

_GLOBAL_SEARCH_DEFAULTS = {
    "exhaustiveness": 1,
    "max_evals": 0,
    "num_modes": 9,
    "min_rmsd": 1.0,
    "energy_range": 3.0,
}


class VinaResultLoader(Protocol):
    """Convert one completed Vina pose output into a docking result identity."""

    def __call__(
        self,
        *,
        execution_id: str,
        output_path: Path,
        request: DockingExecutionRequest,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> DockingLoadedResult:
        """Load and validate one completed Vina pose output."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaExecutionPlan:
    """Immutable pure plan for one single-ligand Vina execution."""

    argv: tuple[str, ...]
    output_path: Path
    planned_parameters: tuple[ExecutionParameter, ...]

    def __post_init__(self) -> None:
        """Validate command and normalized planned provenance."""
        if not has_runtime_type(self.argv, tuple) or not self.argv:
            raise ValueError("argv must be a non-empty tuple.")

        if not all(
            map(lambda item: has_runtime_type(item, str) and bool(item), self.argv)
        ):
            raise ValueError("Every argv item must be a non-empty string.")

        if (
            not has_runtime_type(self.output_path, Path)
            or not self.output_path.is_absolute()
        ):
            raise ValueError("output_path must be an absolute pathlib.Path.")

        if not has_runtime_type(self.planned_parameters, tuple):
            raise ValueError("planned_parameters must be a tuple.")

        if not all(
            map(
                lambda item: has_runtime_type(item, ExecutionParameter),
                self.planned_parameters,
            )
        ):
            raise ValueError(
                "Every planned_parameters item must be an ExecutionParameter."
            )

        names = tuple(
            map(
                lambda item: item.name.casefold(),
                self.planned_parameters,
            )
        )
        if len(set(names)) != len(names):
            raise ValueError("planned_parameters must not contain duplicate names.")


def _clean_text(field_name: str, value: str) -> None:
    """Validate required text without rewriting stored content."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _validate_execution_id(value: str) -> None:
    """Validate a docking execution identifier before deriving paths."""
    _clean_text("execution_id", value)

    if _EXECUTION_ID_PATTERN.fullmatch(value) is None:
        raise ValueError("execution_id must use the form DEXEC_<six_digit_serial>.")

    if value.endswith("_000000"):
        raise ValueError("execution_id serial must be between 000001 and 999999.")


def _finite_number(field_name: str, value: object) -> float:
    """Return one finite real value while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a finite real number.")

    converted = float(value)
    if not math.isfinite(converted):
        raise ValueError(f"{field_name} must be a finite real number.")

    return converted


def _vector3(
    field_name: str,
    value: object,
    *,
    positive: bool,
) -> tuple[float, float, float]:
    """Validate a three-component Cartesian vector."""
    if not isinstance(value, tuple):
        raise ValueError(f"{field_name} must be a three-item tuple.")
    items = cast(tuple[object, ...], value)
    if len(items) != 3:
        raise ValueError(f"{field_name} must be a three-item tuple.")

    converted = tuple(
        map(
            lambda item: _finite_number(field_name, item),
            items,
        )
    )

    if positive and not all(map(lambda item: item > 0, converted)):
        raise ValueError(f"Every {field_name} value must be positive.")

    first, second, third = converted
    return first, second, third


def _integer(field_name: str, value: object) -> int:
    """Validate one integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer.")
    return value


def _nonnegative_int(field_name: str, value: object) -> int:
    """Validate a non-negative integer while rejecting booleans."""
    converted = _integer(field_name, value)
    if converted < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")
    return converted


def _positive_int(field_name: str, value: object) -> int:
    """Validate a positive integer while rejecting booleans."""
    converted = _integer(field_name, value)
    if converted <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return converted


def _verbosity(value: object) -> int:
    """Validate Vina CLI verbosity."""
    converted = _nonnegative_int("verbosity", value)
    if converted not in {0, 1, 2}:
        raise ValueError("verbosity must be one of 0, 1, or 2.")
    return converted


def _positive_number(field_name: str, value: object) -> float:
    """Validate a positive finite real value."""
    converted = _finite_number(field_name, value)
    if converted <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return converted


def _nonnegative_number(field_name: str, value: object) -> float:
    """Validate a finite non-negative real value."""
    converted = _finite_number(field_name, value)
    if converted < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return converted


def _bool_parameter(field_name: str, value: object) -> bool:
    """Validate a strict boolean execution parameter."""
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a bool.")
    return value


def _scoring(value: object) -> Literal["vina", "vinardo"]:
    """Validate a scoring function supported by the initial Vina adapter."""
    if not isinstance(value, str):
        raise ValueError("scoring must be a string.")

    normalized = value.casefold()
    if normalized == "ad4":
        raise ValueError(
            "scoring='ad4' requires affinity-map artifact semantics that "
            "are not implemented in this adapter yet."
        )
    if normalized not in {"vina", "vinardo"}:
        raise ValueError("scoring must be either 'vina' or 'vinardo'.")

    return cast(Literal["vina", "vinardo"], normalized)


def _optional_weight(field_name: str, value: float | None) -> float | None:
    """Normalize one optional scoring-function weight."""
    if value is None:
        return None
    return _finite_number(field_name, value)


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaParameters:
    """User-facing AutoDock Vina configuration for one execution.

    ``cpu=0`` delegates CPU selection to ``RuntimeConfig.resources.max_workers``
    during pure planning. PyEDEL deliberately uses ``exhaustiveness=1`` as its
    project default rather than inheriting Vina's upstream CLI default.
    """

    center: tuple[float, float, float] | None = None
    size: tuple[float, float, float] | None = None
    scoring: Literal["vina", "vinardo"] = "vina"
    seed: int = 0
    cpu: int = 0
    exhaustiveness: int = 1
    max_evals: int = 0
    num_modes: int = 9
    min_rmsd: float = 1.0
    energy_range: float = 3.0
    spacing: float = 0.375
    verbosity: int = 1
    score_only: bool = False
    local_only: bool = False
    randomize_only: bool = False
    no_refine: bool = False
    autobox: bool = False
    force_even_voxels: bool = False
    unbound_energy: float | None = None
    weight_gauss1: float | None = None
    weight_gauss2: float | None = None
    weight_repulsion: float | None = None
    weight_hydrophobic: float | None = None
    weight_hydrogen: float | None = None
    weight_rot: float | None = None
    weight_vinardo_gauss1: float | None = None
    weight_vinardo_repulsion: float | None = None
    weight_vinardo_hydrophobic: float | None = None
    weight_vinardo_hydrogen: float | None = None
    weight_vinardo_rot: float | None = None
    weight_glue: float | None = None

    def __post_init__(self) -> None:
        """Validate and normalize configuration without filesystem I/O."""
        scoring = _scoring(self.scoring)
        object.__setattr__(self, "scoring", scoring)

        if self.center is not None:
            object.__setattr__(
                self,
                "center",
                _vector3("center", self.center, positive=False),
            )
        if self.size is not None:
            object.__setattr__(
                self,
                "size",
                _vector3("size", self.size, positive=True),
            )

        object.__setattr__(self, "seed", _integer("seed", self.seed))
        object.__setattr__(self, "cpu", _nonnegative_int("cpu", self.cpu))
        object.__setattr__(
            self,
            "exhaustiveness",
            _positive_int("exhaustiveness", self.exhaustiveness),
        )
        object.__setattr__(
            self,
            "max_evals",
            _nonnegative_int("max_evals", self.max_evals),
        )
        object.__setattr__(
            self,
            "num_modes",
            _positive_int("num_modes", self.num_modes),
        )
        object.__setattr__(
            self,
            "min_rmsd",
            _positive_number("min_rmsd", self.min_rmsd),
        )
        object.__setattr__(
            self,
            "energy_range",
            _nonnegative_number("energy_range", self.energy_range),
        )
        object.__setattr__(
            self,
            "spacing",
            _positive_number("spacing", self.spacing),
        )
        object.__setattr__(self, "verbosity", _verbosity(self.verbosity))

        for name in (
            "score_only",
            "local_only",
            "randomize_only",
            "no_refine",
            "autobox",
            "force_even_voxels",
        ):
            object.__setattr__(
                self,
                name,
                _bool_parameter(name, getattr(self, name)),
            )

        for name in (
            "weight_gauss1",
            "weight_gauss2",
            "weight_repulsion",
            "weight_hydrophobic",
            "weight_hydrogen",
            "weight_rot",
            "weight_vinardo_gauss1",
            "weight_vinardo_repulsion",
            "weight_vinardo_hydrophobic",
            "weight_vinardo_hydrogen",
            "weight_vinardo_rot",
            "weight_glue",
        ):
            object.__setattr__(
                self,
                name,
                _optional_weight(name, getattr(self, name)),
            )

        active_modes = sum(
            map(int, (self.score_only, self.local_only, self.randomize_only))
        )
        if active_modes > 1:
            raise ValueError(
                "score_only, local_only, and randomize_only are mutually exclusive."
            )

        if self.score_only:
            raise ValueError(
                "score_only does not produce the pose result required by the "
                "current DockingResultIdentity execution path."
            )

        if self.autobox and not self.local_only:
            raise ValueError(
                "autobox is currently supported only with local_only=True."
            )

        if self.autobox:
            if self.center is not None or self.size is not None:
                raise ValueError("center and size must be omitted when autobox=True.")
        elif self.center is None or self.size is None:
            raise ValueError("center and size are required unless autobox=True.")

        if self.mode != "dock":
            nondefault = tuple(
                name
                for name, default in _GLOBAL_SEARCH_DEFAULTS.items()
                if getattr(self, name) != default
            )
            if nondefault:
                names = ", ".join(nondefault)
                raise ValueError(
                    f"Global-search parameter(s) are not used in {self.mode}: {names}."
                )

        if self.mode != "dock" and self.cpu != 0:
            raise ValueError(f"cpu is not used by {self.mode} and must remain 0.")

        if self.local_only and self.seed != 0:
            raise ValueError("seed is not used by local_only and must remain 0.")

        if self.randomize_only and self.seed != 0:
            raise ValueError(
                "Vina 1.2.7 randomize_only generates a separate randomization "
                "seed; a non-zero configured seed would not describe the "
                "actual randomization."
            )

        needs_generated_seed = (
            self.mode == "dock" and self.seed == 0
        ) or self.randomize_only
        if needs_generated_seed and self.verbosity == 0:
            raise ValueError(
                "verbosity must be 1 or 2 when Vina generates a random seed "
                "so PyEDEL can recover it for provenance."
            )

        if self.unbound_energy is not None:
            _finite_number("unbound_energy", self.unbound_energy)
            raise ValueError(
                "unbound_energy is only meaningful for score_only, which is "
                "not supported by the current DockingResultIdentity path."
            )

        if self.randomize_only and self.no_refine:
            raise ValueError(
                "no_refine is not used by randomize_only and must remain False."
            )

        vina_weight_names = (
            "weight_gauss1",
            "weight_gauss2",
            "weight_repulsion",
            "weight_hydrophobic",
            "weight_hydrogen",
            "weight_rot",
        )
        vinardo_weight_names = (
            "weight_vinardo_gauss1",
            "weight_vinardo_repulsion",
            "weight_vinardo_hydrophobic",
            "weight_vinardo_hydrogen",
            "weight_vinardo_rot",
        )
        irrelevant = (
            vinardo_weight_names if self.scoring == "vina" else vina_weight_names
        )
        explicitly_irrelevant = tuple(
            name for name in irrelevant if getattr(self, name) is not None
        )
        if explicitly_irrelevant:
            names = ", ".join(explicitly_irrelevant)
            raise ValueError(
                f"Weight parameter(s) not applicable to "
                f"scoring={self.scoring!r}: {names}."
            )

    @property
    def mode(self) -> Literal["dock", "local_only", "randomize_only"]:
        """Return the active supported Vina execution mode."""
        if self.randomize_only:
            return "randomize_only"
        if self.local_only:
            return "local_only"
        return "dock"


def _weight_parameters(
    parameters: VinaParameters,
) -> tuple[ExecutionParameter, ...]:
    """Normalize only the active scoring-function weights for planning."""
    defaults = (
        _VINA_WEIGHT_DEFAULTS
        if parameters.scoring == "vina"
        else _VINARDO_WEIGHT_DEFAULTS
    )
    return tuple(
        ExecutionParameter(
            name=name,
            value=(
                default
                if getattr(parameters, name) is None
                else getattr(parameters, name)
            ),
        )
        for name, default in defaults
    )


def _resolve_docking_cpu(
    parameters: VinaParameters,
    runtime: RuntimeConfig,
) -> int | None:
    """Resolve Vina docking CPU use against the runtime worker budget."""
    if parameters.mode != "dock":
        return None

    budget = runtime.resources.max_workers
    if parameters.cpu == 0:
        return budget

    if parameters.cpu > budget:
        raise ValueError(
            "cpu must not exceed runtime.resources.max_workers; "
            f"got cpu={parameters.cpu} and max_workers={budget}."
        )

    return parameters.cpu


def _planned_parameters(
    parameters: VinaParameters,
    *,
    docking_cpu: int | None,
) -> tuple[ExecutionParameter, ...]:
    """Project one typed Vina configuration into planned provenance."""
    items: list[ExecutionParameter] = [
        ExecutionParameter(name="scoring", value=parameters.scoring),
        ExecutionParameter(name="spacing", value=parameters.spacing),
        ExecutionParameter(name="verbosity", value=parameters.verbosity),
    ]

    if parameters.autobox:
        items.append(ExecutionParameter(name="autobox", value=True))
    else:
        if parameters.center is None or parameters.size is None:
            raise ValueError(
                "Validated Vina parameters must provide center and size "
                "when autobox is disabled."
            )
        items.extend(
            (
                ExecutionParameter(name="center", value=parameters.center),
                ExecutionParameter(name="size", value=parameters.size),
            )
        )

    if parameters.mode == "dock":
        if docking_cpu is None:
            raise ValueError("Docking plans require a resolved CPU value.")
        items.extend(
            (
                ExecutionParameter(name="cpu", value=docking_cpu),
                ExecutionParameter(name="seed", value=parameters.seed),
                ExecutionParameter(
                    name="exhaustiveness",
                    value=parameters.exhaustiveness,
                ),
                ExecutionParameter(name="max_evals", value=parameters.max_evals),
                ExecutionParameter(name="num_modes", value=parameters.num_modes),
                ExecutionParameter(name="min_rmsd", value=parameters.min_rmsd),
                ExecutionParameter(
                    name="energy_range",
                    value=parameters.energy_range,
                ),
            )
        )
    elif parameters.mode == "local_only":
        items.append(ExecutionParameter(name="local_only", value=True))
    else:
        items.append(ExecutionParameter(name="randomize_only", value=True))

    if parameters.no_refine:
        items.append(ExecutionParameter(name="no_refine", value=True))
    if parameters.force_even_voxels:
        items.append(ExecutionParameter(name="force_even_voxels", value=True))

    items.extend(_weight_parameters(parameters))
    return tuple(items)


def _input_path(request: DockingExecutionRequest, role: str) -> Path:
    """Return the unique Vina input path for one role."""
    matches = tuple(
        filter(
            lambda artifact: artifact.role.casefold() == role,
            request.inputs,
        )
    )

    if len(matches) != 1:
        raise ValueError(f"Vina requires exactly one {role!r} input artifact.")

    return matches[0].path


def _validate_vina_inputs(
    request: DockingExecutionRequest,
) -> tuple[Path, Path, Path | None]:
    """Validate the current single-ligand receptor input contract."""
    roles = tuple(map(lambda artifact: artifact.role.casefold(), request.inputs))
    allowed = {"receptor", "ligand", "flex"}

    if not set(roles).issubset(allowed):
        unknown = ", ".join(sorted(set(roles) - allowed))
        raise ValueError(f"Unsupported Vina input role(s): {unknown}.")

    if roles.count("receptor") != 1 or roles.count("ligand") != 1:
        raise ValueError(
            "Vina currently requires exactly one receptor and one ligand input."
        )

    if roles.count("flex") > 1:
        raise ValueError("Vina accepts at most one flex input artifact.")

    receptor = _input_path(request, "receptor")
    ligand = _input_path(request, "ligand")
    flex = _input_path(request, "flex") if roles.count("flex") == 1 else None

    for role, path in (
        ("receptor", receptor),
        ("ligand", ligand),
        ("flex", flex),
    ):
        if path is not None and path.suffix.casefold() != ".pdbqt":
            raise ValueError(f"Vina {role} input must use the .pdbqt suffix.")

    return receptor, ligand, flex


def _number_arg(value: float) -> str:
    """Format a finite command-line number deterministically."""
    return format(value, ".15g")


def _parameter_arg(
    argv: list[str],
    name: str,
    value: str | int | float,
) -> None:
    """Append one scalar long option to a mutable argv builder."""
    if isinstance(value, int):
        rendered = str(value)
    elif isinstance(value, float):
        rendered = _number_arg(value)
    else:
        rendered = value
    argv.extend((f"--{name}", rendered))


def _flag_arg(argv: list[str], name: str, enabled: bool) -> None:
    """Append one boolean switch only when enabled."""
    if enabled:
        argv.append(f"--{name}")


def _weight_args(
    argv: list[str],
    weights: tuple[ExecutionParameter, ...],
) -> None:
    """Append the active scoring-function weight family."""
    for parameter in weights:
        value = parameter.value
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Vina weight parameters must be numeric.")
        _parameter_arg(argv, parameter.name, float(value))


def _build_argv(
    *,
    executable: Path,
    receptor: Path,
    ligand: Path,
    flex: Path | None,
    output_path: Path,
    parameters: VinaParameters,
    docking_cpu: int | None,
) -> tuple[str, ...]:
    """Render one validated Vina configuration into a CLI argv tuple."""
    argv = [
        str(executable),
        "--receptor",
        str(receptor),
    ]

    if flex is not None:
        argv.extend(("--flex", str(flex)))

    argv.extend(
        (
            "--ligand",
            str(ligand),
            "--scoring",
            parameters.scoring,
        )
    )

    if parameters.autobox:
        argv.append("--autobox")
    else:
        if parameters.center is None or parameters.size is None:
            raise ValueError(
                "Validated Vina parameters must provide center and size "
                "when autobox is disabled."
            )
        for axis, value in zip(("x", "y", "z"), parameters.center):
            _parameter_arg(argv, f"center_{axis}", value)
        for axis, value in zip(("x", "y", "z"), parameters.size):
            _parameter_arg(argv, f"size_{axis}", value)

    if parameters.mode == "dock":
        if docking_cpu is None:
            raise ValueError("Docking commands require a resolved CPU value.")
        _parameter_arg(argv, "cpu", docking_cpu)
        _parameter_arg(argv, "seed", parameters.seed)
        _parameter_arg(argv, "exhaustiveness", parameters.exhaustiveness)
        _parameter_arg(argv, "max_evals", parameters.max_evals)
        _parameter_arg(argv, "num_modes", parameters.num_modes)
        _parameter_arg(argv, "min_rmsd", parameters.min_rmsd)
        _parameter_arg(argv, "energy_range", parameters.energy_range)
    elif parameters.mode == "local_only":
        _flag_arg(argv, "local_only", True)
    else:
        _flag_arg(argv, "randomize_only", True)

    _parameter_arg(argv, "spacing", parameters.spacing)
    _parameter_arg(argv, "verbosity", parameters.verbosity)
    _flag_arg(argv, "no_refine", parameters.no_refine)
    _flag_arg(
        argv,
        "force_even_voxels",
        parameters.force_even_voxels,
    )
    _weight_args(argv, _weight_parameters(parameters))

    argv.extend(("--out", str(output_path)))
    return tuple(argv)


def _canonical_version(value: str) -> str:
    """Normalize a Vina version string for exact installation comparison."""
    _clean_text("version", value)
    return value[1:] if value[:1].casefold() == "v" else value


def _detected_engine_identity(
    stdout: str | None,
    stderr: str | None,
) -> DockingEngineIdentity | None:
    """Recover one unambiguous AutoDock Vina identity from process output."""
    text = "\n".join(
        filter(
            None,
            (
                stdout or "",
                stderr or "",
            ),
        )
    )
    versions = tuple(
        dict.fromkeys(
            map(
                _canonical_version,
                _VINA_VERSION_PATTERN.findall(text),
            )
        )
    )
    if len(versions) != 1:
        return None

    return DockingEngineIdentity(
        name="AutoDock Vina",
        version=versions[0],
    )


def _engine_matches_expected_version(
    *,
    expected: DockingEngineIdentity,
    detected: DockingEngineIdentity,
) -> bool:
    """Return whether a detected Vina installation matches the expectation."""
    if expected.version is None:
        return True
    if detected.version is None:
        return False
    return _canonical_version(expected.version) == _canonical_version(detected.version)


def _resource_failure_category(exc: OSError) -> DockingFailureCategory:
    """Classify resource-related operating-system failures explicitly."""
    if exc.errno in _RESOURCE_ERRNOS:
        return DockingFailureCategory.RESOURCE_EXHAUSTED
    return DockingFailureCategory.ENGINE_ERROR


def _sha256_file(path: Path) -> str:
    """Compute a SHA-256 digest for one execution input artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _diagnostics(stdout: str | None, stderr: str | None) -> tuple[str, ...]:
    """Build bounded diagnostic strings from captured process streams."""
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
    """Return a valid diagnostic tuple for one caught exception."""
    text = str(exc).strip()
    if not text:
        return ()
    return (text,)


def _timeout_text(value: str | bytes | None) -> str | None:
    """Normalize a TimeoutExpired captured stream for diagnostics."""
    if value is None:
        return None
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value


def _parameter_value_from_provenance(
    parameters: tuple[ExecutionParameter, ...],
    name: str,
) -> object | None:
    """Return one normalized provenance parameter by name."""
    for parameter in parameters:
        if parameter.name.casefold() == name.casefold():
            return parameter.value
    return None


def _replace_parameter(
    parameters: tuple[ExecutionParameter, ...],
    *,
    name: str,
    value: int,
) -> tuple[ExecutionParameter, ...]:
    """Replace or append one integer provenance parameter."""
    replaced = False
    updated: list[ExecutionParameter] = []

    for parameter in parameters:
        if parameter.name.casefold() == name.casefold():
            updated.append(ExecutionParameter(name=name, value=value))
            replaced = True
        else:
            updated.append(parameter)

    if not replaced:
        updated.append(ExecutionParameter(name=name, value=value))

    return tuple(updated)


def _resolved_random_seed(
    *,
    parameters: tuple[ExecutionParameter, ...],
    stdout: str | None,
    stderr: str | None,
) -> int | None:
    """Return the Vina-generated seed when execution used one."""
    randomize_only = _parameter_value_from_provenance(
        parameters,
        "randomize_only",
    )
    configured_seed = _parameter_value_from_provenance(parameters, "seed")

    needs_resolution = randomize_only is True or configured_seed == 0
    if not needs_resolution:
        return None

    text = "\n".join(
        filter(
            None,
            (
                stdout or "",
                stderr or "",
            ),
        )
    )
    matches = _RANDOM_SEED_PATTERN.findall(text)
    if not matches:
        return None

    return int(matches[-1])


def _effective_provenance_parameters(
    *,
    planned_parameters: tuple[ExecutionParameter, ...],
    stdout: str | None,
    stderr: str | None,
) -> tuple[ExecutionParameter, ...]:
    """Resolve an upstream-generated random seed into execution provenance."""
    resolved = _resolved_random_seed(
        parameters=planned_parameters,
        stdout=stdout,
        stderr=stderr,
    )
    if resolved is None:
        return planned_parameters

    return _replace_parameter(
        planned_parameters,
        name="seed",
        value=resolved,
    )


class VinaAdapter:
    """External-process adapter for single-ligand AutoDock Vina execution."""

    __slots__ = ("_engine", "_executable", "_result_loader")

    def __init__(
        self,
        *,
        executable: Path,
        version: str | None,
        result_loader: VinaResultLoader,
    ) -> None:
        """Configure a Vina executable, expected version, and output loader."""
        if not has_runtime_type(executable, Path):
            raise ValueError("executable must be a pathlib.Path.")

        if not executable.is_absolute():
            raise ValueError("executable must be an absolute path.")

        if not callable(result_loader):
            raise ValueError("result_loader must be callable.")

        self._executable = executable
        self._engine = DockingEngineIdentity(
            name="AutoDock Vina",
            version=version,
        )
        self._result_loader = result_loader

    @property
    def engine(self) -> DockingEngineIdentity:
        """Return the configured AutoDock Vina identity expectation."""
        return self._engine

    def plan(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: VinaParameters,
        runtime: RuntimeConfig,
    ) -> VinaExecutionPlan:
        """Build one deterministic Vina command without filesystem I/O."""
        _validate_execution_id(execution_id)

        if not has_runtime_type(request, DockingExecutionRequest):
            raise ValueError("request must be a DockingExecutionRequest.")

        if not has_runtime_type(parameters, VinaParameters):
            raise ValueError("parameters must be a VinaParameters.")

        if not has_runtime_type(runtime, RuntimeConfig):
            raise ValueError("runtime must be a RuntimeConfig.")

        receptor, ligand, flex = _validate_vina_inputs(request)
        output_path = runtime.paths.output_root / f"{execution_id}_vina_out.pdbqt"

        docking_cpu = _resolve_docking_cpu(parameters, runtime)
        planned_parameters = _planned_parameters(
            parameters,
            docking_cpu=docking_cpu,
        )
        argv = _build_argv(
            executable=self._executable,
            receptor=receptor,
            ligand=ligand,
            flex=flex,
            output_path=output_path,
            parameters=parameters,
            docking_cpu=docking_cpu,
        )

        return VinaExecutionPlan(
            argv=argv,
            output_path=output_path,
            planned_parameters=planned_parameters,
        )

    def recover_interrupted(
        self,
        *,
        execution_id: str,
        runtime: RuntimeConfig,
    ) -> None:
        """Remove a stale partial output for a pending execution only.

        The production runner calls this only for items with no persisted
        success or failure. A recorded outcome is never removed.
        """
        _validate_execution_id(execution_id)
        if not has_runtime_type(runtime, RuntimeConfig):
            raise ValueError("runtime must be a RuntimeConfig.")
        path = runtime.paths.output_root / f"{execution_id}_vina_out.pdbqt"
        if path.exists():
            path.unlink()

    def execute(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: VinaParameters,
        runtime: RuntimeConfig,
    ) -> DockingExecutionOutcome:
        """Execute one planned Vina process and return an explicit outcome."""
        plan = self.plan(
            execution_id=execution_id,
            request=request,
            parameters=parameters,
            runtime=runtime,
        )

        if runtime.execution.dry_run:
            raise ValueError(
                "dry_run execution does not create a docking outcome; "
                "use plan() to inspect the Vina command."
            )

        started_at = datetime.now(UTC)

        validation_failure = self._validate_effectful_inputs(
            execution_id=execution_id,
            request=request,
            plan=plan,
            started_at=started_at,
        )
        if validation_failure is not None:
            return validation_failure

        try:
            input_artifacts = tuple(
                map(
                    lambda artifact: InputArtifactDigest(
                        role=artifact.role,
                        sha256=_sha256_file(artifact.path),
                    ),
                    request.inputs,
                )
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
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="A Vina input artifact could not be hashed.",
                diagnostics=_exception_diagnostics(exc),
            )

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
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=category,
                message="PyEDEL could not prepare the Vina runtime directories.",
                diagnostics=_exception_diagnostics(exc),
            )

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
            finished_at = datetime.now(UTC)
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=None,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.TIMEOUT,
                message="AutoDock Vina exceeded the configured timeout.",
                diagnostics=_diagnostics(
                    _timeout_text(exc.stdout),
                    _timeout_text(exc.stderr),
                ),
            )
        except OSError as exc:
            finished_at = datetime.now(UTC)
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=None,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=_resource_failure_category(exc),
                message="AutoDock Vina could not be started.",
                diagnostics=_exception_diagnostics(exc),
            )

        finished_at = datetime.now(UTC)
        diagnostics = _diagnostics(completed.stdout, completed.stderr)
        effective_parameters = _effective_provenance_parameters(
            planned_parameters=plan.planned_parameters,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
        detected_engine = _detected_engine_identity(
            completed.stdout,
            completed.stderr,
        )
        execution_engine = detected_engine or self.engine

        if completed.returncode != 0:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.ENGINE_EXECUTION,
                category=DockingFailureCategory.ENGINE_ERROR,
                message="AutoDock Vina exited with a non-zero status.",
                diagnostics=diagnostics,
                engine=execution_engine,
            )

        if detected_engine is None:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=(
                    "PyEDEL could not recover the AutoDock Vina version "
                    "from the captured process output."
                ),
                diagnostics=diagnostics,
            )

        if not _engine_matches_expected_version(
            expected=self.engine,
            detected=detected_engine,
        ):
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=(
                    "The executed AutoDock Vina version does not match the "
                    "configured installation identity."
                ),
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        configured_seed = _parameter_value_from_provenance(
            plan.planned_parameters,
            "seed",
        )
        randomize_only = _parameter_value_from_provenance(
            plan.planned_parameters,
            "randomize_only",
        )
        needs_resolved_seed = configured_seed == 0 or randomize_only is True
        if needs_resolved_seed and _parameter_value_from_provenance(
            effective_parameters,
            "seed",
        ) in {None, 0}:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=(
                    "AutoDock Vina generated a random seed but PyEDEL could "
                    "not recover it from the captured process output."
                ),
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        if not plan.output_path.is_file():
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.MISSING_OUTPUT,
                message="AutoDock Vina did not produce the expected output file.",
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        try:
            loaded_result = self._result_loader(
                execution_id=execution_id,
                output_path=plan.output_path,
                request=request,
                input_artifacts=input_artifacts,
            )
        except VinaResultContextError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message="AutoDock Vina result context could not be resolved.",
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )
        except (OSError, ValueError) as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_PARSING,
                category=DockingFailureCategory.PARSING_ERROR,
                message="AutoDock Vina output could not be parsed.",
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )

        if not has_runtime_type(loaded_result, DockingLoadedResult):
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=("Vina result loader must return a DockingLoadedResult."),
                diagnostics=diagnostics,
                engine=detected_engine,
            )

        scoring = _parameter_value_from_provenance(
            effective_parameters,
            "scoring",
        )
        if scoring not in {"vina", "vinardo"}:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=("AutoDock Vina scoring provenance is missing or invalid."),
                diagnostics=diagnostics,
                engine=detected_engine,
            )
        try:
            loaded_result = apply_vina_scoring_provenance(
                loaded_result,
                scoring=cast(Literal["vina", "vinardo"], scoring),
            )
        except ValueError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message=(
                    "AutoDock Vina result score semantics could not be bound "
                    "to the executed scoring function."
                ),
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )

        try:
            output_arts = (
                OutputArtifactDigest(
                    role="vina_poses",
                    sha256=_sha256_file(plan.output_path),
                ),
            )
        except OSError as exc:
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=effective_parameters,
                started_at=started_at,
                finished_at=finished_at,
                exit_code=completed.returncode,
                input_artifacts=input_artifacts,
                stage=DockingFailureStage.OUTPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_OUTPUT,
                message="PyEDEL could not hash the Vina pose output.",
                diagnostics=diagnostics + _exception_diagnostics(exc),
                engine=detected_engine,
            )

        provenance = DockingExecutionProvenance(
            engine=detected_engine,
            parameters=effective_parameters,
            input_artifacts=input_artifacts,
            output_artifacts=output_arts,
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
                        "Vina result identity is inconsistent with the "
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
        plan: VinaExecutionPlan,
        started_at: datetime,
    ) -> DockingExecutionFailure | None:
        """Validate executable, input files, and output collision."""
        if not self._executable.is_file() or not os.access(
            self._executable,
            os.X_OK,
        ):
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="AutoDock Vina executable is missing or not executable.",
                diagnostics=(),
            )

        missing_inputs = tuple(
            filter(
                lambda artifact: not artifact.path.is_file(),
                request.inputs,
            )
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
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="One or more Vina input artifacts are missing.",
                diagnostics=tuple(
                    map(
                        lambda artifact: f"{artifact.role}: {artifact.path}",
                        missing_inputs,
                    )
                ),
            )

        if plan.output_path.exists():
            return self._failure(
                execution_id=execution_id,
                request=request,
                parameters=plan.planned_parameters,
                started_at=started_at,
                finished_at=datetime.now(UTC),
                exit_code=None,
                input_artifacts=(),
                stage=DockingFailureStage.INPUT_VALIDATION,
                category=DockingFailureCategory.INVALID_INPUT,
                message="The planned Vina output path already exists.",
                diagnostics=(str(plan.output_path),),
            )

        return None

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
        stage: DockingFailureStage,
        category: DockingFailureCategory,
        message: str,
        diagnostics: tuple[str, ...],
        engine: DockingEngineIdentity | None = None,
    ) -> DockingExecutionFailure:
        """Build one failure outcome with consistent provenance."""
        provenance = DockingExecutionProvenance(
            engine=self.engine if engine is None else engine,
            parameters=parameters,
            input_artifacts=input_artifacts,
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
