"""Pure AutoDock4 configuration and DPF/command planning contracts."""

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from pyedel.config import RuntimeConfig
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
from pyedel.docking.executions import DockingEngineIdentity, ExecutionParameter


__all__ = [
    "AutoDock4ExecutionPlan",
    "AutoDock4Parameters",
    "AutoDock4Planner",
]


_EXECUTION_ID_PATTERN = re.compile(r"DEXEC_[0-9]{6}")
_AFFINITY_MAP_ROLE_PREFIX = "affinity_map:"


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4ExecutionPlan:
    """Immutable pure plan for one AutoDock4 single-ligand execution."""

    argv: tuple[str, ...]
    dpf_path: Path
    dlg_path: Path
    dpf_text: str
    planned_parameters: tuple[ExecutionParameter, ...]

    def __post_init__(self) -> None:
        """Validate planned command, paths, DPF text, and provenance."""
        if not has_runtime_type(self.argv, tuple) or not self.argv:
            raise ValueError("argv must be a non-empty tuple.")

        if not all(
            map(lambda item: has_runtime_type(item, str) and bool(item), self.argv)
        ):
            raise ValueError("Every argv item must be a non-empty string.")

        _validate_absolute_path("dpf_path", self.dpf_path)
        _validate_absolute_path("dlg_path", self.dlg_path)

        if self.dpf_path.suffix.casefold() != ".dpf":
            raise ValueError("dpf_path must use the .dpf suffix.")

        if self.dlg_path.suffix.casefold() != ".dlg":
            raise ValueError("dlg_path must use the .dlg suffix.")

        if not has_runtime_type(self.dpf_text, str) or not self.dpf_text:
            raise ValueError("dpf_text must be a non-empty string.")

        if not self.dpf_text.endswith("\n"):
            raise ValueError("dpf_text must end with a newline.")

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


def _clean_text(field_name: str, value: object) -> str:
    """Validate source-faithful text without rewriting it."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")

    return value


def _validate_absolute_path(field_name: str, value: Path) -> None:
    """Validate one explicit absolute path without filesystem I/O."""
    if not has_runtime_type(value, Path):
        raise ValueError(f"{field_name} must be a pathlib.Path.")

    if not value.is_absolute():
        raise ValueError(f"{field_name} must be an absolute path.")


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


def _positive_number(field_name: str, value: object) -> float:
    """Validate a positive finite real value."""
    converted = _finite_number(field_name, value)
    if converted <= 0:
        raise ValueError(f"{field_name} must be positive.")
    return converted


def _probability(field_name: str, value: object) -> float:
    """Validate a finite probability in the inclusive unit interval."""
    converted = _finite_number(field_name, value)
    if not 0.0 <= converted <= 1.0:
        raise ValueError(f"{field_name} must be between 0 and 1 inclusive.")
    return converted


def _integer(field_name: str, value: object) -> int:
    """Validate one integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer.")
    return value


def _positive_int(field_name: str, value: object) -> int:
    """Validate one positive integer while rejecting booleans."""
    converted = _integer(field_name, value)
    if converted <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return converted


def _nonnegative_int(field_name: str, value: object) -> int:
    """Validate one non-negative integer while rejecting booleans."""
    converted = _integer(field_name, value)
    if converted < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")
    return converted


def _vector3(field_name: str, value: object) -> tuple[float, float, float]:
    """Validate and normalize one three-component Cartesian vector."""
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
    first, second, third = converted
    return first, second, third


def _ligand_types(value: object) -> tuple[str, ...]:
    """Validate ordered AutoDock4 ligand atom types."""
    if not isinstance(value, tuple) or not value:
        raise ValueError("ligand_types must be a non-empty tuple.")
    items = cast(tuple[object, ...], value)

    normalized = tuple(
        map(
            lambda item: _clean_text("ligand atom type", item),
            items,
        )
    )

    if not all(map(lambda item: 1 <= len(item) <= 2, normalized)):
        raise ValueError("Every ligand atom type must contain one or two characters.")

    folded = tuple(map(str.casefold, normalized))
    if len(set(folded)) != len(folded):
        raise ValueError("ligand_types must not contain duplicates.")

    return normalized


def _seeds(value: object) -> tuple[int, int]:
    """Require two explicit reproducible AutoDock4 integer seeds."""
    if not isinstance(value, tuple):
        raise ValueError("seeds must contain exactly two integers.")
    items = cast(tuple[object, ...], value)
    if len(items) != 2:
        raise ValueError("seeds must contain exactly two integers.")

    converted = tuple(map(lambda item: _integer("seed", item), items))
    if not all(map(lambda item: item > 1, converted)):
        raise ValueError("Every explicit AutoDock4 seed must be greater than 1.")

    first, second = converted
    return first, second


def _output_level(value: object) -> int:
    """Validate the documented AutoDock4 output-level range."""
    converted = _integer("output_level", value)
    if not -2 <= converted <= 9:
        raise ValueError("output_level must be between -2 and 9 inclusive.")
    return converted


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4Parameters:
    """Typed reproducible AutoDock4 Lamarckian-GA configuration."""

    ligand_types: tuple[str, ...]
    about: tuple[float, float, float]
    seeds: tuple[int, int]
    output_level: int = 1
    ga_population_size: int = 150
    ga_num_evaluations: int = 2_500_000
    ga_num_generations: int = 27_000
    ga_elitism: int = 1
    ga_mutation_rate: float = 0.02
    ga_crossover_rate: float = 0.8
    ga_window_size: int = 10
    ga_cauchy_alpha: float = 0.0
    ga_cauchy_beta: float = 1.0
    local_search_max_iterations: int = 300
    local_search_max_successes: int = 4
    local_search_max_failures: int = 4
    local_search_rho: float = 1.0
    local_search_lower_bound_rho: float = 0.01
    local_search_frequency: float = 0.06
    runs: int = 50
    cluster_rms_tolerance: float = 2.0

    def __post_init__(self) -> None:
        """Validate and normalize an explicit reproducible LGA profile."""
        object.__setattr__(self, "ligand_types", _ligand_types(self.ligand_types))
        object.__setattr__(self, "about", _vector3("about", self.about))
        object.__setattr__(self, "seeds", _seeds(self.seeds))
        object.__setattr__(self, "output_level", _output_level(self.output_level))
        object.__setattr__(
            self,
            "ga_population_size",
            _positive_int("ga_population_size", self.ga_population_size),
        )
        object.__setattr__(
            self,
            "ga_num_evaluations",
            _positive_int("ga_num_evaluations", self.ga_num_evaluations),
        )
        object.__setattr__(
            self,
            "ga_num_generations",
            _positive_int("ga_num_generations", self.ga_num_generations),
        )
        object.__setattr__(
            self,
            "ga_elitism",
            _nonnegative_int("ga_elitism", self.ga_elitism),
        )
        object.__setattr__(
            self,
            "ga_mutation_rate",
            _probability("ga_mutation_rate", self.ga_mutation_rate),
        )
        object.__setattr__(
            self,
            "ga_crossover_rate",
            _probability("ga_crossover_rate", self.ga_crossover_rate),
        )
        object.__setattr__(
            self,
            "ga_window_size",
            _positive_int("ga_window_size", self.ga_window_size),
        )
        object.__setattr__(
            self,
            "ga_cauchy_alpha",
            _finite_number("ga_cauchy_alpha", self.ga_cauchy_alpha),
        )
        object.__setattr__(
            self,
            "ga_cauchy_beta",
            _positive_number("ga_cauchy_beta", self.ga_cauchy_beta),
        )
        object.__setattr__(
            self,
            "local_search_max_iterations",
            _positive_int(
                "local_search_max_iterations",
                self.local_search_max_iterations,
            ),
        )
        object.__setattr__(
            self,
            "local_search_max_successes",
            _positive_int(
                "local_search_max_successes",
                self.local_search_max_successes,
            ),
        )
        object.__setattr__(
            self,
            "local_search_max_failures",
            _positive_int(
                "local_search_max_failures",
                self.local_search_max_failures,
            ),
        )
        object.__setattr__(
            self,
            "local_search_rho",
            _positive_number("local_search_rho", self.local_search_rho),
        )
        object.__setattr__(
            self,
            "local_search_lower_bound_rho",
            _positive_number(
                "local_search_lower_bound_rho",
                self.local_search_lower_bound_rho,
            ),
        )
        object.__setattr__(
            self,
            "local_search_frequency",
            _probability("local_search_frequency", self.local_search_frequency),
        )
        object.__setattr__(self, "runs", _positive_int("runs", self.runs))
        object.__setattr__(
            self,
            "cluster_rms_tolerance",
            _positive_number(
                "cluster_rms_tolerance",
                self.cluster_rms_tolerance,
            ),
        )

        if self.ga_elitism >= self.ga_population_size:
            raise ValueError("ga_elitism must be smaller than ga_population_size.")

        if self.local_search_lower_bound_rho > self.local_search_rho:
            raise ValueError(
                "local_search_lower_bound_rho must not exceed local_search_rho."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class _AutoDock4Inputs:
    """Validated artifacts consumed directly by one AutoDock4 process."""

    ligand: Path
    grid_field: Path
    affinity_maps: tuple[tuple[str, Path], ...]
    electrostatic_map: Path
    desolvation_map: Path


def _single_role(
    role_index: dict[str, tuple[DockingInputArtifact, ...]],
    role: str,
) -> DockingInputArtifact:
    """Resolve exactly one required role from normalized request inputs."""
    matches = role_index.get(role.casefold(), ())
    if len(matches) != 1:
        raise ValueError(f"AutoDock4 requires exactly one {role!r} input.")
    return matches[0]


def _validate_dpf_reference_path(
    field_name: str,
    path: Path,
    *,
    suffix: str,
) -> Path:
    """Validate one path that will be written into a whitespace-delimited DPF."""
    _validate_absolute_path(field_name, path)

    if path.suffix.casefold() != suffix.casefold():
        raise ValueError(f"{field_name} must use the {suffix} suffix.")

    if any(map(str.isspace, str(path))):
        raise ValueError(
            f"{field_name} must not contain whitespace for AutoDock4 DPF use."
        )

    return path


def _validate_inputs(
    request: DockingExecutionRequest,
    parameters: AutoDock4Parameters,
) -> _AutoDock4Inputs:
    """Resolve and order the direct engine inputs required by AutoDock4."""
    role_index: dict[str, tuple[DockingInputArtifact, ...]] = {}
    for artifact in request.inputs:
        key = artifact.role.casefold()
        role_index[key] = (*role_index.get(key, ()), artifact)

    if "receptor" in role_index:
        raise ValueError(
            "Rigid receptor PDBQT is not a direct AutoDock4 docking input; "
            "provide the AutoGrid field and maps instead."
        )

    allowed_roles = {
        "ligand",
        "grid_field",
        "electrostatic_map",
        "desolvation_map",
        *(
            f"{_AFFINITY_MAP_ROLE_PREFIX}{atom_type.casefold()}"
            for atom_type in parameters.ligand_types
        ),
    }
    unknown = tuple(role for role in role_index if role not in allowed_roles)
    if unknown:
        raise ValueError(
            "Unsupported AutoDock4 input role(s): " + ", ".join(sorted(unknown))
        )

    ligand = _validate_dpf_reference_path(
        "ligand",
        _single_role(role_index, "ligand").path,
        suffix=".pdbqt",
    )
    grid_field = _validate_dpf_reference_path(
        "grid_field",
        _single_role(role_index, "grid_field").path,
        suffix=".fld",
    )
    electrostatic_map = _validate_dpf_reference_path(
        "electrostatic_map",
        _single_role(role_index, "electrostatic_map").path,
        suffix=".map",
    )
    desolvation_map = _validate_dpf_reference_path(
        "desolvation_map",
        _single_role(role_index, "desolvation_map").path,
        suffix=".map",
    )

    affinity_maps = tuple(
        (
            atom_type,
            _validate_dpf_reference_path(
                f"affinity_map:{atom_type}",
                _single_role(
                    role_index,
                    f"{_AFFINITY_MAP_ROLE_PREFIX}{atom_type}",
                ).path,
                suffix=".map",
            ),
        )
        for atom_type in parameters.ligand_types
    )

    return _AutoDock4Inputs(
        ligand=ligand,
        grid_field=grid_field,
        affinity_maps=affinity_maps,
        electrostatic_map=electrostatic_map,
        desolvation_map=desolvation_map,
    )


def _planned_parameters(
    parameters: AutoDock4Parameters,
) -> tuple[ExecutionParameter, ...]:
    """Project one typed AutoDock4 configuration into planned provenance."""
    return (
        ExecutionParameter(name="dpf_version", value="4.2"),
        ExecutionParameter(name="search_method", value="lamarckian_genetic_algorithm"),
        ExecutionParameter(name="ligand_types", value=parameters.ligand_types),
        ExecutionParameter(name="about", value=parameters.about),
        ExecutionParameter(name="seeds", value=parameters.seeds),
        ExecutionParameter(name="output_level", value=parameters.output_level),
        ExecutionParameter(name="internal_electrostatics", value=True),
        ExecutionParameter(name="unbound_model", value="bound"),
        ExecutionParameter(name="initial_translation", value="random"),
        ExecutionParameter(name="initial_orientation", value="random"),
        ExecutionParameter(name="initial_dihedrals", value="random"),
        ExecutionParameter(
            name="ga_population_size", value=parameters.ga_population_size
        ),
        ExecutionParameter(
            name="ga_num_evaluations", value=parameters.ga_num_evaluations
        ),
        ExecutionParameter(
            name="ga_num_generations", value=parameters.ga_num_generations
        ),
        ExecutionParameter(name="ga_elitism", value=parameters.ga_elitism),
        ExecutionParameter(name="ga_mutation_rate", value=parameters.ga_mutation_rate),
        ExecutionParameter(
            name="ga_crossover_rate", value=parameters.ga_crossover_rate
        ),
        ExecutionParameter(name="ga_window_size", value=parameters.ga_window_size),
        ExecutionParameter(name="ga_cauchy_alpha", value=parameters.ga_cauchy_alpha),
        ExecutionParameter(name="ga_cauchy_beta", value=parameters.ga_cauchy_beta),
        ExecutionParameter(
            name="local_search_max_iterations",
            value=parameters.local_search_max_iterations,
        ),
        ExecutionParameter(
            name="local_search_max_successes",
            value=parameters.local_search_max_successes,
        ),
        ExecutionParameter(
            name="local_search_max_failures",
            value=parameters.local_search_max_failures,
        ),
        ExecutionParameter(name="local_search_rho", value=parameters.local_search_rho),
        ExecutionParameter(
            name="local_search_lower_bound_rho",
            value=parameters.local_search_lower_bound_rho,
        ),
        ExecutionParameter(
            name="local_search_frequency",
            value=parameters.local_search_frequency,
        ),
        ExecutionParameter(name="runs", value=parameters.runs),
        ExecutionParameter(
            name="cluster_rms_tolerance",
            value=parameters.cluster_rms_tolerance,
        ),
        ExecutionParameter(name="cluster_analysis", value=True),
    )


def _format_number(value: float) -> str:
    """Render one normalized finite float compactly and deterministically."""
    return format(value, ".15g")


def _render_dpf(
    *,
    parameters: AutoDock4Parameters,
    inputs: _AutoDock4Inputs,
) -> str:
    """Render a deterministic AutoDock4.2 DPF in source-faithful order."""
    lines = [
        "autodock_parameter_version 4.2",
        f"outlev {parameters.output_level}",
        "intelec",
        f"seed {parameters.seeds[0]} {parameters.seeds[1]}",
        "ligand_types " + " ".join(parameters.ligand_types),
        f"fld {inputs.grid_field}",
        *tuple(f"map {path}" for _, path in inputs.affinity_maps),
        f"elecmap {inputs.electrostatic_map}",
        f"desolvmap {inputs.desolvation_map}",
        f"move {inputs.ligand}",
        "about " + " ".join(map(_format_number, parameters.about)),
        "tran0 random",
        "quaternion0 random",
        "dihe0 random",
        f"ga_pop_size {parameters.ga_population_size}",
        f"ga_num_evals {parameters.ga_num_evaluations}",
        f"ga_num_generations {parameters.ga_num_generations}",
        f"ga_elitism {parameters.ga_elitism}",
        f"ga_mutation_rate {_format_number(parameters.ga_mutation_rate)}",
        f"ga_crossover_rate {_format_number(parameters.ga_crossover_rate)}",
        f"ga_window_size {parameters.ga_window_size}",
        f"ga_cauchy_alpha {_format_number(parameters.ga_cauchy_alpha)}",
        f"ga_cauchy_beta {_format_number(parameters.ga_cauchy_beta)}",
        "set_ga",
        f"sw_max_its {parameters.local_search_max_iterations}",
        f"sw_max_succ {parameters.local_search_max_successes}",
        f"sw_max_fail {parameters.local_search_max_failures}",
        f"sw_rho {_format_number(parameters.local_search_rho)}",
        f"sw_lb_rho {_format_number(parameters.local_search_lower_bound_rho)}",
        f"ls_search_freq {_format_number(parameters.local_search_frequency)}",
        "set_psw1",
        "unbound_model bound",
        f"ga_run {parameters.runs}",
        f"rmstol {_format_number(parameters.cluster_rms_tolerance)}",
        "analysis",
    ]
    return "\n".join(lines) + "\n"


class AutoDock4Planner:
    """Pure planner for one reproducible AutoDock4 external execution."""

    __slots__ = ("_engine", "_executable")

    def __init__(
        self,
        *,
        executable: Path,
        version: str | None,
    ) -> None:
        """Configure the expected executable and source-faithful identity."""
        _validate_absolute_path("executable", executable)
        self._executable = executable
        self._engine = DockingEngineIdentity(
            name="AutoDock4",
            version=version,
        )

    @property
    def engine(self) -> DockingEngineIdentity:
        """Return the configured AutoDock4 identity expectation."""
        return self._engine

    def plan(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parameters: AutoDock4Parameters,
        runtime: RuntimeConfig,
    ) -> AutoDock4ExecutionPlan:
        """Build one deterministic AutoDock4 DPF and CLI without I/O."""
        _validate_execution_id(execution_id)

        if not has_runtime_type(request, DockingExecutionRequest):
            raise ValueError("request must be a DockingExecutionRequest.")

        if not has_runtime_type(parameters, AutoDock4Parameters):
            raise ValueError("parameters must be an AutoDock4Parameters.")

        if not has_runtime_type(runtime, RuntimeConfig):
            raise ValueError("runtime must be a RuntimeConfig.")

        inputs = _validate_inputs(request, parameters)
        dpf_path = runtime.paths.work_root / f"{execution_id}_autodock4.dpf"
        dlg_path = runtime.paths.output_root / f"{execution_id}_autodock4.dlg"
        dpf_text = _render_dpf(parameters=parameters, inputs=inputs)
        planned_parameters = _planned_parameters(parameters)
        argv = (
            str(self._executable),
            "-p",
            str(dpf_path),
            "-l",
            str(dlg_path),
        )

        return AutoDock4ExecutionPlan(
            argv=argv,
            dpf_path=dpf_path,
            dlg_path=dlg_path,
            dpf_text=dpf_text,
            planned_parameters=planned_parameters,
        )
