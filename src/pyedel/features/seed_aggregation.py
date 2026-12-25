"""Seed-aggregated receptor-dependent structural features.

The aggregate is a median of independent best-rank Vina scores. Per-seed
evidence, stability diagnostics and missingness are kept explicit; a docking
score is never interpreted as an experimental affinity.
"""

from __future__ import annotations

import hashlib
import math
import statistics
from dataclasses import dataclass
from enum import StrEnum

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.targets import ExternalIdentifier
from pyedel.docking.executions import (
    DockingExecutionFailure,
    DockingExecutionSuccess,
)
from pyedel.features._validation import is_of_type
from pyedel.features.docking_projection import (
    VINA_AFFINITY_V1,
    project_vina_affinity,
)
from pyedel.features.foundation_projection import FeatureProjectionError
from pyedel.features.representations import (
    FeatureFamily,
    FeatureSchema,
    FeatureSourceKind,
    FeatureTerm,
    RepresentationProvenance,
    ReceptorFeatureVector,
)
from pyedel.receptors.execution import ReceptorClearance
from pyedel.receptors.leakage import EvaluationContext
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "AggregatedStructuralFeature",
    "ScoreStability",
    "SeedObservation",
    "StructuralMeasurementStatus",
    "VINA_AFFINITY_SEED_MEDIAN",
    "VINA_AFFINITY_SEED_MEDIAN_V1",
    "aggregate_seed_scores",
]


VINA_AFFINITY_SEED_MEDIAN = FeatureTerm(
    feature_id="vina_affinity_seed_median",
    name="Median AutoDock Vina affinity across seeds",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="kcal/mol",
    description=(
        "Median of independent best-rank AutoDock Vina affinities, one per "
        "fixed random seed, for one compound-receptor pair."
    ),
)
VINA_AFFINITY_SEED_MEDIAN_V1 = FeatureSchema(
    schema_id="vina_affinity_seed_median_v1",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    terms=(VINA_AFFINITY_SEED_MEDIAN,),
    purpose=(
        "Minimal receptor-dependent docking-score representation aggregated "
        "over fixed seeds; stability diagnostics remain separate metadata."
    ),
)

_METHOD_ID = "vina_seed_median_aggregation_v1"
_PDB_NAMESPACES = frozenset({"pdb", "pdb_entry"})
_STATUS_PRIORITY = (
    "receptor_excluded",
    "feature_invalid",
    "execution_failed",
    "not_executed",
)


class StructuralMeasurementStatus(StrEnum):
    """Explicit state of one seed observation or one aggregate."""

    AVAILABLE = "available"
    NOT_EXECUTED = "not_executed"
    EXECUTION_FAILED = "execution_failed"
    RECEPTOR_EXCLUDED = "receptor_excluded"
    FEATURE_INVALID = "feature_invalid"


def _clean_text(field_name: str, value: str) -> None:
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be non-empty without surrounding whitespace."
        )


def _seed(seed: int) -> int:
    if isinstance(seed, bool) or not is_of_type(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    return seed


@dataclass(frozen=True, slots=True, kw_only=True)
class SeedObservation:
    """One seed's projected feature or its explicit missingness state."""

    seed: int
    status: StructuralMeasurementStatus
    feature: ReceptorFeatureVector | None = None
    execution_id: str | None = None
    result_id: str | None = None
    detail: str | None = None

    def __post_init__(self) -> None:
        _seed(self.seed)
        if not is_of_type(self.status, StructuralMeasurementStatus):
            raise ValueError("status must be a StructuralMeasurementStatus.")
        if self.detail is not None:
            _clean_text("detail", self.detail)

        if self.status is StructuralMeasurementStatus.AVAILABLE:
            if not isinstance(self.feature, ReceptorFeatureVector):
                raise ValueError("available observations require a feature vector.")
            if self.execution_id is None or self.result_id is None:
                raise ValueError(
                    "available observations require execution_id and result_id."
                )
            if self.feature.schema is not VINA_AFFINITY_V1:
                raise ValueError("available observations require vina_affinity_v1.")
        else:
            if self.feature is not None:
                raise ValueError("unavailable observations must not carry a feature.")
            if self.detail is None:
                raise ValueError("unavailable observations require a detail.")

    @classmethod
    def from_execution(
        cls,
        *,
        seed: int,
        execution: DockingExecutionSuccess,
    ) -> "SeedObservation":
        """Project one successful execution into an available observation."""
        if not is_of_type(execution, DockingExecutionSuccess):
            raise ValueError("execution must be a DockingExecutionSuccess.")
        vector = project_vina_affinity(execution)
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.AVAILABLE,
            feature=vector,
            execution_id=execution.execution_id,
            result_id=execution.result.result_id,
        )

    @classmethod
    def from_failure(
        cls,
        *,
        seed: int,
        failure: DockingExecutionFailure,
    ) -> "SeedObservation":
        """Represent a failed execution with explicit provenance."""
        if not is_of_type(failure, DockingExecutionFailure):
            raise ValueError("failure must be a DockingExecutionFailure.")
        detail = f"{failure.failure.stage.value}/{failure.failure.category.value}"
        if failure.failure.message:
            detail = f"{detail}: {failure.failure.message}"
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.EXECUTION_FAILED,
            execution_id=failure.execution_id,
            detail=detail,
        )

    @classmethod
    def not_executed(cls, *, seed: int) -> "SeedObservation":
        """Represent a seed that was never scheduled."""
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.NOT_EXECUTED,
            detail="seed was not executed",
        )

    @classmethod
    def receptor_excluded(cls, *, seed: int) -> "SeedObservation":
        """Represent a seed withheld by the structural leakage policy."""
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.RECEPTOR_EXCLUDED,
            detail="receptor is excluded from this evaluation context",
        )

    @classmethod
    def invalid(
        cls,
        *,
        seed: int,
        detail: str,
        execution_id: str | None = None,
    ) -> "SeedObservation":
        """Represent an execution whose feature could not be projected."""
        return cls(
            seed=seed,
            status=StructuralMeasurementStatus.FEATURE_INVALID,
            execution_id=execution_id,
            detail=detail,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ScoreStability:
    """Diagnostics for one three-seed score group; not a feature value."""

    score_range: float
    sample_stdev: float
    stability_class: str
    seed_count: int
    stable_max: float
    moderate_max: float

    def __post_init__(self) -> None:
        if self.seed_count != 3:
            raise ValueError("score stability requires exactly three seeds.")
        for value in (self.score_range, self.sample_stdev):
            if not math.isfinite(value) or value < 0:
                raise ValueError("stability values must be finite and non-negative.")
        if self.stability_class not in {"STABLE", "MODERATE", "VARIABLE"}:
            raise ValueError("unsupported stability class.")
        if not 0 < self.stable_max <= self.moderate_max:
            raise ValueError("thresholds must satisfy 0 < stable_max <= moderate_max.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AggregatedStructuralFeature:
    """One seed-aggregated feature plus separate diagnostics and provenance."""

    compound: CompoundIdentity
    receptor_state: ReceptorStateIdentity
    schema: FeatureSchema
    observations: tuple[SeedObservation, ...]
    status: StructuralMeasurementStatus
    feature: ReceptorFeatureVector | None
    stability: ScoreStability | None
    t8_status: str
    context_id: str | None
    receptor_identifier: ExternalIdentifier | None
    admissible_for_evaluation: bool
    reasons: tuple[str, ...]

    def __post_init__(self) -> None:
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")
        if not is_of_type(self.receptor_state, ReceptorStateIdentity):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")
        if not is_of_type(self.schema, FeatureSchema):
            raise ValueError("schema must be a FeatureSchema.")
        if not is_of_type(self.observations, tuple) or not all(
            is_of_type(item, SeedObservation) for item in self.observations
        ):
            raise ValueError("observations must be a tuple of SeedObservation.")
        if not is_of_type(self.status, StructuralMeasurementStatus):
            raise ValueError("status must be a StructuralMeasurementStatus.")
        if self.t8_status not in {"CLEARED", "UNSCOPED_CALIBRATION"}:
            raise ValueError("unsupported t8_status.")
        if not is_of_type(self.admissible_for_evaluation, bool):
            raise ValueError("admissible_for_evaluation must be a bool.")
        if self.admissible_for_evaluation and self.t8_status != "CLEARED":
            raise ValueError("evaluation-admissible features require a clearance.")
        if self.status is StructuralMeasurementStatus.AVAILABLE:
            if not isinstance(self.feature, ReceptorFeatureVector):
                raise ValueError("available aggregates require a feature vector.")
            if not isinstance(self.stability, ScoreStability):
                raise ValueError("available aggregates require stability diagnostics.")
        else:
            if self.feature is not None or self.stability is not None:
                raise ValueError("unavailable aggregates must not carry a feature.")
        if not is_of_type(self.reasons, tuple) or not all(
            is_of_type(reason, str) and reason for reason in self.reasons
        ):
            raise ValueError("reasons must be a tuple of non-empty strings.")


def _validate_seeds(expected_seeds: tuple[int, ...]) -> None:
    if not is_of_type(expected_seeds, tuple) or len(expected_seeds) != 3:
        raise ValueError("expected_seeds must contain exactly three seeds.")
    for seed in expected_seeds:
        _seed(seed)
    if len(set(expected_seeds)) != 3:
        raise ValueError("expected_seeds must be distinct.")


def _require_clearance(
    *,
    clearance: ReceptorClearance | None,
    context: EvaluationContext | None,
    receptor_state: ReceptorStateIdentity,
) -> tuple[str, str | None, ExternalIdentifier | None, bool]:
    """Return (t8_status, context_id, receptor_identifier, admissible)."""
    if (clearance is None) != (context is None):
        raise FeatureProjectionError(
            "clearance and context must be supplied together or omitted together."
        )
    if clearance is None:
        return "UNSCOPED_CALIBRATION", None, None, False
    if not is_of_type(clearance, ReceptorClearance):
        raise FeatureProjectionError("clearance must be a ReceptorClearance.")
    if not isinstance(context, EvaluationContext):
        raise FeatureProjectionError("context must be an EvaluationContext.")
    if clearance.context != context:
        raise FeatureProjectionError(
            "clearance belongs to a different evaluation context."
        )
    structure_identifier = receptor_state.structure_reference.structure_identifier
    if structure_identifier.namespace.casefold() not in _PDB_NAMESPACES:
        raise FeatureProjectionError(
            "receptor state must carry a PDB structure identifier for T8 binding."
        )
    if clearance.receptor.namespace.casefold() not in _PDB_NAMESPACES:
        raise FeatureProjectionError(
            "clearance receptor must use a PDB identifier namespace."
        )
    if clearance.receptor.value.casefold() != structure_identifier.value.casefold():
        raise FeatureProjectionError(
            "clearance receptor does not match the receptor state structure."
        )
    return "CLEARED", context.context_id, clearance.receptor, True


def _digest(observations: tuple[SeedObservation, ...]) -> str:
    parts: list[str] = []
    for observation in sorted(observations, key=lambda item: item.seed):
        score = (
            f"{observation.feature.values[0]:.10f}"
            if observation.feature is not None
            else "none"
        )
        parts.append(
            f"{observation.seed}:{observation.execution_id}:"
            f"{observation.result_id}:{score}"
        )
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def aggregate_seed_scores(
    *,
    compound: CompoundIdentity,
    receptor_state: ReceptorStateIdentity,
    observations: tuple[SeedObservation, ...],
    expected_seeds: tuple[int, ...],
    clearance: ReceptorClearance | None = None,
    context: EvaluationContext | None = None,
    stable_max: float = 0.5,
    moderate_max: float = 1.0,
) -> AggregatedStructuralFeature:
    """Aggregate three seed observations into the frozen median feature.

    All three observations must be available for a feature value. Otherwise the
    aggregate records an explicit missingness status and reasons, and no value
    is imputed. A clearance is required for evaluation-admissible features.
    """
    _validate_seeds(expected_seeds)
    if not is_of_type(compound, CompoundIdentity):
        raise FeatureProjectionError("compound must be a CompoundIdentity.")
    if not is_of_type(receptor_state, ReceptorStateIdentity):
        raise FeatureProjectionError("receptor_state must be a ReceptorStateIdentity.")
    if not is_of_type(observations, tuple):
        raise FeatureProjectionError("observations must be a tuple.")
    if len(observations) != 3 or not all(
        is_of_type(item, SeedObservation) for item in observations
    ):
        raise FeatureProjectionError(
            "observations must contain exactly three SeedObservation values."
        )
    observed_seeds = tuple(sorted(item.seed for item in observations))
    if observed_seeds != tuple(sorted(expected_seeds)):
        raise FeatureProjectionError(
            "observations must match the expected seeds exactly."
        )

    t8_status, context_id, receptor_identifier, admissible = _require_clearance(
        clearance=clearance,
        context=context,
        receptor_state=receptor_state,
    )

    available = [
        item
        for item in observations
        if item.status is StructuralMeasurementStatus.AVAILABLE
    ]
    for item in available:
        vector = item.feature
        if vector is None:
            raise FeatureProjectionError("available observation lost its feature.")
        if vector.compound != compound or vector.receptor_state != receptor_state:
            raise FeatureProjectionError(
                "seed observations must share the aggregate compound and receptor."
            )
        if len(vector.values) != 1 or not math.isfinite(float(vector.values[0])):
            raise FeatureProjectionError("seed score must be one finite value.")

    if len(available) == 3:
        values = [
            float(item.feature.values[0])
            for item in available
            if item.feature is not None
        ]
        median = statistics.median(values)
        score_range = max(values) - min(values)
        stdev = statistics.stdev(values)
        if score_range <= stable_max:
            stability_class = "STABLE"
        elif score_range <= moderate_max:
            stability_class = "MODERATE"
        else:
            stability_class = "VARIABLE"
        stability = ScoreStability(
            score_range=score_range,
            sample_stdev=stdev,
            stability_class=stability_class,
            seed_count=3,
            stable_max=stable_max,
            moderate_max=moderate_max,
        )
        feature = ReceptorFeatureVector(
            compound=compound,
            receptor_state=receptor_state,
            schema=VINA_AFFINITY_SEED_MEDIAN_V1,
            values=(float(median),),
            provenance=RepresentationProvenance(
                source_kind=FeatureSourceKind.COMPUTED,
                method_id=_METHOD_ID,
                source_reference=f"sha256:{_digest(observations)}",
            ),
        )
        return AggregatedStructuralFeature(
            compound=compound,
            receptor_state=receptor_state,
            schema=VINA_AFFINITY_SEED_MEDIAN_V1,
            observations=observations,
            status=StructuralMeasurementStatus.AVAILABLE,
            feature=feature,
            stability=stability,
            t8_status=t8_status,
            context_id=context_id,
            receptor_identifier=receptor_identifier,
            admissible_for_evaluation=admissible,
            reasons=(),
        )

    present = {item.status.value for item in observations}
    status_value = next(value for value in _STATUS_PRIORITY if value in present)
    reasons = tuple(
        f"{item.seed}:{item.status.value}:{item.detail}"
        for item in sorted(observations, key=lambda item: item.seed)
        if item.status is not StructuralMeasurementStatus.AVAILABLE
    )
    return AggregatedStructuralFeature(
        compound=compound,
        receptor_state=receptor_state,
        schema=VINA_AFFINITY_SEED_MEDIAN_V1,
        observations=observations,
        status=StructuralMeasurementStatus(status_value),
        feature=None,
        stability=None,
        t8_status=t8_status,
        context_id=context_id,
        receptor_identifier=receptor_identifier,
        admissible_for_evaluation=admissible,
        reasons=reasons,
    )
