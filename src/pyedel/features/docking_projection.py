"""Projection of standardized docking executions into structural features."""

from __future__ import annotations

from pyedel.docking.executions import DockingExecutionSuccess
from pyedel.docking.results import DockingPoseResult
from pyedel.features._validation import is_of_type
from pyedel.features.foundation_projection import (
    AUTODOCK4_FOUNDATION4_V1,
    FeatureProjectionError,
)
from pyedel.features.representations import (
    FeatureFamily,
    FeatureSchema,
    FeatureSourceKind,
    FeatureTerm,
    RepresentationProvenance,
    ReceptorFeatureVector,
)


__all__ = [
    "VINA_AFFINITY",
    "VINA_AFFINITY_V1",
    "project_autodock4_foundation4",
    "project_vina_affinity",
]


_BEST_RANKED_POSE_POLICY = "best_ranked_pose"

VINA_AFFINITY = FeatureTerm(
    feature_id="vina_affinity",
    name="AutoDock Vina affinity",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="kcal/mol",
    description="Source-native AutoDock Vina affinity reported for one pose.",
)
VINA_AFFINITY_V1 = FeatureSchema(
    schema_id="vina_affinity_v1",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    terms=(VINA_AFFINITY,),
    purpose=(
        "Minimal source-native Vina structural representation using the "
        "required affinity term only."
    ),
)


def _require_engine(
    execution: DockingExecutionSuccess,
    *,
    expected_name: str,
) -> None:
    """Reject projections whose standardized execution came from another engine."""
    if not is_of_type(execution, DockingExecutionSuccess):
        raise FeatureProjectionError("execution must be a DockingExecutionSuccess.")
    if execution.provenance.engine.name.casefold() != expected_name.casefold():
        raise FeatureProjectionError(
            f"Expected engine {expected_name!r}, got "
            f"{execution.provenance.engine.name!r}."
        )


def _require_execution_parameter(
    execution: DockingExecutionSuccess,
    *,
    name: str,
) -> object:
    """Return one explicit execution parameter without inventing a default."""
    matches = tuple(
        parameter.value
        for parameter in execution.provenance.parameters
        if parameter.name.casefold() == name.casefold()
    )
    if len(matches) != 1:
        raise FeatureProjectionError(
            f"Execution provenance must contain exactly one {name!r} parameter."
        )
    return matches[0]


def _best_ranked_pose(execution: DockingExecutionSuccess) -> DockingPoseResult:
    """Return the unique source-reported rank-1 pose without tuple-order fallback."""
    best = tuple(
        filter(
            lambda pose_result: pose_result.rank == 1,
            execution.result.pose_results,
        )
    )
    if len(best) != 1:
        raise FeatureProjectionError(
            "Structural projection requires exactly one pose with rank == 1."
        )
    return best[0]


def _required_score_values(
    *,
    pose_result: DockingPoseResult,
    schema: FeatureSchema,
) -> tuple[float, ...]:
    """Project required score terms by semantic name in schema order."""
    scores = {score.term.name.casefold(): score.value for score in pose_result.scores}
    missing = tuple(
        term.feature_id
        for term in schema.terms
        if term.feature_id.casefold() not in scores
    )
    if missing:
        raise FeatureProjectionError(
            "Required docking score terms are missing: " + ", ".join(missing)
        )
    return tuple(scores[term.feature_id.casefold()] for term in schema.terms)


def _project_execution(
    *,
    execution: DockingExecutionSuccess,
    schema: FeatureSchema,
    method_id: str,
) -> ReceptorFeatureVector:
    """Build one receptor-resolved vector from the unique best-ranked pose."""
    pose_result = _best_ranked_pose(execution)
    values = _required_score_values(
        pose_result=pose_result,
        schema=schema,
    )

    try:
        return ReceptorFeatureVector(
            compound=execution.compound,
            receptor_state=execution.receptor_state,
            schema=schema,
            values=values,
            provenance=RepresentationProvenance(
                source_kind=FeatureSourceKind.DOCKING_RESULT,
                method_id=method_id,
                execution_id=execution.execution_id,
                result_id=execution.result.result_id,
                pose_selection_policy=_BEST_RANKED_POSE_POLICY,
            ),
        )
    except ValueError as exc:
        raise FeatureProjectionError(
            f"Docking result could not be projected: {exc}"
        ) from exc


def project_autodock4_foundation4(
    execution: DockingExecutionSuccess,
) -> ReceptorFeatureVector:
    """Project rank-1 AutoDock4 energies into the foundation four-term schema."""
    _require_engine(execution, expected_name="AutoDock4")
    return _project_execution(
        execution=execution,
        schema=AUTODOCK4_FOUNDATION4_V1,
        method_id="autodock4_foundation4_projection_v1",
    )


def project_vina_affinity(
    execution: DockingExecutionSuccess,
) -> ReceptorFeatureVector:
    """Project rank-1 affinity only for the Vina scoring function."""
    _require_engine(execution, expected_name="AutoDock Vina")
    scoring = _require_execution_parameter(execution, name="scoring")
    if scoring != "vina":
        raise FeatureProjectionError(
            "Vina affinity projection requires execution provenance with "
            "scoring='vina'."
        )
    return _project_execution(
        execution=execution,
        schema=VINA_AFFINITY_V1,
        method_id="vina_affinity_projection_v1",
    )
