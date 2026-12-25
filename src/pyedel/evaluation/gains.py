"""Matched fold-wise decomposition of structural and Ensemble-Learning gains."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pyedel.evaluation._validation import is_of_type
from pyedel.evaluation.contracts import (
    EvaluationInformation,
    EvaluationLearningMode,
    FoldScore,
    MetricDirection,
    MetricSpec,
)


__all__ = [
    "FoldGainDecomposition",
    "decompose_fold_scores",
    "metric_improvement",
]


def metric_improvement(
    *,
    new_value: float,
    reference_value: float,
    metric: MetricSpec,
) -> float:
    """Return signed improvement where positive always means better performance."""
    if not is_of_type(metric, MetricSpec):
        raise ValueError("metric must be a MetricSpec.")
    for field_name, value in (
        ("new_value", new_value),
        ("reference_value", reference_value),
    ):
        if (
            not is_of_type(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            raise ValueError(f"{field_name} must be a finite number.")

    if metric.direction is MetricDirection.HIGHER_IS_BETTER:
        return float(new_value) - float(reference_value)
    return float(reference_value) - float(new_value)


@dataclass(frozen=True, slots=True, kw_only=True)
class FoldGainDecomposition:
    """Paired four-cell gain decomposition for one outer assessment fold."""

    outer_fold_id: str
    target_id: str
    metric: MetricSpec
    test_compound_ids: tuple[str, ...]
    ligand_single: float
    ligand_ensemble: float
    structure_single: float
    structure_ensemble: float
    structural_gain_single: float
    structural_gain_ensemble: float
    ensemble_gain_ligand: float
    ensemble_gain_structure: float
    structural_x_ensemble_interaction: float


def _cell_key(score: FoldScore) -> tuple[EvaluationInformation, EvaluationLearningMode]:
    """Return the two-factor identity of one fold score."""
    return (score.cell.information, score.cell.learning)


def decompose_fold_scores(
    scores: tuple[FoldScore, ...],
) -> FoldGainDecomposition:
    """Decompose one matched A/B/C/D outer-fold comparison into signed gains."""
    if not is_of_type(scores, tuple) or len(scores) != 4:
        raise ValueError("scores must contain exactly four FoldScore values.")
    if not all(map(lambda score: is_of_type(score, FoldScore), scores)):
        raise ValueError("Every scores item must be a FoldScore.")

    reference = scores[0]
    reference_test_ids = tuple(
        map(lambda compound: compound.compound_id, reference.test_compounds)
    )
    reference_test_set = frozenset(reference_test_ids)
    for score in scores[1:]:
        score_test_ids = tuple(
            map(lambda compound: compound.compound_id, score.test_compounds)
        )
        if score.outer_fold_id != reference.outer_fold_id:
            raise ValueError("All scores must come from the same outer fold.")
        if score.target_id != reference.target_id:
            raise ValueError("All scores must use the same target.")
        if score.metric != reference.metric:
            raise ValueError("All scores must use the same metric semantics.")
        if frozenset(score_test_ids) != reference_test_set:
            raise ValueError("All scores must use the same test compounds.")

    by_cell = {_cell_key(score): score for score in scores}
    if len(by_cell) != 4:
        raise ValueError("scores must contain each factorial cell exactly once.")

    expected_keys = {
        (EvaluationInformation.LIGAND_ONLY, EvaluationLearningMode.SINGLE),
        (EvaluationInformation.LIGAND_ONLY, EvaluationLearningMode.ENSEMBLE),
        (
            EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            EvaluationLearningMode.SINGLE,
        ),
        (
            EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            EvaluationLearningMode.ENSEMBLE,
        ),
    }
    if set(by_cell) != expected_keys:
        raise ValueError("scores must contain the canonical A/B/C/D factorial cells.")

    a = by_cell[(EvaluationInformation.LIGAND_ONLY, EvaluationLearningMode.SINGLE)]
    b = by_cell[(EvaluationInformation.LIGAND_ONLY, EvaluationLearningMode.ENSEMBLE)]
    c = by_cell[
        (
            EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            EvaluationLearningMode.SINGLE,
        )
    ]
    d = by_cell[
        (
            EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            EvaluationLearningMode.ENSEMBLE,
        )
    ]
    metric = reference.metric

    structural_gain_single = metric_improvement(
        new_value=c.value,
        reference_value=a.value,
        metric=metric,
    )
    structural_gain_ensemble = metric_improvement(
        new_value=d.value,
        reference_value=b.value,
        metric=metric,
    )
    ensemble_gain_ligand = metric_improvement(
        new_value=b.value,
        reference_value=a.value,
        metric=metric,
    )
    ensemble_gain_structure = metric_improvement(
        new_value=d.value,
        reference_value=c.value,
        metric=metric,
    )

    return FoldGainDecomposition(
        outer_fold_id=reference.outer_fold_id,
        target_id=reference.target_id,
        metric=metric,
        test_compound_ids=reference_test_ids,
        ligand_single=float(a.value),
        ligand_ensemble=float(b.value),
        structure_single=float(c.value),
        structure_ensemble=float(d.value),
        structural_gain_single=structural_gain_single,
        structural_gain_ensemble=structural_gain_ensemble,
        ensemble_gain_ligand=ensemble_gain_ligand,
        ensemble_gain_structure=ensemble_gain_structure,
        structural_x_ensemble_interaction=(
            structural_gain_ensemble - structural_gain_single
        ),
    )
