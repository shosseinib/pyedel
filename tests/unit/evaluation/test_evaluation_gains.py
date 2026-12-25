"""Unit tests for matched structural and Ensemble-Learning gain decomposition."""

import pytest

from tools.testing import approx

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.contracts import (
    EvaluationCell,
    EvaluationInformation,
    EvaluationLearningMode,
    FoldScore,
    MetricDirection,
    MetricSpec,
)
from pyedel.evaluation.gains import decompose_fold_scores, metric_improvement


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _metric(direction: MetricDirection) -> MetricSpec:
    return MetricSpec(
        metric_id="fixture_metric",
        direction=direction,
        unit="dimensionless",
        description="Fixture metric for gain-decomposition tests.",
    )


def _scores(
    values: tuple[float, float, float, float],
    *,
    direction: MetricDirection,
    test_compounds: tuple[CompoundIdentity, ...] | None = None,
) -> tuple[FoldScore, ...]:
    compounds = test_compounds or (_compound(1), _compound(2))
    cells = (
        EvaluationCell(
            information=EvaluationInformation.LIGAND_ONLY,
            learning=EvaluationLearningMode.SINGLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_ONLY,
            learning=EvaluationLearningMode.ENSEMBLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            learning=EvaluationLearningMode.SINGLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            learning=EvaluationLearningMode.ENSEMBLE,
        ),
    )
    metric = _metric(direction)
    return tuple(
        FoldScore(
            outer_fold_id="fold_one",
            target_id="experimental_affinity",
            metric=metric,
            cell=cell,
            test_compounds=compounds,
            value=value,
        )
        for cell, value in zip(cells, values, strict=True)
    )


def _mismatched_score(score: FoldScore, mismatch: str) -> FoldScore:
    if mismatch == "outer_fold":
        return FoldScore(
            outer_fold_id="fold_two",
            target_id=score.target_id,
            metric=score.metric,
            cell=score.cell,
            test_compounds=score.test_compounds,
            value=score.value,
        )
    if mismatch == "target":
        return FoldScore(
            outer_fold_id=score.outer_fold_id,
            target_id="alternative_affinity",
            metric=score.metric,
            cell=score.cell,
            test_compounds=score.test_compounds,
            value=score.value,
        )
    if mismatch == "metric":
        return FoldScore(
            outer_fold_id=score.outer_fold_id,
            target_id=score.target_id,
            metric=_metric(MetricDirection.LOWER_IS_BETTER),
            cell=score.cell,
            test_compounds=score.test_compounds,
            value=score.value,
        )
    raise AssertionError(f"Unhandled mismatch fixture: {mismatch}")


def test_metric_improvement_normalizes_higher_and_lower_is_better_directions() -> None:
    assert metric_improvement(
        new_value=0.8,
        reference_value=0.6,
        metric=_metric(MetricDirection.HIGHER_IS_BETTER),
    ) == approx(0.2)
    assert metric_improvement(
        new_value=0.8,
        reference_value=1.0,
        metric=_metric(MetricDirection.LOWER_IS_BETTER),
    ) == approx(0.2)


def test_gain_decomposition_for_higher_is_better_metric() -> None:
    result = decompose_fold_scores(
        _scores(
            (0.50, 0.56, 0.62, 0.73),
            direction=MetricDirection.HIGHER_IS_BETTER,
        )
    )

    assert result.structural_gain_single == approx(0.12)
    assert result.structural_gain_ensemble == approx(0.17)
    assert result.ensemble_gain_ligand == approx(0.06)
    assert result.ensemble_gain_structure == approx(0.11)
    assert result.structural_x_ensemble_interaction == approx(0.05)


def test_gain_decomposition_for_lower_is_better_metric_preserves_gain_sign() -> None:
    result = decompose_fold_scores(
        _scores(
            (1.00, 0.92, 0.84, 0.70),
            direction=MetricDirection.LOWER_IS_BETTER,
        )
    )

    assert result.structural_gain_single == approx(0.16)
    assert result.structural_gain_ensemble == approx(0.22)
    assert result.ensemble_gain_ligand == approx(0.08)
    assert result.ensemble_gain_structure == approx(0.14)
    assert result.structural_x_ensemble_interaction == approx(0.06)


@pytest.mark.parametrize(
    ("mismatch", "message"),
    (
        ("outer_fold", "same outer fold"),
        ("target", "same target"),
        ("metric", "same metric semantics"),
    ),
)
def test_gain_decomposition_rejects_mismatched_experiment_identity(
    mismatch: str,
    message: str,
) -> None:
    scores = list(
        _scores(
            (0.50, 0.56, 0.62, 0.73),
            direction=MetricDirection.HIGHER_IS_BETTER,
        )
    )
    scores[-1] = _mismatched_score(scores[-1], mismatch)

    with pytest.raises(ValueError, match=message):
        decompose_fold_scores(tuple(scores))


def test_gain_decomposition_rejects_mismatched_test_compounds() -> None:
    scores = list(
        _scores(
            (0.50, 0.56, 0.62, 0.73),
            direction=MetricDirection.HIGHER_IS_BETTER,
        )
    )
    scores[-1] = FoldScore(
        outer_fold_id="fold_one",
        target_id="experimental_affinity",
        metric=scores[-1].metric,
        cell=scores[-1].cell,
        test_compounds=(_compound(1), _compound(3)),
        value=scores[-1].value,
    )

    with pytest.raises(ValueError, match="same test compounds"):
        decompose_fold_scores(tuple(scores))


def test_gain_decomposition_requires_each_factorial_cell_once() -> None:
    scores = list(
        _scores(
            (0.50, 0.56, 0.62, 0.73),
            direction=MetricDirection.HIGHER_IS_BETTER,
        )
    )
    scores[-1] = FoldScore(
        outer_fold_id="fold_one",
        target_id="experimental_affinity",
        metric=scores[-1].metric,
        cell=scores[0].cell,
        test_compounds=scores[-1].test_compounds,
        value=scores[-1].value,
    )

    with pytest.raises(ValueError, match="each factorial cell exactly once"):
        decompose_fold_scores(tuple(scores))
