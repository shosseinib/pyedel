"""Unit tests for scientific-evaluation domain contracts."""

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.contracts import (
    CompoundGrouping,
    EvaluationCell,
    EvaluationInformation,
    EvaluationLearningMode,
    FoldScore,
    GroupingAxis,
    GroupingConstraint,
    MetricDirection,
    MetricSpec,
)


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _metric(
    direction: MetricDirection = MetricDirection.HIGHER_IS_BETTER,
) -> MetricSpec:
    return MetricSpec(
        metric_id="fixture_metric",
        direction=direction,
        unit="dimensionless",
        description="Fixture metric for evaluation-contract tests.",
    )


def test_grouping_contract_preserves_axis_and_source_group_identity() -> None:
    grouping = CompoundGrouping(
        compound=_compound(1),
        constraints=(
            GroupingConstraint(
                axis=GroupingAxis.CANONICAL_PARENT,
                group_id="parent:P001",
            ),
            GroupingConstraint(
                axis=GroupingAxis.SCAFFOLD,
                group_id="scaffold:S019",
            ),
        ),
    )

    assert tuple(item.axis for item in grouping.constraints) == (
        GroupingAxis.CANONICAL_PARENT,
        GroupingAxis.SCAFFOLD,
    )


def test_grouping_contract_rejects_duplicate_membership() -> None:
    constraint = GroupingConstraint(
        axis=GroupingAxis.SCAFFOLD,
        group_id="scaffold:S019",
    )
    with pytest.raises(ValueError, match="duplicate memberships"):
        CompoundGrouping(
            compound=_compound(1),
            constraints=(constraint, constraint),
        )


def test_evaluation_cell_maps_factorial_dimensions_to_canonical_codes() -> None:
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

    assert tuple(cell.cell_code for cell in cells) == ("A", "B", "C", "D")


def test_fold_score_preserves_metric_target_and_test_identity() -> None:
    score = FoldScore(
        outer_fold_id="fold_one",
        target_id="experimental_affinity",
        metric=_metric(),
        cell=EvaluationCell(
            information=EvaluationInformation.LIGAND_ONLY,
            learning=EvaluationLearningMode.SINGLE,
        ),
        test_compounds=(_compound(1), _compound(2)),
        value=0.71,
    )

    assert score.metric.direction is MetricDirection.HIGHER_IS_BETTER
    assert tuple(item.compound_id for item in score.test_compounds) == (
        "CMPD_000001",
        "CMPD_000002",
    )


def test_fold_score_rejects_nonfinite_value() -> None:
    with pytest.raises(ValueError, match="finite"):
        FoldScore(
            outer_fold_id="fold_one",
            target_id="experimental_affinity",
            metric=_metric(),
            cell=EvaluationCell(
                information=EvaluationInformation.LIGAND_ONLY,
                learning=EvaluationLearningMode.SINGLE,
            ),
            test_compounds=(_compound(1),),
            value=float("nan"),
        )


def test_metric_spec_rejects_invalid_explicit_semantics() -> None:
    with pytest.raises(ValueError, match="metric_id"):
        MetricSpec(
            metric_id="Invalid Metric",
            direction=MetricDirection.HIGHER_IS_BETTER,
            unit="dimensionless",
            description="Fixture metric.",
        )

    with pytest.raises(ValueError, match="direction must be a MetricDirection"):
        MetricSpec(
            metric_id="fixture_metric",
            direction="higher_is_better",  # type: ignore[arg-type]
            unit="dimensionless",
            description="Fixture metric.",
        )

    with pytest.raises(ValueError, match="unit must be non-empty"):
        MetricSpec(
            metric_id="fixture_metric",
            direction=MetricDirection.HIGHER_IS_BETTER,
            unit=" dimensionless ",
            description="Fixture metric.",
        )

    with pytest.raises(ValueError, match="description must be non-empty"):
        MetricSpec(
            metric_id="fixture_metric",
            direction=MetricDirection.HIGHER_IS_BETTER,
            unit="dimensionless",
            description=" Fixture metric. ",
        )
