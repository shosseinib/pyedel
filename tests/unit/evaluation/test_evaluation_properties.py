"""Property-based tests for pure scientific-evaluation domain contracts."""

from hypothesis import given
from hypothesis import strategies as st

from pyedel.data import CompoundIdentity
from pyedel.evaluation import (
    CompoundGrouping,
    EvaluationCell,
    EvaluationInformation,
    EvaluationLearningMode,
    FoldScore,
    GroupingAxis,
    GroupingConstraint,
    MetricDirection,
    MetricSpec,
    build_leakage_groups,
    decompose_fold_scores,
    metric_improvement,
)

_DYADIC_FLOATS = st.integers(
    min_value=-8_000_000,
    max_value=8_000_000,
).map(lambda value: value / 8.0)
_DIRECTIONS = st.sampled_from(tuple(MetricDirection))
_AXIS_PAIRS = st.sampled_from(
    tuple(
        (left, right)
        for left in GroupingAxis
        for right in GroupingAxis
        if left is not right
    )
)


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _metric(direction: MetricDirection) -> MetricSpec:
    return MetricSpec(
        metric_id="property_metric",
        direction=direction,
        unit="dimensionless",
        description="Generated metric for evaluation property tests.",
    )


def _scores(
    values: tuple[float, float, float, float],
    *,
    direction: MetricDirection,
) -> tuple[FoldScore, ...]:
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
    compounds = (_compound(1), _compound(2))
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


@st.composite
def _grouping_permutation_cases(
    draw: st.DrawFn,
) -> tuple[tuple[CompoundGrouping, ...], tuple[CompoundGrouping, ...]]:
    compound_count = draw(st.integers(min_value=2, max_value=8))
    assignment_strategy = st.lists(
        st.one_of(st.none(), st.integers(min_value=1, max_value=4)),
        min_size=compound_count,
        max_size=compound_count,
    )
    assignments = {axis: draw(assignment_strategy) for axis in GroupingAxis}
    groupings = tuple(
        CompoundGrouping(
            compound=_compound(index + 1),
            constraints=tuple(
                GroupingConstraint(
                    axis=axis,
                    group_id=f"group:{group_id}",
                )
                for axis in GroupingAxis
                if (group_id := assignments[axis][index]) is not None
            ),
        )
        for index in range(compound_count)
    )
    permutation = draw(st.permutations(tuple(range(compound_count))))
    return groupings, tuple(groupings[index] for index in permutation)


@given(
    new_value=_DYADIC_FLOATS,
    reference_value=_DYADIC_FLOATS,
    direction=_DIRECTIONS,
)
def test_metric_improvement_is_antisymmetric(
    new_value: float,
    reference_value: float,
    direction: MetricDirection,
) -> None:
    metric = _metric(direction)

    forward = metric_improvement(
        new_value=new_value,
        reference_value=reference_value,
        metric=metric,
    )
    reverse = metric_improvement(
        new_value=reference_value,
        reference_value=new_value,
        metric=metric,
    )

    assert forward == -reverse


@given(
    new_value=_DYADIC_FLOATS,
    reference_value=_DYADIC_FLOATS,
)
def test_metric_direction_reversal_only_reverses_improvement_sign(
    new_value: float,
    reference_value: float,
) -> None:
    higher = metric_improvement(
        new_value=new_value,
        reference_value=reference_value,
        metric=_metric(MetricDirection.HIGHER_IS_BETTER),
    )
    lower = metric_improvement(
        new_value=new_value,
        reference_value=reference_value,
        metric=_metric(MetricDirection.LOWER_IS_BETTER),
    )

    assert higher == -lower


@given(
    values=st.tuples(
        _DYADIC_FLOATS,
        _DYADIC_FLOATS,
        _DYADIC_FLOATS,
        _DYADIC_FLOATS,
    ),
    direction=_DIRECTIONS,
)
def test_gain_interaction_has_equivalent_factorial_paths(
    values: tuple[float, float, float, float],
    direction: MetricDirection,
) -> None:
    result = decompose_fold_scores(_scores(values, direction=direction))

    assert result.structural_x_ensemble_interaction == (
        result.structural_gain_ensemble - result.structural_gain_single
    )
    assert result.structural_x_ensemble_interaction == (
        result.ensemble_gain_structure - result.ensemble_gain_ligand
    )


@given(
    values=st.tuples(
        _DYADIC_FLOATS,
        _DYADIC_FLOATS,
        _DYADIC_FLOATS,
        _DYADIC_FLOATS,
    ),
    direction=_DIRECTIONS,
    permutation=st.permutations((0, 1, 2, 3)),
)
def test_gain_decomposition_is_invariant_to_score_input_order(
    values: tuple[float, float, float, float],
    direction: MetricDirection,
    permutation: tuple[int, ...],
) -> None:
    scores = _scores(values, direction=direction)
    expected = decompose_fold_scores(scores)
    observed = decompose_fold_scores(tuple(scores[index] for index in permutation))

    assert observed == expected


@given(case=_grouping_permutation_cases())
def test_leakage_groups_are_invariant_to_grouping_input_order(
    case: tuple[
        tuple[CompoundGrouping, ...],
        tuple[CompoundGrouping, ...],
    ],
) -> None:
    groupings, permuted = case

    assert build_leakage_groups(groupings) == build_leakage_groups(permuted)


@given(
    axis_pair=_AXIS_PAIRS,
    left_group_id=st.integers(min_value=1, max_value=999),
    right_group_id=st.integers(min_value=1, max_value=999),
)
def test_leakage_grouping_closes_generated_constraints_transitively(
    axis_pair: tuple[GroupingAxis, GroupingAxis],
    left_group_id: int,
    right_group_id: int,
) -> None:
    left_axis, right_axis = axis_pair
    left_group = f"left:{left_group_id}"
    right_group = f"right:{right_group_id}"
    groupings = (
        CompoundGrouping(
            compound=_compound(1),
            constraints=(GroupingConstraint(axis=left_axis, group_id=left_group),),
        ),
        CompoundGrouping(
            compound=_compound(2),
            constraints=(
                GroupingConstraint(axis=left_axis, group_id=left_group),
                GroupingConstraint(axis=right_axis, group_id=right_group),
            ),
        ),
        CompoundGrouping(
            compound=_compound(3),
            constraints=(GroupingConstraint(axis=right_axis, group_id=right_group),),
        ),
    )

    groups = build_leakage_groups(groupings)

    assert len(groups) == 1
    assert tuple(compound.compound_id for compound in groups[0].compounds) == (
        "CMPD_000001",
        "CMPD_000002",
        "CMPD_000003",
    )
