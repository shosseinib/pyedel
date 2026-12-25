"""Build grouped outer and inner splits for synthetic compounds without fitting."""

from pyedel.data import CompoundIdentity
from pyedel.evaluation import (
    CompoundGrouping,
    GroupingAxis,
    GroupingConstraint,
    build_grouped_fold_plan,
    build_nested_evaluation_plan,
)


def main() -> None:
    compounds = tuple(
        CompoundIdentity(compound_id=f"CMPD_{i:06d}", preferred_name=f"compound {i}")
        for i in range(1, 7)
    )
    groupings = tuple(
        CompoundGrouping(
            compound=compound,
            constraints=(
                GroupingConstraint(
                    axis=GroupingAxis.CANONICAL_PARENT,
                    group_id=f"fixture_parent_{i // 2 + 1}",
                ),
            ),
        )
        for i, compound in enumerate(compounds)
    )
    outer = build_grouped_fold_plan(
        groupings, n_splits=3, seed=17, plan_id="example_outer"
    )
    inner = tuple(
        build_grouped_fold_plan(
            tuple(
                grouping
                for grouping in groupings
                if grouping.compound in fold.training_compounds
            ),
            n_splits=2,
            seed=17 + i,
            plan_id=f"example_inner_{i}",
        )
        for i, fold in enumerate(outer.folds, start=1)
    )
    nested = build_nested_evaluation_plan(
        plan_id="example_nested", outer_plan=outer, inner_plans=inner
    )
    group_by_compound = {
        grouping.compound: grouping.constraints[0].group_id for grouping in groupings
    }
    assert len(nested.folds) == 3
    for i, nested_fold in enumerate(nested.folds, start=1):
        fold = nested_fold.outer_fold
        train = set(fold.training_compounds)
        held_out = set(fold.validation_compounds)
        assert train.isdisjoint(held_out)
        assert train | held_out == set(compounds)
        assert {group_by_compound[c] for c in train}.isdisjoint(
            group_by_compound[c] for c in held_out
        )
        assert len(nested_fold.inner_plan.folds) == 2
        for inner_fold in nested_fold.inner_plan.folds:
            inner_train = set(inner_fold.training_compounds)
            inner_validation = set(inner_fold.validation_compounds)
            assert inner_train.isdisjoint(inner_validation)
            assert inner_train | inner_validation == train
            assert {group_by_compound[c] for c in inner_train}.isdisjoint(
                group_by_compound[c] for c in inner_validation
            )
        print(f"Outer fold {i}: {len(train)} training, {len(held_out)} held out")


if __name__ == "__main__":
    main()
