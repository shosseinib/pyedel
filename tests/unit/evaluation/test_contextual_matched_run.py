"""Context-sensitive selection, leakage rejection and paired contrast witnesses."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.evaluation import matched_run
from pyedel.evaluation.fitting_contract import (
    PreprocessingSpec,
    RuntimeContract,
    build_candidate_grids,
    build_matched_cells,
)
from pyedel.evaluation.matched_run import MatchedEvaluationError, pooled_metric_block
from pyedel.evaluation.nested import NestedEvaluationFold, NestedEvaluationPlan
from pyedel.evaluation.paired_bootstrap import (
    bagging_structural_gain,
    matched_gain_intervals,
)
from pyedel.features.docking_projection import VINA_AFFINITY
from pyedel.features.representations import (
    FOUNDATION8_V1,
    LigandFeatureCoordinate,
    ReceptorFeatureCoordinate,
)
from pyedel.modeling.contracts import Fold, FoldPlan, RegressorFactory
from pyedel.modeling.matrices import ModelingMatrix
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def study() -> tuple[
    NestedEvaluationPlan,
    dict[tuple[str, str | None], dict[str, ModelingMatrix]],
    dict[str, float],
    dict[str, str],
]:
    compounds = tuple(
        CompoundIdentity(compound_id=f"CMPD_{i:06d}", preferred_name=f"fixture {i}")
        for i in range(1, 7)
    )
    truth = {p.compound_id: float(i) for i, p in enumerate(compounds, 1)}
    groups = {p.compound_id: f"group_{i}" for i, p in enumerate(compounds, 1)}
    ligand_axis = (
        LigandFeatureCoordinate(
            schema_id=FOUNDATION8_V1.schema_id, term=FOUNDATION8_V1.terms[0]
        ),
    )
    target = TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt", value="P24941"
        ),
    )
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=target,
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    receptor_axis = tuple(
        ReceptorFeatureCoordinate(
            receptor_state=ReceptorStateIdentity(
                receptor_state_id=f"RSTATE_{i:06d}",
                construct=construct,
                structure_reference=StructureReference(
                    structure_identifier=ExternalIdentifier(
                        namespace="PDB", value=f"X00{i}"
                    ),
                    chains=(
                        StructureChainReference(label_asym_id="A", auth_asym_id="A"),
                    ),
                ),
                completeness=StructureCompleteness.UNKNOWN,
                modification_state=ModificationState.UNKNOWN,
            ),
            schema_id="fixture_v1",
            term=VINA_AFFINITY,
        )
        for i in range(1, 4)
    )
    matrices: dict[tuple[str, str | None], dict[str, ModelingMatrix]] = {}
    nested: list[NestedEvaluationFold] = []

    def view(
        outer_id: str,
        inner_id: str | None,
        rows: tuple[CompoundIdentity, ...],
        width: int,
    ) -> None:
        ligand = np.asarray([[truth[p.compound_id]] for p in rows], dtype=np.float64)
        structure = np.column_stack(
            (ligand, *(ligand + 100 * i for i in range(1, width + 1)))
        )
        matrices[(outer_id, inner_id)] = {
            "r_l1": ModelingMatrix(
                compounds=rows, coordinates=ligand_axis, values=ligand
            ),
            "r_l1_structural": ModelingMatrix(
                compounds=rows,
                coordinates=(*ligand_axis, *receptor_axis[:width]),
                values=structure,
            ),
        }

    for i, outer_id in enumerate(("fold_a", "fold_b")):
        test = compounds[i * 3 : (i + 1) * 3]
        train = tuple(p for p in compounds if p not in test)
        outer = Fold(
            fold_id=outer_id, training_compounds=train, validation_compounds=test
        )
        view(outer_id, None, compounds, 3)
        inners = (
            Fold(
                fold_id="inner_a",
                training_compounds=train[1:],
                validation_compounds=train[:1],
            ),
            Fold(
                fold_id="inner_b",
                training_compounds=train[:1],
                validation_compounds=train[1:],
            ),
        )
        view(outer_id, "inner_a", train, 1)
        view(outer_id, "inner_b", train, 2)
        nested.append(
            NestedEvaluationFold(
                outer_fold=outer, inner_plan=FoldPlan(plan_id="inner", folds=inners)
            )
        )
    return (
        NestedEvaluationPlan(plan_id="fixture", folds=tuple(nested)),
        matrices,
        truth,
        groups,
    )


def run(
    plan: NestedEvaluationPlan,
    matrices: matched_run.ContextMatrices,
    truth: dict[str, float],
    groups: dict[str, str],
    reused: tuple[matched_run.CellEvaluation, matched_run.CellEvaluation] | None = None,
) -> matched_run.MatchedEvaluationResult:
    grid = build_candidate_grids()
    # Fractional sampling can yield zero samples in sklearn 1.7.2 when an
    # inner training fold contains one observation. Use two full-sample
    # candidates for this synthetic fixture. The production grid is unchanged.
    tree = grid.family("decision_tree")
    bagging = grid.family("bagging")
    families = {
        "decision_tree": replace(tree, candidates=tree.candidates[:2]),
        "bagging": replace(
            bagging, candidates=(bagging.candidates[0], bagging.candidates[2])
        ),
    }
    return matched_run.execute_contextual_matched_evaluation(
        cells=build_matched_cells(),
        families=families,
        nested_plan=plan,
        context_matrices=matrices,
        truth=truth,
        groups=groups,
        runtime=RuntimeContract(bootstrap_resamples=30),
        preprocessing=PreprocessingSpec(),
        candidate_grid_fingerprint="fixture",
        preparation_fingerprint="fixture",
        reused_ligand_cells=reused,
    )


def test_uses_each_inner_axis_and_pools_by_compound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan, matrices, truth, groups = study()
    calls: list[tuple[int, int, int]] = []

    def predict(
        *,
        factory: RegressorFactory,
        seed: int,
        train_x: NDArray[np.float64],
        train_y: NDArray[np.float64],
        test_x: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        assert not set(train_x[:, 0]) & set(test_x[:, 0])
        assert np.array_equal(train_x[:, 0], train_y)
        assert train_x.shape[1] == test_x.shape[1]
        calls.append((train_x.shape[1], train_y.size, test_x.shape[0]))
        return np.asarray([float(train_y.mean())] * test_x.shape[0], dtype=np.float64)

    monkeypatch.setattr(matched_run, "_fit_predict", predict)
    result = run(plan, matrices, truth, groups)
    assert len(calls) == 40  # 4 arms x 2 outer x (2 candidates x 2 inner + 1 refit)
    assert calls.count((2, 2, 1)) == 8
    assert calls.count((3, 1, 2)) == 8
    assert calls.count((4, 3, 3)) == 4
    for cell in result.cells:
        assert len(cell.compound_ids) == 6
        for selected in cell.selections:
            assert selected.candidate_index == 0 and selected.tie_broken
            assert len(selected.candidates) == 2
            candidate = selected.candidates[0]
            assert candidate.validation_counts == (1, 2)
            np.testing.assert_allclose(
                candidate.mean_mae,
                (candidate.context_mae[0] + 2 * candidate.context_mae[1]) / 3,
                rtol=1e-6,
                atol=1e-12,
            )
            assert candidate.inner_seeds[0] != candidate.inner_seeds[1]
    assert all(value.estimate == 0.0 for value in result.contrasts.intervals.values())


def test_real_estimators_are_deterministic_and_outer_labels_isolated() -> None:
    plan, matrices, truth, groups = study()
    first = run(plan, matrices, truth, groups)
    again = run(plan, matrices, truth, groups)
    changed = dict(truth)
    for item in plan.folds[0].outer_fold.validation_compounds:
        changed[item.compound_id] += 1000.0
    third = run(plan, matrices, changed, groups)
    for left, right, perturbed in zip(
        first.cells, again.cells, third.cells, strict=True
    ):
        assert np.array_equal(left.predictions, right.predictions)
        assert left.selections[0] == perturbed.selections[0]
        assert np.array_equal(left.predictions[:3], perturbed.predictions[:3])
    assert (
        first.contrasts.confirmatory
        == first.contrasts.intervals["structural_gain_ensemble"]
    )


@pytest.mark.parametrize(
    "defect", ("missing_context", "group_overlap", "matrix_universe", "ligand_drift")
)
def test_fail_closed_before_fitting(
    defect: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan, matrices, truth, groups = study()
    key = ("fold_a", "inner_a")
    if defect == "missing_context":
        del matrices[key]
    elif defect == "group_overlap":
        groups["CMPD_000001"] = groups["CMPD_000004"]
    elif defect == "matrix_universe":
        matrices[key] = matrices[("fold_a", None)]
    else:
        matrix = matrices[key]["r_l1_structural"]
        values = matrix.values.copy()
        values[:, 0] += 1
        matrices[key]["r_l1_structural"] = replace(matrix, values=values)

    def forbidden(**kwargs: object) -> NDArray[np.float64]:
        pytest.fail("must reject invalid context before fitting")

    monkeypatch.setattr(matched_run, "_fit_predict", forbidden)
    with pytest.raises(MatchedEvaluationError):
        run(plan, matrices, truth, groups)


def test_spearman_uses_average_tied_ranks_and_constant_is_undefined() -> None:
    truth = np.asarray([1.0, 2.0, 3.0, 4.0])
    value = pooled_metric_block(
        truth=truth, predicted=np.asarray([1.0, 1.0, 3.0, 4.0])
    )["spearman"]
    assert value is not None
    np.testing.assert_allclose(value, np.sqrt(0.9), rtol=1e-6, atol=1e-12)
    assert pooled_metric_block(truth=truth, predicted=np.ones(4))["spearman"] is None


def test_all_contrast_intervals_match_explicit_component_resampling() -> None:
    truth = np.zeros(5)
    predictions = (
        np.asarray([4.0, 2.0, 3.0, 1.0, 0.0]),
        np.asarray([3.0, 2.0, 4.0, 1.0, 0.0]),
        np.asarray([2.0, 3.0, 1.0, 0.0, 1.0]),
        np.asarray([1.0, 1.0, 2.0, 1.0, 0.0]),
    )
    components = ("g1", "g1", "g2", "g3", "g3")
    intervals = matched_gain_intervals(
        component_index=components,
        truth=truth,
        predictions=predictions,
        resamples=100,
        seed=18,
    )
    rng = np.random.default_rng(18)
    groups = ([0, 1], [2], [3, 4])
    samples: list[tuple[float, float, float, float, float]] = []
    for _ in range(100):
        draw = rng.integers(0, 3, size=3)
        rows = [r for g in draw for r in groups[int(g)]]
        a, b, c, d = [float(p[rows].mean()) for p in predictions]
        samples.append((a - c, b - d, a - b, c - d, (b - d) - (a - c)))
    expected = np.quantile(np.asarray(samples), (0.025, 0.975), axis=0)
    for i, interval in enumerate(intervals.values()):
        np.testing.assert_allclose(
            interval.lower, float(expected[0, i]), rtol=1e-6, atol=1e-12
        )
        np.testing.assert_allclose(
            interval.upper, float(expected[1, i]), rtol=1e-6, atol=1e-12
        )
    legacy = bagging_structural_gain(
        component_index=components,
        truth=truth,
        ligand_predictions=predictions[1],
        structural_predictions=predictions[3],
        resamples=100,
        seed=18,
    )
    np.testing.assert_allclose(
        intervals["structural_gain_ensemble"].estimate,
        legacy.estimate,
        rtol=1e-6,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        intervals["structural_gain_ensemble"].lower, legacy.lower, rtol=1e-6, atol=1e-12
    )
    np.testing.assert_allclose(
        intervals["structural_gain_ensemble"].upper, legacy.upper, rtol=1e-6, atol=1e-12
    )


def test_reuse_controls_skips_ligand_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    plan, matrices, truth, groups = study()
    calls: list[int] = []

    def predict(
        *,
        factory: RegressorFactory,
        seed: int,
        train_x: NDArray[np.float64],
        train_y: NDArray[np.float64],
        test_x: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        calls.append(train_x.shape[1])
        return np.asarray([float(train_y.mean())] * test_x.shape[0], dtype=np.float64)

    monkeypatch.setattr(matched_run, "_fit_predict", predict)
    original = run(plan, matrices, truth, groups)
    calls.clear()
    controls = (original.cells[0], original.cells[1])
    result = run(plan, matrices, truth, groups, controls)
    assert len(calls) == 20 and min(calls) > 1
    for expected, actual in zip(original.cells, result.cells, strict=True):
        np.testing.assert_array_equal(expected.predictions, actual.predictions)
        assert expected.selections == actual.selections
    assert original.seed_registry == result.seed_registry
    assert original.contrasts == result.contrasts

    calls.clear()
    with pytest.raises(MatchedEvaluationError, match="ordered A/B"):
        run(plan, matrices, truth, groups, (controls[1], controls[0]))
    with pytest.raises(MatchedEvaluationError, match="compound axis"):
        run(
            plan,
            matrices,
            truth,
            groups,
            (
                replace(
                    controls[0], compound_ids=tuple(reversed(controls[0].compound_ids))
                ),
                controls[1],
            ),
        )
    with pytest.raises(MatchedEvaluationError, match="metrics differ"):
        run(
            plan,
            matrices,
            truth,
            groups,
            (
                replace(controls[0], predictions=controls[0].predictions + 1),
                controls[1],
            ),
        )
    assert not calls


def test_subspace_selection_uses_contexts_and_ignores_outer_test_labels() -> None:
    from pyedel.modeling.subspace_bagging import SubspaceSpec

    plan, matrices, truth, groups = study()
    nested = plan.folds[0]
    grid = (SubspaceSpec(1, 3), SubspaceSpec(1, 5))
    first, records = matched_run.evaluate_subspace_outer_fold(
        nested_fold=nested,
        context_matrices=matrices,
        representation_id="r_l1_structural",
        truth=truth,
        groups=groups,
        grid=grid,
        mode="receptor",
        master_seed=17,
    )
    changed = dict(truth)
    for item in nested.outer_fold.validation_compounds:
        changed[item.compound_id] += 1000.0
    second, changed_records = matched_run.evaluate_subspace_outer_fold(
        nested_fold=nested,
        context_matrices=matrices,
        representation_id="r_l1_structural",
        truth=changed,
        groups=groups,
        grid=grid,
        mode="receptor",
        master_seed=17,
    )
    assert records == changed_records
    assert first.selections == second.selections
    np.testing.assert_array_equal(first.predictions, second.predictions)
    assert records[0].validation_counts == (1, 2)
    np.testing.assert_allclose(
        records[0].mean_mae,
        (records[0].context_mae[0] + 2 * records[0].context_mae[1]) / 3,
    )
    with pytest.raises(ValueError, match="invalid sampling domain"):
        matched_run.evaluate_subspace_outer_fold(
            nested_fold=nested,
            context_matrices=matrices,
            representation_id="r_l1_structural",
            truth=truth,
            groups=groups,
            grid=(SubspaceSpec(2, 3),),
            mode="receptor",
            master_seed=17,
        )
    broken = dict(groups)
    broken[nested.outer_fold.training_compounds[0].compound_id] = groups[
        nested.outer_fold.validation_compounds[0].compound_id
    ]
    with pytest.raises(MatchedEvaluationError, match="group leakage"):
        matched_run.evaluate_subspace_outer_fold(
            nested_fold=nested,
            context_matrices=matrices,
            representation_id="r_l1_structural",
            truth=truth,
            groups=broken,
            grid=grid,
            mode="receptor",
            master_seed=17,
        )
