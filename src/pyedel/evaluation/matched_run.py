"""Matched A/B/C/D nested fitting and outer evaluation.

The legacy path remains the driver for the first signed CDK2 matched study.
It consumes the frozen preparation produced by
:func:`pyedel.evaluation.preparation.prepare_evaluation_inputs` and executes one
candidate-selection-and-refit cycle per outer fold and cell:

1. For every declared candidate, fit on each inner training partition of each of
   the four recorded inner contexts, pool that context's validation predictions,
   and score pooled pKi MAE.
2. Average the four context means with equal weight, select the minimum, break an
   exact numerical tie by the frozen grid order.
3. Refit the selected candidate on the whole outer training population and
   predict the untouched outer test compounds exactly once.

The contextual path instead consumes an explicit NestedEvaluationPlan and one
typed matrix per representation and partition. Each inner fold uses its own
context-specific axis; candidate MAE pools all inner validation errors by
compound. The selected candidate is refit on the corresponding outer view.

No transform is fitted, no feature is selected, and nothing outside the outer
training fold informs the fit.
"""

from __future__ import annotations

import hashlib as hashlib
from collections.abc import Mapping
import math
from dataclasses import dataclass
from typing import Literal as Literal

import numpy as np
from numpy.typing import NDArray

from pyedel.evaluation.fitting_contract import (
    CandidateFamily,
    EvaluationCellPlan as EvaluationCellPlan,
    MatchedCells,
    PreprocessingSpec,
    RuntimeContract,
    derive_seed,
)
from pyedel.evaluation.paired_bootstrap import (
    BootstrapInterval,
    bagging_structural_gain,
    component_bootstrap_mae,
    matched_gain_intervals,
)
from pyedel.evaluation.nested import NestedEvaluationFold, NestedEvaluationPlan
from pyedel.modeling.contracts import Fold, Regressor, RegressorFactory
from pyedel.modeling.matrices import ModelingMatrix
from pyedel.modeling.subspace_bagging import (
    SubspaceBaggingRegressor,
    SubspaceLayout,
    SubspaceMode,
    SubspaceSpec,
)


__all__ = [
    "CandidateEvaluation",
    "ContextMatrices",
    "CellEvaluation",
    "ContrastSet",
    "FoldSelection",
    "MatchedEvaluationError",
    "MatchedEvaluationResult",
    "execute_matched_evaluation",
    "execute_contextual_matched_evaluation",
    "evaluate_subspace_outer_fold",
    "pooled_metric_block",
]


class MatchedEvaluationError(ValueError):
    """A signed evaluation invariant failed, so the run is invalid."""


type ContextMatrices = Mapping[tuple[str, str | None], Mapping[str, ModelingMatrix]]


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateEvaluation:
    """All selection evidence for one candidate, in declared inner-fold order."""

    candidate_index: int
    candidate_id: str
    context_mae: tuple[float, ...]
    mean_mae: float
    validation_counts: tuple[int, ...]
    inner_seeds: tuple[int, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class FoldSelection:
    """Selection evidence for one cell and one outer fold."""

    cell_id: str
    outer_fold_id: str
    candidate_index: int
    candidate_id: str
    context_mae: tuple[float, ...]
    mean_mae: float
    tie_broken: bool
    candidates: tuple[CandidateEvaluation, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class CellEvaluation:
    """Outer out-of-fold predictions and metrics for one cell."""

    cell_id: str
    compound_ids: tuple[str, ...]
    predictions: NDArray[np.float64]
    selections: tuple[FoldSelection, ...]
    metrics: dict[str, float | int | None]

    def __post_init__(self) -> None:
        if self.predictions.shape != (len(self.compound_ids),):
            raise MatchedEvaluationError("predictions must align with compounds.")
        if not bool(np.all(np.isfinite(self.predictions))):
            raise MatchedEvaluationError("predictions must be finite.")


@dataclass(frozen=True, slots=True, kw_only=True)
class ContrastSet:
    """The five predeclared improvement-positive contrasts and their intervals."""

    structural_gain_single: float
    structural_gain_ensemble: float
    ensemble_gain_ligand: float
    ensemble_gain_structure: float
    interaction: float
    confirmatory: BootstrapInterval
    intervals: dict[str, BootstrapInterval]


@dataclass(frozen=True, slots=True, kw_only=True)
class MatchedEvaluationResult:
    """Complete, reproducible result of one matched run."""

    cells: tuple[CellEvaluation, ...]
    contrasts: ContrastSet
    candidate_grid_fingerprint: str
    preparation_fingerprint: str
    runtime: RuntimeContract
    preprocessing: PreprocessingSpec
    seed_registry: tuple[tuple[str, str, int, int], ...]

    def cell(self, cell_id: str) -> CellEvaluation:
        """Return one evaluated cell."""
        for cell in self.cells:
            if cell.cell_id == cell_id:
                return cell
        raise MatchedEvaluationError(f"cell {cell_id!r} was not evaluated.")


def _spearman(a: NDArray[np.float64], b: NDArray[np.float64]) -> float:
    """Return the Spearman rank correlation, or NaN for a constant vector."""
    if a.size < 2:
        return float("nan")

    def average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        ranks = np.cumsum(counts) - (counts + 1) / 2.0
        return np.asarray(ranks[inverse], dtype=np.float64)

    ranks_a = average_ranks(a)
    ranks_b = average_ranks(b)
    centred_a = ranks_a - ranks_a.mean()
    centred_b = ranks_b - ranks_b.mean()
    denominator = float(np.sqrt((centred_a**2).sum() * (centred_b**2).sum()))
    if denominator == 0.0:
        return float("nan")
    return float((centred_a * centred_b).sum() / denominator)


def _require_mae(cell: CellEvaluation, label: str) -> float:
    """Return one cell's pooled MAE or fail closed."""
    value = cell.metrics.get("mae")
    if not isinstance(value, float):
        raise MatchedEvaluationError(f"cell {label} has no pooled MAE.")
    return value


def pooled_metric_block(
    *,
    truth: NDArray[np.float64],
    predicted: NDArray[np.float64],
) -> dict[str, float | int | None]:
    """Return the predeclared primary and secondary metrics for one cell."""
    if truth.shape != predicted.shape:
        raise MatchedEvaluationError("truth and predictions must align.")
    if truth.ndim != 1 or truth.size == 0:
        raise MatchedEvaluationError("metrics require a nonempty vector.")
    if not bool(np.isfinite(truth).all() and np.isfinite(predicted).all()):
        raise MatchedEvaluationError("metrics require finite values.")
    residual = predicted - truth
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    centred = truth - float(np.mean(truth))
    denominator = float(np.sum(centred**2))
    r2 = (
        None
        if denominator == 0.0
        else float(1.0 - float((residual**2).sum()) / denominator)
    )
    rho = _spearman(truth, predicted)
    return {
        "n": int(truth.size),
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "spearman": None if math.isnan(rho) else rho,
    }


def _cell_matrix(
    *,
    matrix: ModelingMatrix,
    representation_id: str,
    compound_ids: tuple[str, ...],
) -> NDArray[np.float64]:
    """Return the aligned feature block for one compound subset."""
    index = {
        compound.compound_id: position
        for position, compound in enumerate(matrix.compounds)
    }
    if set(compound_ids) - set(index):
        raise MatchedEvaluationError(
            f"{representation_id} does not cover the requested compounds."
        )
    rows = np.asarray(
        [index[compound_id] for compound_id in compound_ids], dtype=np.intp
    )
    values = np.asarray(matrix.values[rows], dtype=np.float64)
    if not np.isfinite(values).all():
        raise MatchedEvaluationError(f"{representation_id} block must be finite.")
    return values


def _candidate_key(factory: RegressorFactory) -> str:
    """Return a stable identifier for one candidate configuration."""
    fields = sorted(getattr(factory, "__dataclass_fields__", {}))
    parts = [factory.learner_id]
    for name in fields:
        value = getattr(factory, name, None)
        if name == "n_jobs":
            continue
        parts.append(f"{name}={value}")
    return "|".join(parts)


def _fit_predict(
    *,
    factory: RegressorFactory,
    seed: int,
    train_x: NDArray[np.float64],
    train_y: NDArray[np.float64],
    test_x: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Fit one estimator and return finite predictions."""
    estimator: Regressor = factory.create(seed=seed)
    estimator.fit(train_x, train_y)
    prediction = np.asarray(estimator.predict(test_x), dtype=np.float64)
    if prediction.shape != (test_x.shape[0],):
        raise MatchedEvaluationError("estimator returned an unexpected shape.")
    if not bool(np.all(np.isfinite(prediction))):
        raise MatchedEvaluationError("estimator returned non-finite predictions.")
    return prediction


def _context_mae(
    *,
    factory: RegressorFactory,
    fold: Fold,
    context: int,
    inner_tokens: dict[tuple[str, int], str],
    matrix: ModelingMatrix,
    representation_id: str,
    truth: dict[str, float],
    master_seed: int,
    candidate_index: int,
) -> float:
    """Return the pooled inner validation MAE for one context."""
    training_ids = tuple(compound.compound_id for compound in fold.training_compounds)
    tokens = sorted(
        {inner_tokens[(compound_id, context)] for compound_id in training_ids}
    )
    if len(tokens) != 3:
        raise MatchedEvaluationError(
            f"{fold.fold_id} context {context} must expose three inner folds."
        )
    absolute_error: list[NDArray[np.float64]] = []
    for token in tokens:
        inner_train = tuple(
            compound_id
            for compound_id in training_ids
            if inner_tokens[(compound_id, context)] != token
        )
        inner_validation = tuple(
            compound_id
            for compound_id in training_ids
            if inner_tokens[(compound_id, context)] == token
        )
        if not inner_train or not inner_validation:
            raise MatchedEvaluationError(f"{fold.fold_id}: empty inner partition.")
        seed = derive_seed(
            master_seed, factory.learner_id, fold.fold_id, context, candidate_index
        )
        prediction = _fit_predict(
            factory=factory,
            seed=seed,
            train_x=_cell_matrix(
                matrix=matrix,
                representation_id=representation_id,
                compound_ids=inner_train,
            ),
            train_y=np.asarray([truth[item] for item in inner_train], dtype=np.float64),
            test_x=_cell_matrix(
                matrix=matrix,
                representation_id=representation_id,
                compound_ids=inner_validation,
            ),
        )
        reference = np.asarray(
            [truth[item] for item in inner_validation], dtype=np.float64
        )
        absolute_error.append(np.abs(prediction - reference))
    return float(np.concatenate(absolute_error).mean())


def _compound_ids(fold: Fold) -> tuple[set[str], set[str]]:
    return (
        {item.compound_id for item in fold.training_compounds},
        {item.compound_id for item in fold.validation_compounds},
    )


def _validate_contexts(
    *,
    nested_plan: NestedEvaluationPlan,
    context_matrices: ContextMatrices,
    cells: MatchedCells,
    truth: Mapping[str, float],
    groups: Mapping[str, str],
) -> None:
    """Reject incorrect universes, mismatched controls and group overlap before fitting."""
    if set(groups) != set(truth) or not all(groups.values()):
        raise MatchedEvaluationError(
            "group identities must cover the response universe."
        )
    if not truth or not all(math.isfinite(value) for value in truth.values()):
        raise MatchedEvaluationError("response values must be finite.")
    ligand_id = cells.a.representation_id
    structural_id = cells.c.representation_id
    if ligand_id == structural_id:
        raise MatchedEvaluationError(
            "ligand and structural representations must differ."
        )
    expected: dict[tuple[str, str | None], Fold] = {}
    for nested in nested_plan.folds:
        outer = nested.outer_fold
        train, test = _compound_ids(outer)
        if train | test != set(truth):
            raise MatchedEvaluationError(
                "outer universe differs from response universe."
            )
        expected[(outer.fold_id, None)] = outer
        for inner in nested.inner_plan.folds:
            expected[(outer.fold_id, inner.fold_id)] = inner
    if set(context_matrices) != set(expected):
        raise MatchedEvaluationError(
            "context matrix keys do not match the nested plan."
        )
    for key, fold in expected.items():
        train, test = _compound_ids(fold)
        if {groups[item] for item in train} & {groups[item] for item in test}:
            raise MatchedEvaluationError(
                f"{key}: leakage component crosses the partition."
            )
        views = context_matrices[key]
        if set(views) != {ligand_id, structural_id}:
            raise MatchedEvaluationError(
                f"{key}: missing or unexpected representation."
            )
        for matrix in views.values():
            if {item.compound_id for item in matrix.compounds} != train | test:
                raise MatchedEvaluationError(
                    f"{key}: matrix universe differs from partition."
                )
        ligand, structural = views[ligand_id], views[structural_id]
        width = len(ligand.coordinates)
        if (
            len(structural.coordinates) <= width
            or structural.coordinate_ids[:width] != ligand.coordinate_ids
        ):
            raise MatchedEvaluationError(
                f"{key}: structural view lacks matched ligand prefix."
            )
        order = tuple(item.compound_id for item in ligand.compounds)
        if not np.array_equal(
            ligand.values,
            _cell_matrix(
                matrix=structural, representation_id=structural_id, compound_ids=order
            )[:, :width],
        ):
            raise MatchedEvaluationError(f"{key}: ligand blocks differ between arms.")
        # Context-specific structural axes may differ; the ligand-only view must not.
        outer_ligand = context_matrices[(key[0], None)][ligand_id]
        if ligand.coordinate_ids != outer_ligand.coordinate_ids or not np.array_equal(
            ligand.values,
            _cell_matrix(
                matrix=outer_ligand, representation_id=ligand_id, compound_ids=order
            ),
        ):
            raise MatchedEvaluationError(
                f"{key}: ligand-only view changes across contexts."
            )
    reference = context_matrices[(nested_plan.folds[0].outer_fold.fold_id, None)][
        ligand_id
    ]
    order = tuple(item.compound_id for item in reference.compounds)
    for nested in nested_plan.folds:
        matrix = context_matrices[(nested.outer_fold.fold_id, None)][ligand_id]
        if matrix.coordinate_ids != reference.coordinate_ids or not np.array_equal(
            reference.values,
            _cell_matrix(
                matrix=matrix, representation_id=ligand_id, compound_ids=order
            ),
        ):
            raise MatchedEvaluationError("ligand-only view changes across outer folds.")


def _evaluate_contextual_candidate(
    *,
    factory: RegressorFactory,
    outer_fold_id: str,
    inner_folds: tuple[Fold, ...],
    context_matrices: ContextMatrices,
    representation_id: str,
    truth: Mapping[str, float],
    master_seed: int,
    candidate_index: int,
) -> CandidateEvaluation:
    """Pool held-out inner errors, using each inner partition's own feature axes."""
    errors: list[NDArray[np.float64]] = []
    seeds: list[int] = []
    for inner in inner_folds:
        matrix = context_matrices[(outer_fold_id, inner.fold_id)][representation_id]
        train = tuple(item.compound_id for item in inner.training_compounds)
        test = tuple(item.compound_id for item in inner.validation_compounds)
        seed = derive_seed(
            master_seed,
            factory.learner_id,
            outer_fold_id,
            inner.fold_id,
            candidate_index,
        )
        seeds.append(seed)
        prediction = _fit_predict(
            factory=factory,
            seed=seed,
            train_x=_cell_matrix(
                matrix=matrix, representation_id=representation_id, compound_ids=train
            ),
            train_y=np.asarray([truth[item] for item in train], dtype=np.float64),
            test_x=_cell_matrix(
                matrix=matrix, representation_id=representation_id, compound_ids=test
            ),
        )
        errors.append(
            np.abs(
                prediction
                - np.asarray([truth[item] for item in test], dtype=np.float64)
            )
        )
    return CandidateEvaluation(
        candidate_index=candidate_index,
        candidate_id=_candidate_key(factory),
        context_mae=tuple(float(error.mean()) for error in errors),
        mean_mae=float(np.concatenate(errors).mean()),
        validation_counts=tuple(int(error.size) for error in errors),
        inner_seeds=tuple(seeds),
    )


def execute_contextual_matched_evaluation(
    *,
    cells: MatchedCells,
    families: dict[str, CandidateFamily],
    nested_plan: NestedEvaluationPlan,
    context_matrices: ContextMatrices,
    truth: dict[str, float],
    groups: Mapping[str, str],
    runtime: RuntimeContract,
    preprocessing: PreprocessingSpec,
    candidate_grid_fingerprint: str,
    preparation_fingerprint: str,
    reused_ligand_cells: tuple[CellEvaluation, CellEvaluation] | None = None,
) -> MatchedEvaluationResult:
    """Evaluate matched arms on explicit, independently materialized CV contexts.

    Matrix keys are ``(outer_fold_id, None)`` for outer assessment and
    ``(outer_fold_id, inner_fold_id)`` for inner selection. Eligibility must
    already have been established by the caller's frozen source manifests.
    Reused A/B controls require independently verified frozen provenance.
    """
    if set(groups) != set(truth):
        raise MatchedEvaluationError(
            "group identities must cover the response universe."
        )
    return execute_matched_evaluation(
        cells=cells,
        families=families,
        matrices={},
        folds=tuple(nested.outer_fold for nested in nested_plan.folds),
        inner_tokens={},
        truth=truth,
        runtime=runtime,
        preprocessing=preprocessing,
        component_index=tuple(groups[item] for item in sorted(truth)),
        candidate_grid_fingerprint=candidate_grid_fingerprint,
        preparation_fingerprint=preparation_fingerprint,
        nested_plan=nested_plan,
        context_matrices=context_matrices,
        reused_ligand_cells=reused_ligand_cells,
    )


def execute_matched_evaluation(
    *,
    cells: MatchedCells,
    families: dict[str, CandidateFamily],
    matrices: dict[str, ModelingMatrix],
    folds: tuple[Fold, ...],
    inner_tokens: dict[tuple[str, int], str],
    truth: dict[str, float],
    runtime: RuntimeContract,
    preprocessing: PreprocessingSpec,
    component_index: tuple[str, ...],
    candidate_grid_fingerprint: str,
    preparation_fingerprint: str,
    nested_plan: NestedEvaluationPlan | None = None,
    context_matrices: ContextMatrices | None = None,
    reused_ligand_cells: tuple[CellEvaluation, CellEvaluation] | None = None,
) -> MatchedEvaluationResult:
    """Execute the four cells; prefer the contextual entry point for new studies."""
    if (nested_plan is None) != (context_matrices is None):
        raise MatchedEvaluationError(
            "nested plan and context matrices must be supplied together."
        )
    contextual = nested_plan is not None and context_matrices is not None
    if reused_ligand_cells is not None and not contextual:
        raise MatchedEvaluationError("Reused controls require contextual inputs.")
    if contextual:
        if matrices or inner_tokens or nested_plan is None:
            raise MatchedEvaluationError(
                "legacy and contextual inputs cannot be mixed."
            )
        if folds != tuple(item.outer_fold for item in nested_plan.folds):
            raise MatchedEvaluationError("outer folds differ from nested plan.")
        if len(component_index) != len(truth):
            raise MatchedEvaluationError("component index differs from truth.")
        assert context_matrices is not None
        _validate_contexts(
            nested_plan=nested_plan,
            context_matrices=context_matrices,
            cells=cells,
            truth=truth,
            groups=dict(zip(sorted(truth), component_index, strict=True)),
        )
    inner_by_outer = (
        {}
        if nested_plan is None
        else {
            item.outer_fold.fold_id: item.inner_plan.folds for item in nested_plan.folds
        }
    )
    if preprocessing != PreprocessingSpec():
        raise MatchedEvaluationError(
            "the signed study requires the identity fail-closed preprocessing policy."
        )
    if runtime.estimator_n_jobs != 1:
        raise MatchedEvaluationError("the signed runtime fixes estimator n_jobs at 1.")

    compound_ids = tuple(sorted(truth))
    if len(component_index) != len(compound_ids):
        raise MatchedEvaluationError(
            "component_index must provide one component per compound."
        )
    predictions_by_cell: dict[str, dict[str, float]] = {}
    selections_by_cell: dict[str, list[FoldSelection]] = {}
    seed_registry: list[tuple[str, str, int, int]] = []

    reused: dict[str, CellEvaluation] = {}
    if reused_ligand_cells is not None:
        expected_ids = tuple(
            f"{plan.cell.information.value}::{plan.cell.learning.value}"
            for plan in (cells.a, cells.b)
        )
        if tuple(cell.cell_id for cell in reused_ligand_cells) != expected_ids:
            raise MatchedEvaluationError(
                "Reused controls must be the ordered A/B cells."
            )
        reused = {cell.cell_id: cell for cell in reused_ligand_cells}
        labels = np.asarray([truth[item] for item in compound_ids], dtype=np.float64)
        for cell in reused_ligand_cells:
            if cell.compound_ids != compound_ids:
                raise MatchedEvaluationError("Reused control compound axis differs.")
            if tuple(item.outer_fold_id for item in cell.selections) != tuple(
                fold.fold_id for fold in folds
            ) or any(item.cell_id != cell.cell_id for item in cell.selections):
                raise MatchedEvaluationError("Reused control selection axis differs.")
            if cell.metrics != pooled_metric_block(
                truth=labels, predicted=cell.predictions
            ):
                raise MatchedEvaluationError(
                    "Reused control metrics differ from predictions."
                )

    for plan in cells.ordered():
        cell_id = f"{plan.cell.information.value}::{plan.cell.learning.value}"
        family_id = plan.family_ids[0]
        if family_id not in families:
            raise MatchedEvaluationError(f"family {family_id!r} is not declared.")
        family = families[family_id]
        if cell_id in reused:
            control = reused[cell_id]
            for selection in control.selections:
                candidates = selection.candidates
                if len(candidates) != len(family.candidates) or any(
                    record.candidate_index != index
                    or record.candidate_id != _candidate_key(factory)
                    or record.inner_seeds
                    != tuple(
                        derive_seed(
                            runtime.master_seed,
                            factory.learner_id,
                            selection.outer_fold_id,
                            inner.fold_id,
                            index,
                        )
                        for inner in inner_by_outer[selection.outer_fold_id]
                    )
                    or record.validation_counts
                    != tuple(
                        len(inner.validation_compounds)
                        for inner in inner_by_outer[selection.outer_fold_id]
                    )
                    or not math.isfinite(record.mean_mae)
                    or not all(math.isfinite(value) for value in record.context_mae)
                    for index, (record, factory) in enumerate(
                        zip(candidates, family.candidates, strict=True)
                    )
                ):
                    raise MatchedEvaluationError(
                        "Reused control candidate evidence differs."
                    )
                best_index = min(
                    range(len(candidates)), key=lambda index: candidates[index].mean_mae
                )
                best = candidates[best_index]
                if (
                    selection.candidate_index != best_index
                    or selection.candidate_id != best.candidate_id
                    or selection.context_mae != best.context_mae
                    or selection.mean_mae != best.mean_mae
                ):
                    raise MatchedEvaluationError("Reused control selection differs.")
                seed_registry.append(
                    (
                        cell_id,
                        selection.outer_fold_id,
                        best_index,
                        derive_seed(
                            runtime.master_seed,
                            family_id,
                            selection.outer_fold_id,
                            best_index,
                        ),
                    )
                )
            predictions_by_cell[cell_id] = dict(
                zip(compound_ids, map(float, control.predictions), strict=True)
            )
            selections_by_cell[cell_id] = list(control.selections)
            continue
        collected: dict[str, float] = {}
        selections: list[FoldSelection] = []
        for fold in folds:
            matrix = (
                matrices.get(plan.representation_id)
                if context_matrices is None
                else context_matrices[(fold.fold_id, None)].get(plan.representation_id)
            )
            if matrix is None:
                raise MatchedEvaluationError(
                    f"representation {plan.representation_id!r} was not prepared."
                )
            training_ids = tuple(
                compound.compound_id for compound in fold.training_compounds
            )
            test_ids = tuple(
                compound.compound_id for compound in fold.validation_compounds
            )
            candidate_records: tuple[CandidateEvaluation, ...] = ()
            if context_matrices is not None:
                candidate_records = tuple(
                    _evaluate_contextual_candidate(
                        factory=factory,
                        outer_fold_id=fold.fold_id,
                        inner_folds=inner_by_outer[fold.fold_id],
                        context_matrices=context_matrices,
                        representation_id=plan.representation_id,
                        truth=truth,
                        master_seed=runtime.master_seed,
                        candidate_index=candidate_index,
                    )
                    for candidate_index, factory in enumerate(family.candidates)
                )
                scores = [record.mean_mae for record in candidate_records]
                all_context_scores = [
                    record.context_mae for record in candidate_records
                ]
            else:
                all_context_scores = [
                    tuple(
                        _context_mae(
                            factory=factory,
                            fold=fold,
                            context=context,
                            inner_tokens=inner_tokens,
                            matrix=matrix,
                            representation_id=plan.representation_id,
                            truth=truth,
                            master_seed=runtime.master_seed,
                            candidate_index=candidate_index,
                        )
                        for context in range(4)
                    )
                    for candidate_index, factory in enumerate(family.candidates)
                ]
                scores = [
                    float(np.mean(np.asarray(values))) for values in all_context_scores
                ]
            best_index = int(np.argmin(scores))
            tie_broken = scores.count(scores[best_index]) > 1
            selected = family.candidates[best_index]
            selections.append(
                FoldSelection(
                    cell_id=cell_id,
                    outer_fold_id=fold.fold_id,
                    candidate_index=best_index,
                    candidate_id=_candidate_key(selected),
                    context_mae=all_context_scores[best_index],
                    mean_mae=scores[best_index],
                    tie_broken=tie_broken,
                    candidates=candidate_records,
                )
            )
            outer_seed = derive_seed(
                runtime.master_seed, family_id, fold.fold_id, best_index
            )
            seed_registry.append((cell_id, fold.fold_id, best_index, outer_seed))
            prediction = _fit_predict(
                factory=selected,
                seed=outer_seed,
                train_x=_cell_matrix(
                    matrix=matrix,
                    representation_id=plan.representation_id,
                    compound_ids=training_ids,
                ),
                train_y=np.asarray(
                    [truth[item] for item in training_ids], dtype=np.float64
                ),
                test_x=_cell_matrix(
                    matrix=matrix,
                    representation_id=plan.representation_id,
                    compound_ids=test_ids,
                ),
            )
            for compound_id, value in zip(test_ids, prediction, strict=True):
                if compound_id in collected:
                    raise MatchedEvaluationError(
                        f"{cell_id}: compound predicted twice."
                    )
                collected[compound_id] = float(value)
        if set(collected) != set(compound_ids):
            raise MatchedEvaluationError(f"{cell_id}: incomplete outer coverage.")
        predictions_by_cell[cell_id] = collected
        selections_by_cell[cell_id] = selections

    labels = np.asarray([truth[item] for item in compound_ids], dtype=np.float64)
    evaluated: list[CellEvaluation] = []
    for plan in cells.ordered():
        cell_id = f"{plan.cell.information.value}::{plan.cell.learning.value}"
        values = np.asarray(
            [predictions_by_cell[cell_id][item] for item in compound_ids],
            dtype=np.float64,
        )
        evaluated.append(
            CellEvaluation(
                cell_id=cell_id,
                compound_ids=compound_ids,
                predictions=values,
                selections=tuple(selections_by_cell[cell_id]),
                metrics=pooled_metric_block(truth=labels, predicted=values),
            )
        )

    pair_a, pair_b, pair_c, pair_d = (
        evaluated[0],
        evaluated[1],
        evaluated[2],
        evaluated[3],
    )
    a = _require_mae(pair_a, "A")
    b = _require_mae(pair_b, "B")
    c = _require_mae(pair_c, "C")
    d = _require_mae(pair_d, "D")
    structural_gain_single = a - c
    structural_gain_ensemble = b - d
    ensemble_gain_ligand = a - b
    ensemble_gain_structure = c - d
    interaction = (b - d) - (a - c)

    if contextual:
        intervals = matched_gain_intervals(
            component_index=component_index,
            truth=labels,
            predictions=(
                pair_a.predictions,
                pair_b.predictions,
                pair_c.predictions,
                pair_d.predictions,
            ),
            resamples=runtime.bootstrap_resamples,
            seed=runtime.bootstrap_seed,
        )
        confirmatory = intervals["structural_gain_ensemble"]
    else:
        _, intervals = component_bootstrap_mae(
            component_index=component_index,
            truth=labels,
            predictions={cell.cell_id: cell.predictions for cell in evaluated},
            resamples=runtime.bootstrap_resamples,
            seed=runtime.bootstrap_seed,
        )
        confirmatory = bagging_structural_gain(
            component_index=component_index,
            truth=labels,
            ligand_predictions=np.asarray(
                [
                    predictions_by_cell["ligand_only::ensemble"][item]
                    for item in compound_ids
                ],
                dtype=np.float64,
            ),
            structural_predictions=np.asarray(
                [
                    predictions_by_cell["ligand_plus_structure::ensemble"][item]
                    for item in compound_ids
                ],
                dtype=np.float64,
            ),
            resamples=runtime.bootstrap_resamples,
            seed=runtime.bootstrap_seed,
        )
    return MatchedEvaluationResult(
        cells=tuple(evaluated),
        contrasts=ContrastSet(
            structural_gain_single=structural_gain_single,
            structural_gain_ensemble=structural_gain_ensemble,
            ensemble_gain_ligand=ensemble_gain_ligand,
            ensemble_gain_structure=ensemble_gain_structure,
            interaction=interaction,
            confirmatory=confirmatory,
            intervals=intervals,
        ),
        candidate_grid_fingerprint=candidate_grid_fingerprint,
        preparation_fingerprint=preparation_fingerprint,
        runtime=runtime,
        preprocessing=preprocessing,
        seed_registry=tuple(seed_registry),
    )


def evaluate_subspace_outer_fold(
    *,
    nested_fold: NestedEvaluationFold,
    context_matrices: ContextMatrices,
    representation_id: str,
    truth: Mapping[str, float],
    groups: Mapping[str, str],
    grid: tuple[SubspaceSpec, ...],
    mode: SubspaceMode,
    master_seed: int,
) -> tuple[CellEvaluation, tuple[CandidateEvaluation, ...]]:
    """Select a subspace candidate only on inner contexts and refit on the outer view.

    The caller must establish frozen receptor eligibility. The seed domain is shared
    across modes, so corresponding candidates use paired rows and tree randomness.
    """
    outer = nested_fold.outer_fold
    if not grid or len(set(grid)) != len(grid):
        raise MatchedEvaluationError("invalid subspace grid")
    if set(groups) != set(truth) or set(truth) != (
        _compound_ids(outer)[0] | _compound_ids(outer)[1]
    ):
        raise MatchedEvaluationError("response universe mismatch")

    def partition(
        fold: Fold, inner_id: str | None
    ) -> tuple[
        SubspaceLayout,
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        tuple[str, ...],
    ]:
        train = tuple(item.compound_id for item in fold.training_compounds)
        test = tuple(item.compound_id for item in fold.validation_compounds)
        if {groups[p] for p in train} & {groups[p] for p in test}:
            raise MatchedEvaluationError("group leakage")
        matrix = context_matrices[(outer.fold_id, inner_id)][representation_id]
        if {p.compound_id for p in matrix.compounds} != set(train) | set(test):
            raise MatchedEvaluationError("matrix universe mismatch")
        return (
            SubspaceLayout.from_coordinates(matrix.coordinates),
            _cell_matrix(
                matrix=matrix, representation_id=representation_id, compound_ids=train
            ),
            np.asarray([truth[p] for p in train], dtype=np.float64),
            _cell_matrix(
                matrix=matrix, representation_id=representation_id, compound_ids=test
            ),
            test,
        )

    inner_data = tuple(
        (f.fold_id, partition(f, f.fold_id)) for f in nested_fold.inner_plan.folds
    )
    records: list[CandidateEvaluation] = []
    for i, spec in enumerate(grid):
        errors: list[NDArray[np.float64]] = []
        seeds: list[int] = []
        for inner_id, (layout, train_x, train_y, test_x, test_ids) in inner_data:
            seed = derive_seed(
                master_seed, "paired_subspace", outer.fold_id, inner_id, i
            )
            seeds.append(seed)
            prediction = (
                SubspaceBaggingRegressor(layout=layout, spec=spec, mode=mode, seed=seed)
                .fit(train_x, train_y)
                .predict(test_x)
            )
            errors.append(
                np.abs(
                    prediction
                    - np.asarray([truth[p] for p in test_ids], dtype=np.float64)
                )
            )
        records.append(
            CandidateEvaluation(
                candidate_index=i,
                candidate_id=f"k{spec.receptors}_m{spec.n_estimators}",
                context_mae=tuple(float(e.mean()) for e in errors),
                mean_mae=float(np.concatenate(errors).mean()),
                validation_counts=tuple(int(e.size) for e in errors),
                inner_seeds=tuple(seeds),
            )
        )
    selected = min(records, key=lambda record: record.mean_mae)
    layout, train_x, train_y, test_x, test_ids = partition(outer, None)
    seed = derive_seed(
        master_seed, "paired_subspace", outer.fold_id, "refit", selected.candidate_index
    )
    prediction = (
        SubspaceBaggingRegressor(
            layout=layout, spec=grid[selected.candidate_index], mode=mode, seed=seed
        )
        .fit(train_x, train_y)
        .predict(test_x)
    )
    selection = FoldSelection(
        cell_id=mode,
        outer_fold_id=outer.fold_id,
        candidate_index=selected.candidate_index,
        candidate_id=selected.candidate_id,
        context_mae=selected.context_mae,
        mean_mae=selected.mean_mae,
        tie_broken=sum(r.mean_mae == selected.mean_mae for r in records) > 1,
        candidates=tuple(records),
    )
    return CellEvaluation(
        cell_id=mode,
        compound_ids=test_ids,
        predictions=prediction,
        selections=(selection,),
        metrics=pooled_metric_block(
            truth=np.asarray([truth[p] for p in test_ids], dtype=np.float64),
            predicted=prediction,
        ),
    ), tuple(records)
