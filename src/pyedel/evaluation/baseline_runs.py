"""Deterministic, leakage-safe execution of pre-registered ligand-only baselines.

The module implements the first falsification pilot for one target: a
nearest-neighbour similarity control, a training-fold mean control, a single
decision-tree learner, and a bagged decision-tree ensemble. All four consume one
frozen representation and one frozen grouped fold assignment. Nothing here
chooses a split, a representation or a search space from outer-test results.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from enum import StrEnum as StrEnum
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity as CompoundIdentity
from pyedel.evaluation._validation import is_of_type
from pyedel.evaluation.assignments import FoldAssignment
from pyedel.features.fingerprints import FingerprintMatrix, morgan_tanimoto_matrix
from pyedel.modeling.contracts import Regressor
from pyedel.modeling.sklearn_estimators import (
    BaggingRegressorFactory,
    DecisionTreeRegressorFactory,
)


__all__ = [
    "BAGGING_ESTIMATORS",
    "BaselineError",
    "BaselinePrediction",
    "BaselineRun",
    "GroupedDifferenceEstimate",
    "MetricScores",
    "TreeCandidate",
    "TREE_CANDIDATES",
    "alignment_signature",
    "bootstrap_paired_mae_difference",
    "execute_ligand_only_baselines",
    "pooled_metrics",
    "score_predictions",
]


class BaselineError(ValueError):
    """Raised when a baseline invariant fails and the run is invalid."""


@dataclass(frozen=True, slots=True, kw_only=True)
class TreeCandidate:
    """One pre-registered decision-tree configuration shared by both learners."""

    max_depth: int | None
    min_samples_leaf: int

    def __post_init__(self) -> None:
        """Validate the tree depth and leaf-size bounds."""
        if self.max_depth is not None and (
            isinstance(self.max_depth, bool)
            or not is_of_type(self.max_depth, int)
            or self.max_depth <= 0
        ):
            raise ValueError("max_depth must be a positive integer or None.")
        if (
            isinstance(self.min_samples_leaf, bool)
            or not is_of_type(self.min_samples_leaf, int)
            or self.min_samples_leaf <= 0
        ):
            raise ValueError("min_samples_leaf must be a positive integer.")

    @property
    def candidate_id(self) -> str:
        """Return a stable identifier used for deterministic tie-breaking."""
        depth = "none" if self.max_depth is None else str(self.max_depth)
        return f"depth_{depth}_leaf_{self.min_samples_leaf}"

    @property
    def order_key(self) -> tuple[int, int]:
        """Return the frozen ordering key used to break selection ties."""
        depth = 10_000 if self.max_depth is None else self.max_depth
        return (depth, self.min_samples_leaf)

    def record(self) -> dict[str, object]:
        """Return a serialization-ready record."""
        return {
            "candidate_id": self.candidate_id,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
        }


TREE_CANDIDATES: tuple[TreeCandidate, ...] = tuple(
    TreeCandidate(max_depth=depth, min_samples_leaf=leaf)
    for depth in (2, 4, None)
    for leaf in (2, 5)
)

SEED = 20261108
BAGGING_ESTIMATORS = 100
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 20261109


def _metrics(
    truth: NDArray[np.float64],
    predicted: NDArray[np.float64],
) -> MetricScores:
    """Return MAE, RMSE, and R2 for one aligned prediction vector."""
    if truth.shape != predicted.shape:
        raise BaselineError("truth and predicted vectors must be aligned.")
    if truth.size == 0:
        raise BaselineError("metrics require at least one prediction.")
    if not bool(np.all(np.isfinite(predicted))):
        raise BaselineError("predictions must be finite.")

    residual = predicted - truth
    mae = float(np.mean(np.abs(residual)))
    rmse = float(np.sqrt(np.mean(residual**2)))
    centered = truth - float(np.mean(truth))
    denominator = float(np.sum(centered**2))
    if denominator == 0.0:
        r2 = float("nan")
        constant_baseline = True
    else:
        r2 = float(1.0 - float(np.sum(residual**2)) / denominator)
        constant_baseline = False
    return MetricScores(
        n=int(truth.size),
        mae=mae,
        rmse=rmse,
        r2=r2,
        constant_baseline=constant_baseline,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class MetricScores:
    """One aggregated metric triple with its sample size."""

    n: int
    mae: float
    rmse: float
    r2: float
    constant_baseline: bool = False

    def __post_init__(self) -> None:
        """Validate metric finiteness and sample size."""
        if isinstance(self.n, bool) or not is_of_type(self.n, int) or self.n <= 0:
            raise ValueError("n must be a positive integer.")
        for field_name, value in (
            ("mae", self.mae),
            ("rmse", self.rmse),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise ValueError(f"{field_name} must be finite and non-negative.")
        if not self.constant_baseline and not math.isfinite(self.r2):
            raise ValueError("r2 must be finite unless the baseline is constant.")

    def record(self) -> dict[str, object]:
        """Return a JSON-safe metric record, preserving a non-finite R2 as null."""
        return {
            "n": self.n,
            "mae": self.mae,
            "rmse": self.rmse,
            "r2": None if not math.isfinite(self.r2) else self.r2,
            "constant_baseline": self.constant_baseline,
        }


def score_predictions(
    *,
    compound_ids: tuple[str, ...],
    truth: tuple[float, ...],
    predicted: tuple[float, ...],
) -> MetricScores:
    """Score one compound-aligned prediction vector."""
    if len(compound_ids) != len(truth) or len(truth) != len(predicted):
        raise BaselineError("compound_ids, truth and predicted must be aligned.")
    return _metrics(
        np.asarray(truth, dtype=np.float64),
        np.asarray(predicted, dtype=np.float64),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class BaselinePrediction:
    """One out-of-fold prediction of one baseline for one compound."""

    compound_id: str
    value: float
    outer_fold_id: str
    component_id: str
    detail: str = ""

    def __post_init__(self) -> None:
        """Validate identity and finiteness."""
        for field_name, value in (
            ("compound_id", self.compound_id),
            ("outer_fold_id", self.outer_fold_id),
            ("component_id", self.component_id),
        ):
            if not is_of_type(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty string.")
        if not math.isfinite(self.value):
            raise ValueError("prediction value must be finite.")


@dataclass(frozen=True, slots=True, kw_only=True)
class FoldSelection:
    """The configuration selected inside one outer fold, per learner."""

    outer_fold_id: str
    single_candidate_id: str
    ensemble_candidate_id: str
    single_inner_mae: float
    ensemble_inner_mae: float
    single_tie: bool
    ensemble_tie: bool

    def record(self) -> dict[str, object]:
        """Return a JSON-safe selection record."""
        return {
            "outer_fold_id": self.outer_fold_id,
            "single_candidate_id": self.single_candidate_id,
            "ensemble_candidate_id": self.ensemble_candidate_id,
            "single_inner_cv_mae": self.single_inner_mae,
            "ensemble_inner_cv_mae": self.ensemble_inner_mae,
            "single_selection_tie_broken": self.single_tie,
            "ensemble_selection_tie_broken": self.ensemble_tie,
        }


@dataclass(frozen=True, slots=True, kw_only=True)
class BaselineRun:
    """Complete, aligned result of one ligand-only falsification pilot."""

    baselines: tuple[str, ...]
    compound_ids: tuple[str, ...]
    predictions: dict[str, tuple[BaselinePrediction, ...]] = field(
        default_factory=dict[str, tuple[BaselinePrediction, ...]]
    )
    selections: tuple[FoldSelection, ...] = ()

    def __post_init__(self) -> None:
        """Validate baseline coverage, alignment, and exactly-once prediction."""
        if not is_of_type(self.baselines, tuple) or not self.baselines:
            raise ValueError("baselines must be a non-empty tuple.")
        if not is_of_type(self.compound_ids, tuple) or not self.compound_ids:
            raise ValueError("compound_ids must be a non-empty tuple.")
        expected = set(self.compound_ids)
        if len(expected) != len(self.compound_ids):
            raise ValueError("compound_ids must not contain duplicates.")
        for baseline_id, items in self.predictions.items():
            if baseline_id not in self.baselines:
                raise ValueError(f"undeclared baseline {baseline_id!r} in results.")
            predicted_ids = tuple(item.compound_id for item in items)
            if len(set(predicted_ids)) != len(predicted_ids):
                raise ValueError(
                    f"{baseline_id}: a compound must be predicted exactly once."
                )
            if set(predicted_ids) != expected:
                raise ValueError(
                    f"{baseline_id}: predictions do not cover the compound universe."
                )
            if predicted_ids != tuple(sorted(predicted_ids)):
                raise ValueError(
                    f"{baseline_id}: predictions must be ordered by compound id."
                )
        missing = set(self.baselines) - set(self.predictions)
        if missing:
            raise ValueError(f"missing baseline results: {sorted(missing)}")

    def values(self, baseline_id: str) -> tuple[float, ...]:
        """Return the ordered prediction values of one baseline."""
        return tuple(item.value for item in self.predictions[baseline_id])

    def pooled(self, baseline_id: str, truth: dict[str, float]) -> MetricScores:
        """Return pooled metrics of one baseline over the whole cohort."""
        return score_predictions(
            compound_ids=self.compound_ids,
            truth=tuple(truth[item] for item in self.compound_ids),
            predicted=self.values(baseline_id),
        )

    def per_fold(
        self,
        baseline_id: str,
        truth: dict[str, float],
    ) -> dict[str, MetricScores]:
        """Return per-outer-fold metrics of one baseline."""
        by_fold: dict[str, list[BaselinePrediction]] = {}
        for item in self.predictions[baseline_id]:
            by_fold.setdefault(item.outer_fold_id, []).append(item)
        result: dict[str, MetricScores] = {}
        for fold_id in sorted(by_fold):
            items = by_fold[fold_id]
            result[fold_id] = score_predictions(
                compound_ids=tuple(item.compound_id for item in items),
                truth=tuple(truth[item.compound_id] for item in items),
                predicted=tuple(item.value for item in items),
            )
        return result


@dataclass(frozen=True, slots=True, kw_only=True)
class GroupedDifferenceEstimate:
    """Descriptive component-bootstrap estimate of a paired MAE difference."""

    baseline_a: str
    baseline_b: str
    observed_difference: float
    bootstrap_mean: float
    lower_quantile: float
    upper_quantile: float
    resamples: int
    seed: int
    components: int
    quantile_levels: tuple[float, float]

    def record(self) -> dict[str, object]:
        """Return a JSON-safe estimate record."""
        return {
            "baseline_a": self.baseline_a,
            "baseline_b": self.baseline_b,
            "definition": "MAE(A) - MAE(B); positive favours baseline B",
            "observed_difference": self.observed_difference,
            "bootstrap_mean": self.bootstrap_mean,
            "lower_quantile": self.lower_quantile,
            "upper_quantile": self.upper_quantile,
            "resamples": self.resamples,
            "seed": self.seed,
            "components": self.components,
            "quantile_levels": list(self.quantile_levels),
            "interpretation": (
                "descriptive only; the outer folds are not independent "
                "biological experiments and this interval is not a claim of "
                "generalizable superiority"
            ),
        }


def pooled_metrics(
    *,
    compound_ids: tuple[str, ...],
    truth: dict[str, float],
    predicted: dict[str, float],
) -> MetricScores:
    """Return pooled metrics for one aligned prediction dictionary."""
    if set(predicted) != set(compound_ids):
        raise BaselineError("predicted compounds must equal the cohort universe.")
    return score_predictions(
        compound_ids=compound_ids,
        truth=tuple(truth[item] for item in compound_ids),
        predicted=tuple(predicted[item] for item in compound_ids),
    )


def _select_candidate(
    *,
    scores: dict[str, float],
) -> tuple[str, float, bool]:
    """Return the best candidate id, its score, and whether a tie was broken."""
    if not scores:
        raise BaselineError("candidate selection requires at least one score.")
    ordered = sorted(scores.items(), key=lambda item: (item[1], item[0]))
    best_id, best_score = ordered[0]
    tie = len(ordered) > 1 and math.isclose(
        ordered[1][1], best_score, rel_tol=0.0, abs_tol=1e-12
    )
    return best_id, best_score, tie


def _candidate_by_id(candidate_id: str) -> TreeCandidate:
    """Return the frozen candidate with the given identifier."""
    for candidate in TREE_CANDIDATES:
        if candidate.candidate_id == candidate_id:
            return candidate
    raise BaselineError(f"unknown candidate {candidate_id!r}.")


def _single_learner(candidate: TreeCandidate) -> Regressor:
    """Return a fresh single-tree regressor for one candidate."""
    return DecisionTreeRegressorFactory(
        max_depth=candidate.max_depth,
        min_samples_leaf=candidate.min_samples_leaf,
    ).create(seed=SEED)


class _BaggingParameterSetter(Protocol):
    """The concrete sklearn bagging configuration operation used by this pilot."""

    def set_params(self, *, estimator: Regressor) -> object: ...


def _ensemble_learner(candidate: TreeCandidate, *, n_jobs: int) -> Regressor:
    """Return a fresh bagged-tree regressor for one candidate."""
    factory = BaggingRegressorFactory(
        n_estimators=BAGGING_ESTIMATORS,
        bootstrap=True,
        n_jobs=n_jobs,
    )
    estimator = factory.create(seed=SEED)
    base = DecisionTreeRegressorFactory(
        max_depth=candidate.max_depth,
        min_samples_leaf=candidate.min_samples_leaf,
    ).create(seed=SEED)
    # The concrete BaggingRegressorFactory returns sklearn BaggingRegressor.
    cast(_BaggingParameterSetter, estimator).set_params(estimator=base)
    return estimator


def _nearest_neighbours(
    *,
    feature_matrix: FingerprintMatrix,
    training_ids: tuple[str, ...],
    query_ids: tuple[str, ...],
    labels: dict[str, float],
) -> tuple[dict[str, float], dict[str, str]]:
    """Return 1-NN Tanimoto predictions from training compounds only."""
    similarities = morgan_tanimoto_matrix(fingerprint_rows=feature_matrix.values)
    position = {
        compound_id: index
        for index, compound_id in enumerate(feature_matrix.compound_ids)
    }
    training_positions = [position[item] for item in training_ids]
    predictions: dict[str, float] = {}
    neighbours: dict[str, str] = {}
    for query in query_ids:
        query_row = similarities[position[query]]
        best_id = None
        best_similarity = -1.0
        for candidate_id, candidate_position in zip(
            training_ids, training_positions, strict=True
        ):
            similarity = float(query_row[candidate_position])
            if similarity > best_similarity or (
                math.isclose(similarity, best_similarity, abs_tol=1e-12)
                and best_id is not None
                and candidate_id < best_id
            ):
                best_id = candidate_id
                best_similarity = similarity
        if best_id is None:
            raise BaselineError(
                f"{query}: no training compound available for nearest-neighbour "
                "prediction."
            )
        predictions[query] = labels[best_id]
        neighbours[query] = best_id
    return predictions, neighbours


def execute_ligand_only_baselines(
    *,
    feature_matrix: FingerprintMatrix,
    assignment: FoldAssignment,
    labels: dict[str, float],
    n_jobs: int = 4,
) -> BaselineRun:
    """Execute the four pre-registered ligand-only baselines out of fold."""
    if not is_of_type(feature_matrix, FingerprintMatrix):
        raise BaselineError("feature_matrix must be a FingerprintMatrix.")
    if not is_of_type(assignment, FoldAssignment):
        raise BaselineError("assignment must be a FoldAssignment.")
    if isinstance(n_jobs, bool) or not is_of_type(n_jobs, int) or n_jobs < 1:
        raise BaselineError("n_jobs must be a positive integer.")

    compound_ids = tuple(item.compound_id for item in assignment.assignments)
    if set(compound_ids) != set(labels):
        raise BaselineError("labels must cover exactly the assigned compounds.")
    if set(compound_ids) != set(feature_matrix.compound_ids):
        raise BaselineError("features must cover exactly the assigned compounds.")

    component_of = {
        item.compound_id: item.component_id for item in assignment.assignments
    }
    _outer_of = {
        item.compound_id: item.outer_fold_id for item in assignment.assignments
    }
    inner_of = {
        (context, item.compound_id): inner
        for item in assignment.assignments
        for context, inner in item.inner_fold_ids
    }
    outer_folds = tuple(sorted({item.outer_fold_id for item in assignment.assignments}))
    inner_folds = tuple(
        sorted(
            {
                inner
                for item in assignment.assignments
                for _c, inner in item.inner_fold_ids
            }
        )
    )

    collected: dict[str, list[BaselinePrediction]] = {
        "target_mean_control": [],
        "chemical_similarity_knn": [],
        "ligand_only_single_learner": [],
        "ligand_only_ensemble_learning": [],
    }
    selections: list[FoldSelection] = []

    for outer_fold_id in outer_folds:
        test_ids = tuple(
            sorted(
                item.compound_id
                for item in assignment.assignments
                if item.outer_fold_id == outer_fold_id
            )
        )
        training_ids = tuple(sorted(set(compound_ids) - set(test_ids)))
        if not test_ids or not training_ids:
            raise BaselineError(f"{outer_fold_id}: empty train or test partition.")
        if set(component_of[item] for item in test_ids) & set(
            component_of[item] for item in training_ids
        ):
            raise BaselineError(
                f"{outer_fold_id}: a leakage component crosses the train/test boundary."
            )

        test_matrix = feature_matrix.rows_for(test_ids)
        training_matrix = feature_matrix.rows_for(training_ids)
        training_labels = np.asarray(
            [labels[item] for item in training_ids], dtype=np.float64
        )

        # Controls: both restricted to outer-training evidence.
        test_mean = float(np.mean(training_labels))
        for item in test_ids:
            collected["target_mean_control"].append(
                BaselinePrediction(
                    compound_id=item,
                    value=test_mean,
                    outer_fold_id=outer_fold_id,
                    component_id=component_of[item],
                    detail=f"training_mean_n={len(training_ids)}",
                )
            )
        knn_predictions, neighbours = _nearest_neighbours(
            feature_matrix=feature_matrix,
            training_ids=training_ids,
            query_ids=test_ids,
            labels=labels,
        )
        for item in test_ids:
            collected["chemical_similarity_knn"].append(
                BaselinePrediction(
                    compound_id=item,
                    value=knn_predictions[item],
                    outer_fold_id=outer_fold_id,
                    component_id=component_of[item],
                    detail=f"nearest_training={neighbours[item]}",
                )
            )

        # Inner-CV selection, restricted to the outer-training members.
        single_scores: dict[str, float] = {}
        ensemble_scores: dict[str, float] = {}
        for candidate in TREE_CANDIDATES:
            single_fold_errors: list[float] = []
            ensemble_fold_errors: list[float] = []
            for inner_fold_id in inner_folds:
                inner_validation = tuple(
                    sorted(
                        item
                        for item in training_ids
                        if inner_of.get((outer_fold_id, item)) == inner_fold_id
                    )
                )
                inner_training = tuple(
                    sorted(set(training_ids) - set(inner_validation))
                )
                if not inner_validation:
                    raise BaselineError(
                        f"{outer_fold_id}/{inner_fold_id}: empty inner validation "
                        "partition."
                    )
                x_train = feature_matrix.rows_for(inner_training)
                y_train = np.asarray(
                    [labels[item] for item in inner_training], dtype=np.float64
                )
                x_valid = feature_matrix.rows_for(inner_validation)
                y_valid = np.asarray(
                    [labels[item] for item in inner_validation], dtype=np.float64
                )
                single = _single_learner(candidate)
                single.fit(x_train, y_train)
                single_fold_errors.append(
                    float(np.mean(np.abs(single.predict(x_valid) - y_valid)))
                )
                ensemble = _ensemble_learner(candidate, n_jobs=n_jobs)
                ensemble.fit(x_train, y_train)
                ensemble_fold_errors.append(
                    float(np.mean(np.abs(ensemble.predict(x_valid) - y_valid)))
                )
            single_scores[candidate.candidate_id] = float(np.mean(single_fold_errors))
            ensemble_scores[candidate.candidate_id] = float(
                np.mean(ensemble_fold_errors)
            )

        single_id, single_score, single_tie = _select_candidate(scores=single_scores)
        ensemble_id, ensemble_score, ensemble_tie = _select_candidate(
            scores=ensemble_scores
        )
        selections.append(
            FoldSelection(
                outer_fold_id=outer_fold_id,
                single_candidate_id=single_id,
                ensemble_candidate_id=ensemble_id,
                single_inner_mae=single_score,
                ensemble_inner_mae=ensemble_score,
                single_tie=single_tie,
                ensemble_tie=ensemble_tie,
            )
        )

        # Refit on the complete outer-training set, then predict test once.
        final_single = _single_learner(_candidate_by_id(single_id))
        final_single.fit(training_matrix, training_labels)
        single_predictions = final_single.predict(test_matrix)

        final_ensemble = _ensemble_learner(_candidate_by_id(ensemble_id), n_jobs=n_jobs)
        final_ensemble.fit(training_matrix, training_labels)
        ensemble_predictions = final_ensemble.predict(test_matrix)

        for baseline_id, values, candidate_id in (
            ("ligand_only_single_learner", single_predictions, single_id),
            ("ligand_only_ensemble_learning", ensemble_predictions, ensemble_id),
        ):
            for compound_id, value in zip(test_ids, values, strict=True):
                collected[baseline_id].append(
                    BaselinePrediction(
                        compound_id=compound_id,
                        value=float(value),
                        outer_fold_id=outer_fold_id,
                        component_id=component_of[compound_id],
                        detail=candidate_id,
                    )
                )

    run = BaselineRun(
        baselines=(
            "target_mean_control",
            "chemical_similarity_knn",
            "ligand_only_single_learner",
            "ligand_only_ensemble_learning",
        ),
        compound_ids=tuple(sorted(compound_ids)),
        predictions={
            baseline_id: tuple(sorted(items, key=lambda entry: entry.compound_id))
            for baseline_id, items in collected.items()
        },
        selections=tuple(selections),
    )
    return run


def bootstrap_paired_mae_difference(
    *,
    compound_ids: tuple[str, ...],
    truth: dict[str, float],
    predictions_a: dict[str, float],
    predictions_b: dict[str, float],
    component_of: dict[str, str],
    baseline_a: str,
    baseline_b: str,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> GroupedDifferenceEstimate:
    """Resample indivisible components to describe a paired MAE difference."""
    if isinstance(resamples, bool) or not is_of_type(resamples, int) or resamples <= 0:
        raise ValueError("resamples must be a positive integer.")
    universe = set(compound_ids)
    if set(predictions_a) != universe or set(predictions_b) != universe:
        raise ValueError("both prediction sets must cover the compound universe.")
    if set(component_of) != universe:
        raise ValueError("component_of must cover the compound universe.")

    members: dict[str, list[str]] = {}
    for compound_id in compound_ids:
        members.setdefault(component_of[compound_id], []).append(compound_id)
    component_ids = tuple(sorted(members))

    absolute_error_a = {
        item: abs(predictions_a[item] - truth[item]) for item in compound_ids
    }
    absolute_error_b = {
        item: abs(predictions_b[item] - truth[item]) for item in compound_ids
    }
    observed = float(
        np.mean([absolute_error_a[item] for item in compound_ids])
    ) - float(np.mean([absolute_error_b[item] for item in compound_ids]))

    generator = np.random.default_rng(seed)
    draws = np.empty((resamples,), dtype=np.float64)
    for index in range(resamples):
        chosen = generator.integers(0, len(component_ids), size=len(component_ids))
        sampled: list[str] = []
        for position in chosen:
            sampled.extend(members[component_ids[int(position)]])
        errors_a = np.array([absolute_error_a[item] for item in sampled])
        errors_b = np.array([absolute_error_b[item] for item in sampled])
        draws[index] = float(np.mean(errors_a) - np.mean(errors_b))

    lower, upper = np.percentile(draws, [2.5, 97.5])
    return GroupedDifferenceEstimate(
        baseline_a=baseline_a,
        baseline_b=baseline_b,
        observed_difference=observed,
        bootstrap_mean=float(np.mean(draws)),
        lower_quantile=float(lower),
        upper_quantile=float(upper),
        resamples=resamples,
        seed=seed,
        components=len(component_ids),
        quantile_levels=(2.5, 97.5),
    )


def alignment_signature(
    *,
    compound_ids: tuple[str, ...],
    predictions: dict[str, tuple[float, ...]],
) -> str:
    """Return a digest binding compound order to prediction order."""
    lines: list[str] = []
    for index, compound_id in enumerate(compound_ids):
        values = "\t".join(
            f"{predictions[baseline_id][index]:.12f}"
            for baseline_id in sorted(predictions)
        )
        lines.append(f"{compound_id}\t{values}")
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()
