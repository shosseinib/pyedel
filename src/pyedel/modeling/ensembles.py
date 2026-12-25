"""Leakage-resistant out-of-fold and ensemble-regression machinery."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.features.representations import FeatureCoordinate as FeatureCoordinate
from pyedel.modeling._validation import is_of_type
from pyedel.modeling.contracts import (
    FoldPlan,
    PredictionVector,
    RegressionTarget,
    Regressor,
    RegressorFactory,
)
from pyedel.modeling.matrices import ModelingMatrix, align_regression_target


__all__ = [
    "CandidateMatrix",
    "FittedAveragingRegressor",
    "FittedStackingRegressor",
    "FittedSuperLearner",
    "LearnerCandidate",
    "OutOfFoldPredictionMatrix",
    "build_oof_predictions",
    "fit_averaging_regressor",
    "fit_stacking_regressor",
    "fit_super_learner",
]


_CANDIDATE_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_MAX_SEED = 2**32 - 1


def _validate_candidate_id(candidate_id: str) -> str:
    """Validate one stable candidate identifier."""
    if (
        not is_of_type(candidate_id, str)
        or _CANDIDATE_ID_PATTERN.fullmatch(candidate_id) is None
    ):
        raise ValueError(
            "candidate_id must use lowercase letters, digits, and underscores "
            "and must start with a letter."
        )
    return candidate_id


def _derived_seed(seed: int, candidate_index: int, fold_index: int) -> int:
    """Derive deterministic estimator seeds without process-randomized hashing."""
    if isinstance(seed, bool) or not is_of_type(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    return (seed + 100_003 * candidate_index + 1_009 * fold_index) % _MAX_SEED


def _readonly_float_matrix(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an owned read-only float64 matrix."""
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    array.setflags(write=False)
    return array


def _compound_index(compounds: tuple[CompoundIdentity, ...]) -> dict[str, int]:
    """Map stable compound IDs to row indices."""
    return {compound.compound_id: index for index, compound in enumerate(compounds)}


def _row_indices(
    row_by_compound: dict[str, int],
    compounds: tuple[CompoundIdentity, ...],
) -> NDArray[np.int64]:
    """Resolve ordered compound identities to matrix row indices."""
    missing = tuple(
        filter(
            lambda compound: compound.compound_id not in row_by_compound,
            compounds,
        )
    )
    if missing:
        raise ValueError(
            "Fold references compounds absent from the modeling matrix: "
            + ", ".join(map(lambda item: item.compound_id, missing))
        )
    return np.asarray(
        tuple(map(lambda compound: row_by_compound[compound.compound_id], compounds)),
        dtype=np.int64,
    )


def _validate_exact_oof_coverage(
    compounds: tuple[CompoundIdentity, ...],
    fold_plan: FoldPlan,
) -> None:
    """Require every modeled compound to be validation data exactly once."""
    modeled_ids = set(map(lambda compound: compound.compound_id, compounds))
    validation_ids = {
        compound.compound_id
        for fold in fold_plan.folds
        for compound in fold.validation_compounds
    }
    if modeled_ids != validation_ids:
        missing = tuple(sorted(modeled_ids - validation_ids))
        extra = tuple(sorted(validation_ids - modeled_ids))
        raise ValueError(
            "FoldPlan must cover every modeled compound exactly once as validation; "
            f"missing={missing}, extra={extra}."
        )


def _validate_candidate_compounds(
    candidates: tuple[LearnerCandidate, ...],
) -> tuple[CompoundIdentity, ...]:
    """Require every candidate view to reference the same compound set."""
    reference = candidates[0].matrix.compounds
    reference_ids = set(map(lambda compound: compound.compound_id, reference))
    for candidate in candidates[1:]:
        candidate_ids = set(
            map(lambda compound: compound.compound_id, candidate.matrix.compounds)
        )
        if candidate_ids != reference_ids:
            raise ValueError(
                "Every learner candidate must reference the same compound set."
            )
    return reference


def _prediction_inputs_by_id(
    inputs: tuple[CandidateMatrix, ...],
) -> dict[str, ModelingMatrix]:
    """Validate candidate prediction inputs and map them by candidate identity."""
    if not is_of_type(inputs, tuple) or not inputs:
        raise ValueError("inputs must be a non-empty tuple.")
    if not all(map(lambda item: is_of_type(item, CandidateMatrix), inputs)):
        raise ValueError("Every inputs item must be a CandidateMatrix.")
    candidate_ids = tuple(map(lambda item: item.candidate_id, inputs))
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("inputs must not contain duplicate candidate IDs.")
    return {item.candidate_id: item.matrix for item in inputs}


@dataclass(frozen=True, slots=True, kw_only=True)
class LearnerCandidate:
    """One algorithm/view pair participating in an ensemble experiment."""

    candidate_id: str
    matrix: ModelingMatrix
    factory: RegressorFactory

    def __post_init__(self) -> None:
        _validate_candidate_id(self.candidate_id)
        if not is_of_type(self.matrix, ModelingMatrix):
            raise ValueError("matrix must be a ModelingMatrix.")
        if not hasattr(self.factory, "create") or not hasattr(
            self.factory, "learner_id"
        ):
            raise ValueError("factory must satisfy the RegressorFactory contract.")


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateMatrix:
    """Prediction-time matrix paired with its fitted candidate identity."""

    candidate_id: str
    matrix: ModelingMatrix

    def __post_init__(self) -> None:
        _validate_candidate_id(self.candidate_id)
        if not is_of_type(self.matrix, ModelingMatrix):
            raise ValueError("matrix must be a ModelingMatrix.")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class OutOfFoldPredictionMatrix:
    """Cross-fitted prediction matrix with one row per compound."""

    compounds: tuple[CompoundIdentity, ...]
    candidate_ids: tuple[str, ...]
    values: NDArray[np.float64]
    fold_plan_id: str

    def __post_init__(self) -> None:
        """Validate OOF identity, shape, and finite prediction invariants."""
        if not self.compounds or not self.candidate_ids:
            raise ValueError("compounds and candidate_ids must not be empty.")
        if len(set(self.candidate_ids)) != len(self.candidate_ids):
            raise ValueError("candidate_ids must be unique.")
        tuple(map(_validate_candidate_id, self.candidate_ids))
        array = _readonly_float_matrix(self.values)
        if array.ndim != 2:
            raise ValueError("values must be a two-dimensional matrix.")
        if array.shape != (len(self.compounds), len(self.candidate_ids)):
            raise ValueError("values shape must match compounds and candidate_ids.")
        if not np.isfinite(array).all():
            raise ValueError("OOF predictions must contain only finite numbers.")
        object.__setattr__(self, "values", array)


@dataclass(frozen=True, slots=True)
class _FittedCandidate:
    """One fully refit candidate and its required feature-coordinate signature."""

    candidate_id: str
    learner_id: str
    coordinate_ids: tuple[str, ...]
    estimator: Regressor = field(compare=False, repr=False)


def _fit_candidates_full(
    candidates: tuple[LearnerCandidate, ...],
    target: RegressionTarget,
    *,
    seed: int,
) -> tuple[_FittedCandidate, ...]:
    """Refit every candidate on all supplied training compounds."""

    def fit_one(index_candidate: tuple[int, LearnerCandidate]) -> _FittedCandidate:
        index, candidate = index_candidate
        aligned = align_regression_target(candidate.matrix, target)
        estimator = candidate.factory.create(
            seed=_derived_seed(seed, index, len(candidates))
        )
        estimator.fit(aligned.x, aligned.y)
        return _FittedCandidate(
            candidate_id=candidate.candidate_id,
            learner_id=candidate.factory.learner_id,
            coordinate_ids=candidate.matrix.coordinate_ids,
            estimator=estimator,
        )

    return tuple(map(fit_one, enumerate(candidates)))


def _predict_candidates(
    fitted: tuple[_FittedCandidate, ...],
    inputs: tuple[CandidateMatrix, ...],
) -> tuple[tuple[CompoundIdentity, ...], NDArray[np.float64]]:
    """Predict each fitted candidate after identity and coordinate validation."""
    by_id = _prediction_inputs_by_id(inputs)
    fitted_ids = tuple(map(lambda item: item.candidate_id, fitted))
    if set(by_id) != set(fitted_ids):
        raise ValueError("Prediction inputs must match fitted candidate IDs exactly.")

    reference_compounds = by_id[fitted_ids[0]].compounds
    reference_ids = tuple(
        map(lambda compound: compound.compound_id, reference_compounds)
    )

    columns: list[NDArray[np.float64]] = []
    for fitted_candidate in fitted:
        matrix = by_id[fitted_candidate.candidate_id]
        matrix_ids = tuple(map(lambda compound: compound.compound_id, matrix.compounds))
        if matrix_ids != reference_ids:
            raise ValueError(
                "Prediction matrices must use identical compound identity and order."
            )
        if matrix.coordinate_ids != fitted_candidate.coordinate_ids:
            raise ValueError(
                "Candidate "
                f"{fitted_candidate.candidate_id} coordinate signature changed."
            )
        prediction = np.asarray(
            fitted_candidate.estimator.predict(matrix.values),
            dtype=np.float64,
        )
        if prediction.shape != (len(reference_compounds),):
            raise ValueError("Estimator prediction length does not match compounds.")
        if not np.isfinite(prediction).all():
            raise ValueError("Estimator predictions must be finite.")
        columns.append(prediction)

    return reference_compounds, np.column_stack(columns)


def build_oof_predictions(
    candidates: tuple[LearnerCandidate, ...],
    target: RegressionTarget,
    fold_plan: FoldPlan,
    *,
    seed: int,
) -> OutOfFoldPredictionMatrix:
    """Generate cross-fitted predictions for the supplied fold plan.

    Parameters
    ----------
    candidates : tuple of LearnerCandidate
        Non-empty tuple of unique candidate IDs, matrices and estimator
        factories, covering the same compound set.
    target : RegressionTarget
        Regression labels for the supplied compound universe, aligned by identity.
    fold_plan : FoldPlan
        Plan with exact one-time validation coverage of the candidate compounds.
    seed : int
        Master seed from which candidate- and fold-specific seeds are derived.

    Returns
    -------
    OutOfFoldPredictionMatrix
        Finite predictions in reference compound and candidate order, with the
        fold plan identity.

    Raises
    ------
    ValueError
        If candidate identity, alignment, coverage, or prediction shape or
        finiteness is invalid. Estimator failures propagate to the caller.

    Notes
    -----
    Each factory is called for each fold. The validation rows are predicted
    using a model fitted on that fold's training rows. The caller must keep
    learned transformations and candidate selection fold-local and must supply
    factories that return fresh estimators.
    """
    if not is_of_type(candidates, tuple) or not candidates:
        raise ValueError("candidates must be a non-empty tuple.")
    if not all(map(lambda item: is_of_type(item, LearnerCandidate), candidates)):
        raise ValueError("Every candidates item must be a LearnerCandidate.")

    candidate_ids = tuple(map(lambda item: item.candidate_id, candidates))
    if len(set(candidate_ids)) != len(candidate_ids):
        raise ValueError("candidates must not contain duplicate candidate IDs.")

    compounds = _validate_candidate_compounds(candidates)
    _validate_exact_oof_coverage(compounds, fold_plan)
    reference_row_by_compound = _compound_index(compounds)
    oof = np.full((len(compounds), len(candidates)), np.nan, dtype=np.float64)

    for candidate_index, candidate in enumerate(candidates):
        aligned = align_regression_target(candidate.matrix, target)
        candidate_row_by_compound = _compound_index(aligned.compounds)

        for fold_index, fold in enumerate(fold_plan.folds):
            train_indices = _row_indices(
                candidate_row_by_compound,
                fold.training_compounds,
            )
            validation_indices = _row_indices(
                candidate_row_by_compound,
                fold.validation_compounds,
            )
            output_indices = _row_indices(
                reference_row_by_compound,
                fold.validation_compounds,
            )
            estimator = candidate.factory.create(
                seed=_derived_seed(seed, candidate_index, fold_index)
            )
            estimator.fit(aligned.x[train_indices], aligned.y[train_indices])
            prediction = np.asarray(
                estimator.predict(aligned.x[validation_indices]),
                dtype=np.float64,
            )
            if prediction.shape != (len(validation_indices),):
                raise ValueError(
                    "Estimator validation prediction length does not match fold."
                )
            oof[output_indices, candidate_index] = prediction

    if not np.isfinite(oof).all():
        raise ValueError("FoldPlan did not produce complete finite OOF predictions.")

    return OutOfFoldPredictionMatrix(
        compounds=compounds,
        candidate_ids=candidate_ids,
        values=oof,
        fold_plan_id=fold_plan.plan_id,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class FittedAveragingRegressor:
    """Unweighted mean of fully fitted candidate regressors."""

    fitted_candidates: tuple[_FittedCandidate, ...]
    learner_id: str = "unweighted_average"

    def predict(self, inputs: tuple[CandidateMatrix, ...]) -> PredictionVector:
        """Average candidate predictions without learning combination weights."""
        compounds, predictions = _predict_candidates(self.fitted_candidates, inputs)
        values = tuple(map(float, np.mean(predictions, axis=1)))
        return PredictionVector(
            compounds=compounds,
            values=values,
            learner_id=self.learner_id,
        )


def fit_averaging_regressor(
    candidates: tuple[LearnerCandidate, ...],
    target: RegressionTarget,
    *,
    seed: int,
) -> FittedAveragingRegressor:
    """Fit candidate learners and retain a fixed unweighted averaging rule.

    Parameters
    ----------
    candidates : tuple of LearnerCandidate
        Non-empty tuple of candidate matrices and estimator factories with
        consistent training compound identities.
    target : RegressionTarget
        Labels for the training compounds, aligned by compound identity.
    seed : int
        Master seed for candidate fitting.

    Returns
    -------
    FittedAveragingRegressor
        Fitted base estimators combined by an unweighted arithmetic mean.

    Notes
    -----
    All supplied rows are used for fitting. Supply training-only inputs during
    external assessment. This operation does not learn weights or choose an
    architecture. Prediction inputs must match the fitted candidate identities
    and feature-coordinate signatures.
    """
    if not candidates:
        raise ValueError("candidates must not be empty.")
    _validate_candidate_compounds(candidates)
    return FittedAveragingRegressor(
        fitted_candidates=_fit_candidates_full(candidates, target, seed=seed)
    )


def _project_to_probability_simplex(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Project a vector onto the non-negative unit simplex."""
    if values.ndim != 1 or values.size == 0:
        raise ValueError("values must be a non-empty one-dimensional vector.")
    sorted_values = np.sort(values)[::-1]
    cumulative = np.cumsum(sorted_values)
    indices = np.arange(1, values.size + 1, dtype=np.float64)
    feasible = sorted_values - (cumulative - 1.0) / indices > 0
    if not feasible.any():
        return np.full(values.shape, 1.0 / values.size, dtype=np.float64)
    rho = int(np.flatnonzero(feasible)[-1])
    theta = (cumulative[rho] - 1.0) / float(rho + 1)
    return np.maximum(values - theta, 0.0)


def _fit_squared_error_convex_weights(
    predictions: NDArray[np.float64],
    targets: NDArray[np.float64],
    *,
    max_iterations: int = 20_000,
    tolerance: float = 1e-12,
) -> NDArray[np.float64]:
    """Fit simplex-constrained squared-error weights by projected gradient."""
    if predictions.ndim != 2 or targets.ndim != 1:
        raise ValueError("predictions must be 2D and targets must be 1D.")
    if predictions.shape[0] != targets.shape[0]:
        raise ValueError("predictions and targets must have the same row count.")
    if predictions.shape[1] == 0:
        raise ValueError("predictions must include at least one candidate column.")

    weights = np.full(
        predictions.shape[1],
        1.0 / predictions.shape[1],
        dtype=np.float64,
    )
    spectral_norm = float(np.linalg.norm(predictions, ord=2))
    if spectral_norm == 0.0:
        return weights
    step = 1.0 / (2.0 * spectral_norm * spectral_norm)

    for _ in range(max_iterations):
        residual = predictions @ weights - targets
        gradient = 2.0 * predictions.T @ residual
        updated = _project_to_probability_simplex(weights - step * gradient)
        if float(np.linalg.norm(updated - weights, ord=2)) <= tolerance:
            return updated
        weights = updated

    return weights


@dataclass(frozen=True, slots=True, kw_only=True)
class FittedSuperLearner:
    """Squared-error Super Learner with OOF-fitted convex combination weights."""

    fitted_candidates: tuple[_FittedCandidate, ...]
    weights: tuple[float, ...]
    fold_plan_id: str
    learner_id: str = "super_learner_squared_error"

    def __post_init__(self) -> None:
        if len(self.fitted_candidates) != len(self.weights) or not self.weights:
            raise ValueError("weights must align one-to-one with fitted candidates.")
        if not all(
            map(lambda value: math.isfinite(value) and value >= 0.0, self.weights)
        ):
            raise ValueError("weights must be finite and non-negative.")
        if not math.isclose(sum(self.weights), 1.0, rel_tol=1e-9, abs_tol=1e-9):
            raise ValueError("weights must sum to one.")

    def predict(self, inputs: tuple[CandidateMatrix, ...]) -> PredictionVector:
        """Combine candidate predictions with training-only OOF-learned weights."""
        compounds, predictions = _predict_candidates(self.fitted_candidates, inputs)
        weight_array = np.asarray(self.weights, dtype=np.float64)
        values = tuple(map(float, predictions @ weight_array))
        return PredictionVector(
            compounds=compounds,
            values=values,
            learner_id=self.learner_id,
        )


def fit_super_learner(
    candidates: tuple[LearnerCandidate, ...],
    target: RegressionTarget,
    fold_plan: FoldPlan,
    *,
    seed: int,
) -> FittedSuperLearner:
    """Fit squared-error convex weights from OOF predictions, then refit bases.

    Parameters
    ----------
    candidates : tuple of LearnerCandidate
        Candidate training matrices and fresh-estimator factories.
    target : RegressionTarget
        Labels aligned to the candidate training compound universe.
    fold_plan : FoldPlan
        Inner cross-validation plan with exact out-of-fold coverage.
    seed : int
        Master seed for cross-fitting and full training refits.

    Returns
    -------
    FittedSuperLearner
        Fully refit base estimators, non-negative weights summing to one, and
        the plan identity used to learn the weights.

    Notes
    -----
    Weights are learned from out-of-fold predictions on the supplied training
    universe. Independent assessment requires an outer held-out partition.
    No universal advantage over other combination rules is implied.
    """
    oof = build_oof_predictions(candidates, target, fold_plan, seed=seed)
    reference_matrix = candidates[0].matrix
    aligned = align_regression_target(reference_matrix, target)
    weights = _fit_squared_error_convex_weights(oof.values, aligned.y)
    return FittedSuperLearner(
        fitted_candidates=_fit_candidates_full(candidates, target, seed=seed),
        weights=tuple(map(float, weights)),
        fold_plan_id=fold_plan.plan_id,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class FittedStackingRegressor:
    """OOF-trained stacking regressor with fully refit base candidates."""

    fitted_candidates: tuple[_FittedCandidate, ...]
    meta_estimator: Regressor = field(compare=False, repr=False)
    fold_plan_id: str
    learner_id: str = "stacking"

    def predict(self, inputs: tuple[CandidateMatrix, ...]) -> PredictionVector:
        """Predict bases, then apply the meta-regressor to their predictions."""
        compounds, base_predictions = _predict_candidates(
            self.fitted_candidates,
            inputs,
        )
        prediction = np.asarray(
            self.meta_estimator.predict(base_predictions),
            dtype=np.float64,
        )
        if prediction.shape != (len(compounds),) or not np.isfinite(prediction).all():
            raise ValueError(
                "Meta-estimator predictions must be finite and row-aligned."
            )
        return PredictionVector(
            compounds=compounds,
            values=tuple(map(float, prediction)),
            learner_id=self.learner_id,
        )


def fit_stacking_regressor(
    candidates: tuple[LearnerCandidate, ...],
    target: RegressionTarget,
    fold_plan: FoldPlan,
    meta_factory: RegressorFactory,
    *,
    seed: int,
) -> FittedStackingRegressor:
    """Fit a meta-regressor only on out-of-fold base predictions.

    Parameters
    ----------
    candidates : tuple of LearnerCandidate
        Base candidate training matrices and fresh-estimator factories.
    target : RegressionTarget
        Labels for the candidate training universe.
    fold_plan : FoldPlan
        Inner cross-validation plan with exact out-of-fold coverage.
    meta_factory : RegressorFactory
        Factory creating the meta-regressor fitted to the cross-fitted predictions.
    seed : int
        Master seed for base and meta-estimator construction.

    Returns
    -------
    FittedStackingRegressor
        Meta-estimator, fully refit base estimators, and inner plan identity.

    Notes
    -----
    The base estimators are refit on all supplied training rows after the
    meta-estimator is fitted. The operation does not tune the candidate set or
    perform independent assessment. Supply fold-local inputs and fresh factories.
    """
    oof = build_oof_predictions(candidates, target, fold_plan, seed=seed)
    aligned = align_regression_target(candidates[0].matrix, target)
    meta_estimator = meta_factory.create(
        seed=_derived_seed(seed, len(candidates), len(fold_plan.folds))
    )
    meta_estimator.fit(oof.values, aligned.y)
    return FittedStackingRegressor(
        fitted_candidates=_fit_candidates_full(candidates, target, seed=seed),
        meta_estimator=meta_estimator,
        fold_plan_id=fold_plan.plan_id,
    )
