"""Unit tests for OOF, averaging, stacking, and Super Learner machinery."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.features.representations import (
    FOUNDATION8_V1,
    FlattenedFeatureVector,
    LigandFeatureCoordinate,
)
from pyedel.modeling.contracts import Fold, FoldPlan, RegressionTarget
from pyedel.modeling.ensembles import (
    CandidateMatrix,
    LearnerCandidate,
    OutOfFoldPredictionMatrix,
    build_oof_predictions,
    fit_averaging_regressor,
    fit_stacking_regressor,
    fit_super_learner,
)
from pyedel.modeling.matrices import ModelingMatrix, materialize_modeling_matrix
from pyedel.modeling.sklearn_estimators import (
    DecisionTreeRegressorFactory,
    RandomForestRegressorFactory,
)
from tools.testing import approx


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _coordinates() -> tuple[LigandFeatureCoordinate, ...]:
    return (
        LigandFeatureCoordinate(
            schema_id=FOUNDATION8_V1.schema_id,
            term=FOUNDATION8_V1.terms[0],
        ),
    )


def _matrix(
    *,
    scale: float = 1.0,
    reverse_rows: bool = False,
) -> ModelingMatrix:
    serials = tuple(range(1, 7))
    if reverse_rows:
        serials = tuple(reversed(serials))
    vectors = tuple(
        FlattenedFeatureVector(
            compound=_compound(serial),
            coordinates=_coordinates(),
            values=(float(serial) * scale,),
        )
        for serial in serials
    )
    return materialize_modeling_matrix(vectors)


def _target() -> RegressionTarget:
    return RegressionTarget(
        target_id="experimental_affinity",
        compounds=tuple(_compound(serial) for serial in reversed(range(1, 7))),
        values=tuple(float(serial) for serial in reversed(range(1, 7))),
        unit="fixture",
        description="Identity-alignment fixture target.",
    )


def _fold_plan() -> FoldPlan:
    compounds = tuple(_compound(serial) for serial in range(1, 7))
    return FoldPlan(
        plan_id="three_fold_fixture",
        folds=(
            Fold(
                fold_id="fold_one",
                training_compounds=compounds[2:],
                validation_compounds=compounds[:2],
            ),
            Fold(
                fold_id="fold_two",
                training_compounds=compounds[:2] + compounds[4:],
                validation_compounds=compounds[2:4],
            ),
            Fold(
                fold_id="fold_three",
                training_compounds=compounds[:4],
                validation_compounds=compounds[4:],
            ),
        ),
    )


@dataclass
class _SpyRegressor:
    fits: list[tuple[float, ...]]

    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> _SpyRegressor:
        self.fits.append(tuple(map(float, x[:, 0])))
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(x[:, 0], dtype=np.float64)


@dataclass
class _SpyFactory:
    created: list[_SpyRegressor] = field(default_factory=list[_SpyRegressor])

    @property
    def learner_id(self) -> str:
        return "spy_regressor"

    def create(self, *, seed: int) -> _SpyRegressor:
        estimator = _SpyRegressor(fits=[])
        self.created.append(estimator)
        return estimator


@dataclass
class _IdentityRegressor:
    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> _IdentityRegressor:
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.asarray(x[:, 0], dtype=np.float64)


@dataclass(frozen=True)
class _IdentityFactory:
    @property
    def learner_id(self) -> str:
        return "identity_regressor"

    def create(self, *, seed: int) -> _IdentityRegressor:
        return _IdentityRegressor()


@dataclass
class _ZeroRegressor:
    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> _ZeroRegressor:
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return cast(NDArray[np.float64], np.zeros(x.shape[0], dtype=np.float64))


@dataclass(frozen=True)
class _ZeroFactory:
    @property
    def learner_id(self) -> str:
        return "zero_regressor"

    def create(self, *, seed: int) -> _ZeroRegressor:
        return _ZeroRegressor()


@dataclass
class _RecordingMetaRegressor:
    fit_x: list[NDArray[np.float64]]

    def fit(
        self,
        x: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> _RecordingMetaRegressor:
        self.fit_x.append(np.array(x, dtype=np.float64, copy=True))
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.mean(x, axis=1)


@dataclass
class _RecordingMetaFactory:
    created: list[_RecordingMetaRegressor] = field(
        default_factory=list[_RecordingMetaRegressor]
    )

    @property
    def learner_id(self) -> str:
        return "recording_meta"

    def create(self, *, seed: int) -> _RecordingMetaRegressor:
        estimator = _RecordingMetaRegressor(fit_x=[])
        self.created.append(estimator)
        return estimator


def test_oof_never_fits_validation_rows_and_creates_fresh_estimators() -> None:
    matrix = _matrix()
    factory = _SpyFactory()
    candidate = LearnerCandidate(
        candidate_id="spy_candidate",
        matrix=matrix,
        factory=factory,
    )

    oof = build_oof_predictions(
        (candidate,),
        _target(),
        _fold_plan(),
        seed=11,
    )

    assert oof.values[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert len(factory.created) == 3
    validation_rows = ({1.0, 2.0}, {3.0, 4.0}, {5.0, 6.0})
    for estimator, held_out in zip(factory.created, validation_rows, strict=True):
        assert set(estimator.fits[0]).isdisjoint(held_out)


def test_oof_supports_distinct_feature_views_for_receptor_experts() -> None:
    first = LearnerCandidate(
        candidate_id="receptor_one_expert",
        matrix=_matrix(scale=1.0),
        factory=_IdentityFactory(),
    )
    second = LearnerCandidate(
        candidate_id="receptor_two_expert",
        matrix=_matrix(scale=2.0, reverse_rows=True),
        factory=_IdentityFactory(),
    )

    oof = build_oof_predictions((first, second), _target(), _fold_plan(), seed=3)

    assert oof.candidate_ids == ("receptor_one_expert", "receptor_two_expert")
    assert oof.values[:, 0].tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    assert oof.values[:, 1].tolist() == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]


def test_oof_requires_exact_validation_coverage() -> None:
    matrix = _matrix()
    candidate = LearnerCandidate(
        candidate_id="identity_candidate",
        matrix=matrix,
        factory=_IdentityFactory(),
    )
    incomplete = FoldPlan(
        plan_id="incomplete_plan",
        folds=(
            Fold(
                fold_id="fold_one",
                training_compounds=tuple(_compound(serial) for serial in range(3, 7)),
                validation_compounds=(_compound(1), _compound(2)),
            ),
        ),
    )

    with pytest.raises(ValueError, match="cover every modeled compound"):
        build_oof_predictions((candidate,), _target(), incomplete, seed=1)


def test_unweighted_average_is_fixed_not_learned() -> None:
    matrix = _matrix()
    candidates = (
        LearnerCandidate(
            candidate_id="identity_candidate",
            matrix=matrix,
            factory=_IdentityFactory(),
        ),
        LearnerCandidate(
            candidate_id="zero_candidate",
            matrix=matrix,
            factory=_ZeroFactory(),
        ),
    )
    fitted = fit_averaging_regressor(candidates, _target(), seed=7)
    inputs = tuple(
        CandidateMatrix(candidate_id=item.candidate_id, matrix=matrix)
        for item in candidates
    )

    prediction = fitted.predict(inputs)

    assert prediction.learner_id == "unweighted_average"
    assert prediction.values == (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)


def test_super_learner_learns_convex_weights_only_from_oof_predictions() -> None:
    matrix = _matrix()
    candidates = (
        LearnerCandidate(
            candidate_id="identity_candidate",
            matrix=matrix,
            factory=_IdentityFactory(),
        ),
        LearnerCandidate(
            candidate_id="zero_candidate",
            matrix=matrix,
            factory=_ZeroFactory(),
        ),
    )

    fitted = fit_super_learner(
        candidates,
        _target(),
        _fold_plan(),
        seed=9,
    )

    assert fitted.fold_plan_id == "three_fold_fixture"
    assert sum(fitted.weights) == approx(1.0)
    assert all(weight >= 0.0 for weight in fitted.weights)
    assert fitted.weights[0] > 0.99


def test_stacking_uses_common_candidate_interface_and_predicts() -> None:
    matrix = _matrix()
    candidates = (
        LearnerCandidate(
            candidate_id="tree_candidate",
            matrix=matrix,
            factory=DecisionTreeRegressorFactory(max_depth=2),
        ),
        LearnerCandidate(
            candidate_id="forest_candidate",
            matrix=matrix,
            factory=RandomForestRegressorFactory(
                n_estimators=8,
                max_depth=2,
                n_jobs=1,
            ),
        ),
    )
    fitted = fit_stacking_regressor(
        candidates,
        _target(),
        _fold_plan(),
        DecisionTreeRegressorFactory(max_depth=2),
        seed=13,
    )
    inputs = tuple(
        CandidateMatrix(candidate_id=item.candidate_id, matrix=item.matrix)
        for item in candidates
    )

    prediction = fitted.predict(inputs)

    assert prediction.learner_id == "stacking"
    assert len(prediction.values) == 6
    assert all(np.isfinite(prediction.values))


def test_stacking_meta_learner_fits_the_oof_matrix() -> None:
    matrix = _matrix()
    candidates = (
        LearnerCandidate(
            candidate_id="identity_candidate",
            matrix=matrix,
            factory=_IdentityFactory(),
        ),
        LearnerCandidate(
            candidate_id="zero_candidate",
            matrix=matrix,
            factory=_ZeroFactory(),
        ),
    )
    meta_factory = _RecordingMetaFactory()
    expected_oof = build_oof_predictions(
        candidates,
        _target(),
        _fold_plan(),
        seed=17,
    )

    fit_stacking_regressor(
        candidates,
        _target(),
        _fold_plan(),
        meta_factory,
        seed=17,
    )

    assert len(meta_factory.created) == 1
    assert len(meta_factory.created[0].fit_x) == 1
    assert np.array_equal(meta_factory.created[0].fit_x[0], expected_oof.values)


def test_fitted_ensemble_rejects_coordinate_signature_change() -> None:
    matrix = _matrix()
    candidate = LearnerCandidate(
        candidate_id="identity_candidate",
        matrix=matrix,
        factory=_IdentityFactory(),
    )
    fitted = fit_averaging_regressor((candidate,), _target(), seed=5)
    altered = ModelingMatrix(
        compounds=matrix.compounds,
        coordinates=(
            LigandFeatureCoordinate(
                schema_id=FOUNDATION8_V1.schema_id,
                term=FOUNDATION8_V1.terms[1],
            ),
        ),
        values=matrix.values,
    )

    with pytest.raises(ValueError, match="coordinate signature changed"):
        fitted.predict(
            (CandidateMatrix(candidate_id="identity_candidate", matrix=altered),)
        )


def test_oof_prediction_matrix_rejects_invalid_public_construction() -> None:
    compounds = (_compound(1), _compound(2))

    with pytest.raises(ValueError, match="candidate_ids must be unique"):
        OutOfFoldPredictionMatrix(
            compounds=compounds,
            candidate_ids=("candidate_one", "candidate_one"),
            values=np.asarray([[1.0, 2.0], [3.0, 4.0]]),
            fold_plan_id="fixture_plan",
        )

    with pytest.raises(ValueError, match="shape must match"):
        OutOfFoldPredictionMatrix(
            compounds=compounds,
            candidate_ids=("candidate_one", "candidate_two"),
            values=np.asarray([[1.0, 2.0]]),
            fold_plan_id="fixture_plan",
        )

    with pytest.raises(ValueError, match="finite"):
        OutOfFoldPredictionMatrix(
            compounds=compounds,
            candidate_ids=("candidate_one", "candidate_two"),
            values=np.asarray([[1.0, 2.0], [3.0, float("nan")]]),
            fold_plan_id="fixture_plan",
        )


def test_fitted_ensemble_rejects_candidate_and_compound_identity_drift() -> None:
    matrix = _matrix()
    candidates = (
        LearnerCandidate(
            candidate_id="identity_candidate",
            matrix=matrix,
            factory=_IdentityFactory(),
        ),
        LearnerCandidate(
            candidate_id="zero_candidate",
            matrix=matrix,
            factory=_ZeroFactory(),
        ),
    )
    fitted = fit_averaging_regressor(candidates, _target(), seed=5)

    with pytest.raises(ValueError, match="match fitted candidate IDs exactly"):
        fitted.predict(
            (CandidateMatrix(candidate_id="identity_candidate", matrix=matrix),)
        )

    with pytest.raises(ValueError, match="match fitted candidate IDs exactly"):
        fitted.predict(
            (
                CandidateMatrix(candidate_id="identity_candidate", matrix=matrix),
                CandidateMatrix(candidate_id="zero_candidate", matrix=matrix),
                CandidateMatrix(candidate_id="extra_candidate", matrix=matrix),
            )
        )

    reversed_matrix = _matrix(reverse_rows=True)
    with pytest.raises(ValueError, match="identical compound identity and order"):
        fitted.predict(
            (
                CandidateMatrix(candidate_id="identity_candidate", matrix=matrix),
                CandidateMatrix(
                    candidate_id="zero_candidate",
                    matrix=reversed_matrix,
                ),
            )
        )


def test_candidate_contracts_reject_invalid_identity_matrix_and_factory() -> None:
    matrix = _matrix()

    with pytest.raises(ValueError, match="candidate_id"):
        LearnerCandidate(
            candidate_id="Invalid Candidate",
            matrix=matrix,
            factory=_IdentityFactory(),
        )

    with pytest.raises(ValueError, match="matrix must be a ModelingMatrix"):
        LearnerCandidate(
            candidate_id="identity_candidate",
            matrix=object(),  # type: ignore[arg-type]
            factory=_IdentityFactory(),
        )

    with pytest.raises(ValueError, match="RegressorFactory contract"):
        LearnerCandidate(
            candidate_id="identity_candidate",
            matrix=matrix,
            factory=object(),  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="candidate_id"):
        CandidateMatrix(
            candidate_id="Invalid Candidate",
            matrix=matrix,
        )

    with pytest.raises(ValueError, match="matrix must be a ModelingMatrix"):
        CandidateMatrix(
            candidate_id="identity_candidate",
            matrix=object(),  # type: ignore[arg-type]
        )


def test_fitted_super_learner_rejects_invalid_weight_contracts() -> None:
    matrix = _matrix()
    candidates = (
        LearnerCandidate(
            candidate_id="identity_candidate",
            matrix=matrix,
            factory=_IdentityFactory(),
        ),
        LearnerCandidate(
            candidate_id="zero_candidate",
            matrix=matrix,
            factory=_ZeroFactory(),
        ),
    )
    fitted = fit_super_learner(
        candidates,
        _target(),
        _fold_plan(),
        seed=9,
    )

    with pytest.raises(ValueError, match="align one-to-one"):
        replace(fitted, weights=(1.0,))

    with pytest.raises(ValueError, match="finite and non-negative"):
        replace(fitted, weights=(1.1, -0.1))

    with pytest.raises(ValueError, match="finite and non-negative"):
        replace(fitted, weights=(float("nan"), 0.0))

    with pytest.raises(ValueError, match="sum to one"):
        replace(fitted, weights=(0.2, 0.2))
