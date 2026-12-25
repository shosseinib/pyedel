"""Regularized MAE stacking of aligned out-of-fold predictions."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

from pyedel.modeling.contracts import PredictionVector, RegressionTarget
from pyedel.modeling.ensembles import OutOfFoldPredictionMatrix

FloatArray = NDArray[np.float64]


class _SolverResult(Protocol):
    success: bool
    message: str
    x: FloatArray
    fun: float
    nit: int


class _Minimize(Protocol):
    def __call__(
        self,
        fun: Callable[[FloatArray], float],
        x0: FloatArray,
        *,
        jac: Callable[[FloatArray], FloatArray],
        method: str,
        bounds: object,
        constraints: Sequence[object],
        options: dict[str, float | int],
    ) -> _SolverResult: ...


class _LinearProgram(Protocol):
    def __call__(
        self,
        c: FloatArray,
        *,
        A_ub: FloatArray,
        b_ub: FloatArray,
        A_eq: FloatArray,
        b_eq: list[float],
        bounds: tuple[int, None],
        method: str,
        options: dict[str, float] | None = None,
    ) -> _SolverResult: ...


_optimize = import_module("scipy.optimize")
minimize = cast(_Minimize, _optimize.minimize)
linprog = cast(_LinearProgram, _optimize.linprog)
Bounds = cast(Callable[[float, float], object], _optimize.Bounds)
LinearConstraint = cast(
    Callable[[FloatArray, float, float | FloatArray], object],
    _optimize.LinearConstraint,
)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class SolverCertificate:
    weights: FloatArray
    objective: float
    lower_bound: float
    gap: float
    iterations: int


def _validate_matrix(x: FloatArray, y: FloatArray) -> None:
    _require(
        x.ndim == 2 and y.ndim == 1 and x.shape[0] == len(y) and min(x.shape) > 0,
        "shape",
    )
    _require(bool(np.isfinite(x).all() and np.isfinite(y).all()), "nonfinite")


def _static_objective(x: FloatArray, y: FloatArray, w: FloatArray, lam: float) -> float:
    return float(np.mean(abs(y - x @ w)) + lam * np.sum((w - 1 / len(w)) ** 2))


def _static_constraints(
    x: FloatArray, y: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    n, m = x.shape
    a = np.block([[x, -np.eye(n)], [-x, -np.eye(n)]])
    b = np.r_[y, -y]
    eq = np.r_[np.ones(m), np.zeros(n)][None, :]
    return a, b, eq


def _static_certificate(
    x: FloatArray, y: FloatArray, w: FloatArray, lam: float
) -> float:
    """Global lower bound from a tangent to the quadratic regularizer."""
    n, m = x.shape
    u = np.full(m, 1 / m)
    g = 2 * lam * (w - u)
    a, b, eq = _static_constraints(x, y)
    lp = linprog(
        np.r_[g, np.full(n, 1 / n)],
        A_ub=a,
        b_ub=b,
        A_eq=eq,
        b_eq=[1.0],
        bounds=(0, None),
        method="highs",
    )
    _require(bool(lp.success), f"_static_certificate LP failed: {lp.message}")
    return float(lp.fun + lam * np.sum((w - u) ** 2) - g @ w)


def _fit_static(x: FloatArray, y: FloatArray, lam: float) -> SolverCertificate:
    _validate_matrix(x, y)
    _require(bool(np.isfinite(lam) and lam > 0), "lambda")
    n, m = x.shape
    u = np.full(m, 1 / m)
    a, b, eq = _static_constraints(x, y)

    def loss(z: FloatArray) -> float:
        return float(z[m:].mean() + lam * np.sum((z[:m] - u) ** 2))

    def grad(z: FloatArray) -> FloatArray:
        return np.r_[2 * lam * (z[:m] - u), np.full(n, 1 / n)]

    opt = minimize(
        loss,
        np.r_[u, abs(x @ u - y)],
        jac=grad,
        method="SLSQP",
        bounds=Bounds(0, np.inf),
        constraints=[
            LinearConstraint(a, -np.inf, b),
            LinearConstraint(eq, 1.0, 1.0),
        ],
        options={"ftol": 1e-12, "maxiter": 1000},
    )
    _require(bool(opt.success), f"SLSQP failed: {opt.message}")
    _require(
        bool(
            np.isfinite(opt.x).all()
            and np.min(opt.x) >= -1e-10
            and abs(opt.x[:m].sum() - 1) <= 1e-10
            and np.max(a @ opt.x - b) <= 1e-9
        ),
        "infeasible solver result",
    )
    w = np.maximum(opt.x[:m], 0)
    w = w / w.sum()
    v = _static_objective(x, y, w, lam)
    lb = _static_certificate(x, y, w, lam)
    gap = v - lb
    _require(-1e-8 <= gap <= 1e-7, "optimality _static_certificate gap")
    w = np.frombuffer(w.tobytes(), dtype=np.float64)
    return SolverCertificate(w, v, lb, gap, int(opt.nit))


def _predict_static(x: FloatArray, w: FloatArray) -> FloatArray:
    _require(
        x.ndim == 2
        and w.ndim == 1
        and x.shape[1] == len(w)
        and bool(np.isfinite(x).all() and np.isfinite(w).all()),
        "prediction shape/nonfinite",
    )
    _require(bool(np.all(w >= 0) and abs(w.sum() - 1) <= 1e-10), "weights")
    return x @ w


TOL = 1e-10


def _gate_reference(raw: FloatArray) -> FloatArray:
    _require(
        raw.ndim == 1 and len(raw) > 0 and bool(np.isfinite(raw).all()),
        "_midrank _gate_reference",
    )
    out = np.sort(raw.astype(np.float64))
    out.setflags(write=False)
    return out


def _midrank(ref: FloatArray, raw: FloatArray) -> FloatArray:
    _require(
        ref.ndim == 1
        and len(ref) > 0
        and bool(np.isfinite(ref).all() and np.all(ref[:-1] <= ref[1:])),
        "invalid _gate_reference",
    )
    _require(raw.ndim == 1 and bool(np.isfinite(raw).all()), "invalid _midrank values")
    if ref[0] == ref[-1]:
        return np.full(len(raw), 0.5)
    return (np.searchsorted(ref, raw, "left") + np.searchsorted(ref, raw, "right")) / (
        2 * len(ref)
    )


def _gated_design(x: FloatArray, z: FloatArray) -> FloatArray:
    _require(
        x.ndim == 2 and min(x.shape) > 0 and z.shape == (len(x),), "_gated_design shape"
    )
    _require(
        bool(
            np.isfinite(x).all()
            and np.isfinite(z).all()
            and np.all((z >= 0) & (z <= 1))
        ),
        "_gated_design values",
    )
    return np.column_stack(((1 - z[:, None]) * x, z[:, None] * x))


def _gated_penalty(w: FloatArray, lam: float) -> tuple[float, FloatArray]:
    a, b = w.reshape(2, -1)
    c = (a + b) / 2 - 1 / len(a)
    d = b - a
    return float(lam * (c @ c + d @ d)), lam * np.r_[c - 2 * d, c + 2 * d]


def _validate_endpoints(w: FloatArray, m: int) -> None:
    _require(
        w.shape == (2 * m,)
        and bool(
            np.isfinite(w).all()
            and np.all(w >= 0)
            and np.all(abs(w.reshape(2, m).sum(1) - 1) <= TOL)
        ),
        "endpoint simplex",
    )


def _local_weights(w: FloatArray, z: FloatArray) -> FloatArray:
    _require(w.ndim == 1 and len(w) % 2 == 0 and len(w) > 0, "endpoint shape")
    _validate_endpoints(w, len(w) // 2)
    _require(
        z.ndim == 1 and bool(np.isfinite(z).all() and np.all((z >= 0) & (z <= 1))),
        "_midrank bounds",
    )
    a, b = w.reshape(2, -1)
    return (1 - z[:, None]) * a + z[:, None] * b


def _predict_gated(x: FloatArray, z: FloatArray, w: FloatArray) -> FloatArray:
    d = _gated_design(x, z)
    _validate_endpoints(w, x.shape[1])
    return d @ w


def _gated_constraints(
    d: FloatArray, y: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    n, k = d.shape
    m = k // 2
    a = np.block([[d, -np.eye(n)], [-d, -np.eye(n)]])
    eq = np.zeros((2, k + n))
    eq[0, :m] = 1
    eq[1, m:k] = 1
    return a, np.r_[y, -y], eq


def _gated_certificate(
    d: FloatArray, y: FloatArray, w: FloatArray, lam: float
) -> float:
    a, b, eq = _gated_constraints(d, y)
    p, g = _gated_penalty(w, lam)
    lp = linprog(
        np.r_[g, np.full(len(y), 1 / len(y))],
        A_ub=a,
        b_ub=b,
        A_eq=eq,
        b_eq=[1.0, 1.0],
        bounds=(0, None),
        method="highs",
        options={
            "dual_feasibility_tolerance": 1e-9,
            "primal_feasibility_tolerance": 1e-9,
        },
    )
    _require(bool(lp.success), f"LP _gated_certificate {lp.message}")
    return float(lp.fun + p - g @ w)


def _fit_gated(
    x: FloatArray, y: FloatArray, z: FloatArray, lam: float
) -> SolverCertificate:
    d = _gated_design(x, z)
    n, k = d.shape
    m = k // 2
    _require(
        y.shape == (n,) and bool(np.isfinite(y).all()) and np.isfinite(lam) and lam > 0,
        "_fit_gated input",
    )
    a, b, eq = _gated_constraints(d, y)
    u = np.full(k, 1 / m)

    def fun(v: FloatArray) -> float:
        return float(v[k:].mean() + _gated_penalty(v[:k], lam)[0])

    def grad(v: FloatArray) -> FloatArray:
        return np.r_[_gated_penalty(v[:k], lam)[1], np.full(n, 1 / n)]

    opt = minimize(
        fun,
        np.r_[u, abs(d @ u - y)],
        jac=grad,
        method="SLSQP",
        bounds=Bounds(0, np.inf),
        constraints=[
            LinearConstraint(a, -np.inf, b),
            LinearConstraint(eq, 1.0, 1.0),
        ],
        options={"ftol": 1e-14, "maxiter": 1000},
    )
    _require(bool(opt.success), f"SLSQP {opt.message}")
    _require(
        bool(
            np.isfinite(opt.x).all()
            and np.min(opt.x) >= -TOL
            and np.max(a @ opt.x - b) <= 1e-9
            and np.max(abs(eq @ opt.x - 1)) <= TOL
        ),
        "solver feasibility",
    )
    w = np.maximum(opt.x[:k], 0).reshape(2, m)
    w = (w / w.sum(1, keepdims=True)).ravel()
    _validate_endpoints(w, m)
    value = float(np.mean(abs(d @ w - y)) + _gated_penalty(w, lam)[0])
    lb = _gated_certificate(d, y, w, lam)
    gap = value - lb
    _require(-1e-8 <= gap <= 1e-7, f"global gap {gap}")
    w = np.frombuffer(w.tobytes(), dtype=np.float64)
    return SolverCertificate(w, value, lb, gap, int(opt.nit))


@dataclass(frozen=True, slots=True)
class EmpiricalMidrankTransform:
    """Training-only empirical rank transform for a scalar descriptor."""

    reference: tuple[float, ...]

    @classmethod
    def fit(cls, raw: tuple[float, ...]) -> "EmpiricalMidrankTransform":
        return cls(
            tuple(map(float, _gate_reference(np.asarray(raw, dtype=np.float64))))
        )

    def transform(self, raw: tuple[float, ...]) -> FloatArray:
        return _midrank(np.asarray(self.reference), np.asarray(raw, dtype=np.float64))


@dataclass(frozen=True, slots=True)
class FittedRegularizedMAEStacking:
    """Ordered learner weights and their training-only optimality receipt."""

    candidate_ids: tuple[str, ...]
    solution: SolverCertificate

    def predict(self, predictions: OutOfFoldPredictionMatrix) -> PredictionVector:
        _require(
            predictions.candidate_ids == self.candidate_ids, "candidate order mismatch"
        )
        values = _predict_static(predictions.values, self.solution.weights)
        return PredictionVector(
            compounds=predictions.compounds,
            values=tuple(map(float, values)),
            learner_id="regularized_mae_stacking",
        )


@dataclass(frozen=True, slots=True)
class FittedScalarGatedMAEStacking:
    """Two endpoint simplexes and their training-fitted scalar transform."""

    candidate_ids: tuple[str, ...]
    gate: EmpiricalMidrankTransform
    solution: SolverCertificate

    def weights_at(self, raw: tuple[float, ...]) -> FloatArray:
        """Return ordered weights at the supplied scalar values."""
        return _local_weights(self.solution.weights, self.gate.transform(raw))

    def predict(
        self, predictions: OutOfFoldPredictionMatrix, raw: RegressionTarget
    ) -> PredictionVector:
        _require(
            predictions.candidate_ids == self.candidate_ids, "candidate order mismatch"
        )
        _require(predictions.compounds == raw.compounds, "gate compound order mismatch")
        values = _predict_gated(
            predictions.values, self.gate.transform(raw.values), self.solution.weights
        )
        return PredictionVector(
            compounds=predictions.compounds,
            values=tuple(map(float, values)),
            learner_id="scalar_gated_mae_stacking",
        )


def fit_regularized_mae_stacking(
    predictions: OutOfFoldPredictionMatrix,
    target: RegressionTarget,
    *,
    regularization: float,
) -> FittedRegularizedMAEStacking:
    """Fit a static simplex on aligned training OOF predictions."""
    _require(
        predictions.compounds == target.compounds, "target compound order mismatch"
    )
    solution = _fit_static(
        predictions.values, np.asarray(target.values), regularization
    )
    return FittedRegularizedMAEStacking(predictions.candidate_ids, solution)


def fit_scalar_gated_mae_stacking(
    predictions: OutOfFoldPredictionMatrix,
    target: RegressionTarget,
    raw: RegressionTarget,
    *,
    regularization: float,
) -> FittedScalarGatedMAEStacking:
    """Fit a training-only midrank gate and two regularized MAE simplexes."""
    _require(
        predictions.compounds == target.compounds == raw.compounds,
        "compound order mismatch",
    )
    gate = EmpiricalMidrankTransform.fit(raw.values)
    solution = _fit_gated(
        np.asfortranarray(predictions.values),
        np.asarray(target.values),
        gate.transform(raw.values),
        regularization,
    )
    return FittedScalarGatedMAEStacking(predictions.candidate_ids, gate, solution)
