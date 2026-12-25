"""Component-level paired bootstrap for the signed uncertainty procedure.

The resampling unit is the leakage component, never the compound: all members
of a drawn component travel together, and one identical draw is reused for every
paired cell so a contrast is computed on matched resamples. The estimand is the
pooled compound-level MAE of each cell.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


__all__ = [
    "BootstrapInterval",
    "bagging_structural_gain",
    "component_bootstrap_mae",
    "matched_gain_intervals",
    "pooled_mae",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class BootstrapInterval:
    """Point estimate plus percentile interval for one or more cells."""

    estimate: float
    lower: float
    upper: float
    resamples: int
    seed: int
    n_components: int

    def __post_init__(self) -> None:
        for field_name in ("estimate", "lower", "upper"):
            value = getattr(self, field_name)
            if not np.isfinite(value):
                raise ValueError(f"{field_name} must be finite.")
        if self.lower > self.upper:
            raise ValueError("lower bound must not exceed the upper bound.")
        if self.resamples <= 0 or self.n_components <= 0:
            raise ValueError("resamples and n_components must be positive.")

    @property
    def covers_zero(self) -> bool:
        """Return whether the interval contains zero."""
        return self.lower <= 0.0 <= self.upper


def pooled_mae(prediction: NDArray[np.float64], truth: NDArray[np.float64]) -> float:
    """Return the mean absolute error of one aligned cell."""
    if prediction.shape != truth.shape:
        raise ValueError("prediction and truth must share a shape.")
    if prediction.size == 0:
        raise ValueError("pooled_mae requires at least one observation.")
    return float(np.mean(np.abs(prediction - truth)))


def component_bootstrap_mae(
    *,
    component_index: tuple[str, ...],
    truth: NDArray[np.float64],
    predictions: dict[str, NDArray[np.float64]],
    resamples: int,
    seed: int,
    quantiles: tuple[float, float] = (0.025, 0.975),
) -> tuple[BootstrapInterval, dict[str, BootstrapInterval]]:
    """Return bootstrap intervals for each cell and for every cell contrast.

    Parameters
    ----------
    component_index
        Component identifier per compound row, in the shared compound order.
    truth
        Curated target values in the same order.
    predictions
        One aligned prediction vector per cell; every vector must share the truth
        length. The first key is treated as the reference cell for pairwise
        contrasts, so pass the reference first.
    """
    if truth.ndim != 1 or not predictions:
        raise ValueError("truth must be one-dimensional with at least one cell.")
    n_rows = int(truth.shape[0])
    if len(component_index) != n_rows:
        raise ValueError("component_index must provide one entry per compound.")
    cells = tuple(predictions)
    for name, values in predictions.items():
        if values.shape != truth.shape:
            raise ValueError(f"prediction vector {name!r} does not match truth.")

    components = tuple(dict.fromkeys(component_index))
    rows_by_component: dict[str, list[int]] = {
        component: [] for component in components
    }
    for row, component in enumerate(component_index):
        rows_by_component[component].append(row)

    absolute_error = {
        name: np.abs(values - truth) for name, values in predictions.items()
    }
    reference = cells[0]
    generator = np.random.default_rng(seed)
    samples = {name: np.empty(resamples) for name in cells}
    contrast_samples = {name: np.empty(resamples) for name in cells[1:]}
    for replicate in range(resamples):
        draw = generator.integers(0, len(components), size=len(components))
        rows = np.concatenate(
            [np.asarray(rows_by_component[components[index]]) for index in draw]
        )
        totals = {
            name: float(np.sum(absolute_error[name][rows])) / rows.size
            for name in cells
        }
        for name in cells:
            samples[name][replicate] = totals[name]
        for name in cells[1:]:
            contrast_samples[name][replicate] = totals[name] - totals[reference]

    def _interval(values: NDArray[np.float64], estimate: float) -> BootstrapInterval:
        lower, upper = np.quantile(values, quantiles)
        return BootstrapInterval(
            estimate=float(estimate),
            lower=float(lower),
            upper=float(upper),
            resamples=resamples,
            seed=seed,
            n_components=len(components),
        )

    absolute = {
        name: _interval(
            samples[name],
            pooled_mae(predictions[name], truth),
        )
        for name in cells
    }
    for name in cells[1:]:
        point = absolute[name].estimate - absolute[reference].estimate
        absolute_marker = _interval(contrast_samples[name], point)
        absolute[f"{name}_minus_{reference}"] = absolute_marker
    return absolute[reference], absolute


def bagging_structural_gain(
    *,
    component_index: tuple[str, ...],
    truth: NDArray[np.float64],
    ligand_predictions: NDArray[np.float64],
    structural_predictions: NDArray[np.float64],
    resamples: int,
    seed: int,
) -> BootstrapInterval:
    """Return the confirmatory improvement-positive MAE(B) minus MAE(D).

    Cell B uses ligand-only Bagging; cell D uses ligand plus structure.
    Pairing uses identical component resamples, so positive means that the
    structural representation reduced pooled out-of-fold MAE.
    """
    _, intervals = component_bootstrap_mae(
        component_index=component_index,
        truth=truth,
        predictions={"D": structural_predictions, "B": ligand_predictions},
        resamples=resamples,
        seed=seed,
    )
    return intervals["B_minus_D"]


def matched_gain_intervals(
    *,
    component_index: tuple[str, ...],
    truth: NDArray[np.float64],
    predictions: tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
    ],
    resamples: int,
    seed: int,
) -> dict[str, BootstrapInterval]:
    """Bootstrap all five improvement-positive A/B/C/D contrasts, using shared draws.

    The estimand is compound-weighted MAE. Components, not individual rows, are
    resampled. Intervals condition on the supplied out-of-fold predictions.
    """
    if (
        truth.ndim != 1
        or not truth.size
        or len(component_index) != truth.size
        or not all(component_index)
        or resamples <= 0
        or len(predictions) != 4
        or not np.isfinite(truth).all()
    ):
        raise ValueError("invalid matched bootstrap inputs.")
    if any(p.shape != truth.shape or not np.isfinite(p).all() for p in predictions):
        raise ValueError("predictions must be finite and aligned.")
    names = (
        "structural_gain_single",
        "structural_gain_ensemble",
        "ensemble_gain_ligand",
        "ensemble_gain_structure",
        "interaction",
    )
    # Each row gives the coefficients of a contrast in the four cell MAEs.
    weights = np.asarray(
        ((1, 0, -1, 0), (0, 1, 0, -1), (1, -1, 0, 0), (0, 0, 1, -1), (-1, 1, 1, -1)),
        dtype=np.float64,
    )
    errors = np.column_stack(tuple(np.abs(p - truth) for p in predictions))
    # Preserve the existing bootstrap's first-occurrence component order and RNG.
    components = tuple(dict.fromkeys(component_index))
    lookup = {name: index for index, name in enumerate(components)}
    indices = np.asarray([lookup[name] for name in component_index], dtype=np.intp)
    counts = np.bincount(indices, minlength=len(components))
    sums = np.zeros((len(components), 4), dtype=np.float64)
    np.add.at(sums, indices, errors)
    rng = np.random.default_rng(seed)
    samples = np.empty((resamples, len(names)), dtype=np.float64)
    for replicate in range(resamples):
        draw = rng.integers(0, len(components), size=len(components))
        means = sums[draw].sum(axis=0) / counts[draw].sum()
        samples[replicate] = weights @ means
    estimates = weights @ errors.mean(axis=0)
    bounds = np.quantile(samples, (0.025, 0.975), axis=0)
    return {
        name: BootstrapInterval(
            estimate=float(estimates[i]),
            lower=float(bounds[0, i]),
            upper=float(bounds[1, i]),
            resamples=resamples,
            seed=seed,
            n_components=len(components),
        )
        for i, name in enumerate(names)
    }
