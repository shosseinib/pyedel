"""Training-fitted block scaling and pairwise kernel policies."""

from dataclasses import dataclass
from importlib import import_module
from typing import Protocol, cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.int64]


class _PairwiseDistance(Protocol):
    def __call__(
        self, left: FloatArray, right: FloatArray, metric: str, /
    ) -> FloatArray: ...


_distance = cast(_PairwiseDistance, import_module("scipy.spatial.distance").cdist)


@dataclass(frozen=True, slots=True)
class BlockStandardizer:
    """Retained columns and training-fitted centering and scale."""

    width: int
    columns: tuple[int, ...]
    means: tuple[float, ...]
    scales: tuple[float, ...]

    def transform(self, values: FloatArray) -> FloatArray:
        """Apply the training parameters in the retained feature order."""
        if (
            values.ndim != 2
            or values.shape[1] != self.width
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid feature block.")
        return (values.astype(np.float64)[:, self.columns] - self.means) / self.scales


def fit_block_standardizer(values: FloatArray) -> BlockStandardizer:
    """Fit population SD scaling with a retained-width correction."""
    train = values.astype(np.float64)
    if train.ndim != 2 or min(train.shape) == 0 or not np.isfinite(train).all():
        raise ValueError("Invalid training block.")
    sd = train.std(0)
    keep = sd > 1e-12
    if not keep.any():
        raise ValueError("All training features are constant.")
    return BlockStandardizer(
        train.shape[1],
        tuple(map(int, np.flatnonzero(keep))),
        tuple(map(float, train[:, keep].mean(0))),
        tuple(map(float, sd[keep] * np.sqrt(keep.sum()))),
    )


def rbf_kernel(left: FloatArray, right: FloatArray, gamma: float) -> FloatArray:
    """Compute an RBF Gram matrix from two aligned feature matrices."""
    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError("Gamma must be positive and finite.")
    return np.exp(-gamma * _distance(left, right, "sqeuclidean"))


def binary_tanimoto_kernel(left: FloatArray, right: FloatArray) -> FloatArray:
    """Compute the binary Tanimoto kernel, with similarity one for empty pairs."""
    for values in (left, right):
        if values.ndim != 2 or not np.all((values == 0) | (values == 1)):
            raise ValueError("Binary kernel requires a binary feature matrix.")
    dot = left @ right.T
    denominator = left.sum(1)[:, None] + right.sum(1)[None, :] - dot
    return np.divide(dot, denominator, out=np.ones_like(dot), where=denominator > 0)


@dataclass(frozen=True, slots=True)
class BlockFeaturePolicy:
    """Declare caller-owned column groups and an optional mixed-kernel layout."""

    blocks: tuple[tuple[int, ...], ...]
    binary_columns: tuple[int, ...] = ()
    kernel_blocks: tuple[tuple[int, ...], ...] = ()
    gamma: float | None = None

    def fit(self, train: FloatArray) -> "FittedBlockFeatures":
        """Fit each scaler on training rows and retain kernel reference rows."""
        blocks = self.kernel_blocks if self.binary_columns else self.blocks
        if not blocks:
            raise ValueError("At least one scaling block is required.")
        scalers = tuple(fit_block_standardizer(train[:, cols]) for cols in blocks)
        fitted = FittedBlockFeatures(self, blocks, scalers, None, None)
        if self.gamma is None:
            return fitted
        scaled = fitted.scale(train)
        scaled.setflags(write=False)
        binary = train[:, self.binary_columns] if self.binary_columns else None
        if binary is not None:
            binary.setflags(write=False)
        return FittedBlockFeatures(self, blocks, scalers, scaled, binary)


@dataclass(frozen=True, slots=True)
class FittedBlockFeatures:
    """Transform held-out rows using frozen block and kernel references."""

    policy: BlockFeaturePolicy
    blocks: tuple[tuple[int, ...], ...]
    scalers: tuple[BlockStandardizer, ...]
    training_scaled: FloatArray | None
    training_binary: FloatArray | None

    def scale(self, values: FloatArray) -> FloatArray:
        """Scale and concatenate blocks in the declared order."""
        return np.concatenate(
            [
                scaler.transform(values[:, columns])
                for columns, scaler in zip(self.blocks, self.scalers, strict=True)
            ],
            axis=1,
        )

    def transform(self, values: FloatArray) -> FloatArray:
        """Return scaled features or the precomputed kernel against training rows."""
        scaled = self.scale(values)
        if self.policy.gamma is None:
            return scaled
        if self.training_scaled is None:
            raise ValueError("Training kernel reference is missing.")
        gram = rbf_kernel(scaled, self.training_scaled, self.policy.gamma)
        if self.training_binary is None:
            return gram
        return (
            binary_tanimoto_kernel(
                values[:, self.policy.binary_columns], self.training_binary
            )
            + gram
        ) / 2
