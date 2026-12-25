"""Identity-safe numeric materialization for PyEDEL modeling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.features.representations import FeatureCoordinate, FlattenedFeatureVector
from pyedel.modeling._validation import is_of_type
from pyedel.modeling.contracts import RegressionTarget


__all__ = [
    "AlignedRegressionData",
    "ModelingMatrix",
    "align_regression_target",
    "materialize_modeling_matrix",
]


def _readonly_float_matrix(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an owned, C-contiguous, read-only float64 matrix."""
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    array.setflags(write=False)
    return array


def _readonly_float_vector(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return an owned, C-contiguous, read-only float64 vector."""
    array = np.array(values, dtype=np.float64, copy=True, order="C")
    array.setflags(write=False)
    return array


def _coordinate_ids(
    coordinates: tuple[FeatureCoordinate, ...],
) -> tuple[str, ...]:
    """Return stable coordinate identifiers in materialization order."""
    return tuple(map(lambda coordinate: coordinate.coordinate_id, coordinates))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ModelingMatrix:
    """Immutable identity-preserving feature matrix for one representation view."""

    compounds: tuple[CompoundIdentity, ...]
    coordinates: tuple[FeatureCoordinate, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate identity/shape invariants and freeze a defensive array copy."""
        if not is_of_type(self.compounds, tuple) or not self.compounds:
            raise ValueError("compounds must be a non-empty tuple.")
        if not all(
            map(lambda item: is_of_type(item, CompoundIdentity), self.compounds)
        ):
            raise ValueError("Every compounds item must be a CompoundIdentity.")

        compound_ids = tuple(map(lambda item: item.compound_id, self.compounds))
        if len(set(compound_ids)) != len(compound_ids):
            raise ValueError("compounds must not contain duplicate compounds.")

        if not is_of_type(self.coordinates, tuple) or not self.coordinates:
            raise ValueError("coordinates must be a non-empty tuple.")
        coordinate_ids = _coordinate_ids(self.coordinates)
        if len(set(coordinate_ids)) != len(coordinate_ids):
            raise ValueError("coordinates must not contain duplicate coordinate IDs.")

        array = _readonly_float_matrix(self.values)
        if array.ndim != 2:
            raise ValueError("values must be a two-dimensional matrix.")
        if array.shape != (len(self.compounds), len(self.coordinates)):
            raise ValueError(
                "values shape must match the number of compounds and coordinates."
            )
        if not np.isfinite(array).all():
            raise ValueError("values must contain only finite numbers.")

        object.__setattr__(self, "values", array)

    @property
    def coordinate_ids(self) -> tuple[str, ...]:
        """Return stable feature-coordinate identity in column order."""
        return _coordinate_ids(self.coordinates)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class AlignedRegressionData:
    """Feature/target arrays aligned explicitly by compound identity."""

    compounds: tuple[CompoundIdentity, ...]
    coordinates: tuple[FeatureCoordinate, ...]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    target_id: str

    def __post_init__(self) -> None:
        """Freeze defensive copies after matrix/target alignment."""
        x = _readonly_float_matrix(self.x)
        y = _readonly_float_vector(self.y)
        if x.ndim != 2 or y.ndim != 1:
            raise ValueError("x must be 2D and y must be 1D.")
        if x.shape != (len(self.compounds), len(self.coordinates)):
            raise ValueError("x shape does not match compounds and coordinates.")
        if y.shape != (len(self.compounds),):
            raise ValueError("y length does not match compounds.")
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError("x and y must contain only finite numbers.")

        object.__setattr__(self, "x", x)
        object.__setattr__(self, "y", y)


def materialize_modeling_matrix(
    vectors: tuple[FlattenedFeatureVector, ...],
) -> ModelingMatrix:
    """Materialize same-schema feature vectors without losing identity metadata."""
    if not is_of_type(vectors, tuple) or not vectors:
        raise ValueError("vectors must be a non-empty tuple.")
    if not all(map(lambda vector: is_of_type(vector, FlattenedFeatureVector), vectors)):
        raise ValueError("Every vectors item must be a FlattenedFeatureVector.")

    reference_coordinates = vectors[0].coordinates
    reference_ids = _coordinate_ids(reference_coordinates)
    if not all(
        map(
            lambda vector: _coordinate_ids(vector.coordinates) == reference_ids,
            vectors,
        )
    ):
        raise ValueError(
            "Every feature vector must use identical coordinates in identical order."
        )

    compounds = tuple(map(lambda vector: vector.compound, vectors))
    values = np.asarray(
        tuple(map(lambda vector: vector.values, vectors)),
        dtype=np.float64,
    )
    return ModelingMatrix(
        compounds=compounds,
        coordinates=reference_coordinates,
        values=values,
    )


def align_regression_target(
    matrix: ModelingMatrix,
    target: RegressionTarget,
) -> AlignedRegressionData:
    """Align target rows by compound identity rather than accidental position."""
    if not is_of_type(matrix, ModelingMatrix):
        raise ValueError("matrix must be a ModelingMatrix.")
    if not is_of_type(target, RegressionTarget):
        raise ValueError("target must be a RegressionTarget.")

    target_by_id = dict(
        map(
            lambda pair: (pair[0].compound_id, float(pair[1])),
            zip(target.compounds, target.values, strict=True),
        )
    )
    matrix_ids = tuple(map(lambda compound: compound.compound_id, matrix.compounds))
    target_ids = set(target_by_id)
    if set(matrix_ids) != target_ids:
        missing = tuple(filter(lambda item: item not in target_ids, matrix_ids))
        extra = tuple(
            sorted(filter(lambda item: item not in set(matrix_ids), target_ids))
        )
        raise ValueError(
            "matrix and target must reference exactly the same compounds; "
            f"missing_target={missing}, extra_target={extra}."
        )

    aligned_y = np.asarray(
        tuple(map(target_by_id.__getitem__, matrix_ids)),
        dtype=np.float64,
    )
    return AlignedRegressionData(
        compounds=matrix.compounds,
        coordinates=matrix.coordinates,
        x=matrix.values,
        y=aligned_y,
        target_id=target.target_id,
    )
