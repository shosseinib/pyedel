"""Unit tests for identity-safe modeling matrix materialization."""

import numpy as np
import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.features.representations import (
    FOUNDATION8_V1,
    FlattenedFeatureVector,
    LigandFeatureCoordinate,
)
from pyedel.modeling.contracts import RegressionTarget
from pyedel.modeling.matrices import (
    AlignedRegressionData,
    ModelingMatrix,
    align_regression_target,
    materialize_modeling_matrix,
)


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def _coordinates() -> tuple[LigandFeatureCoordinate, ...]:
    return tuple(
        LigandFeatureCoordinate(schema_id=FOUNDATION8_V1.schema_id, term=term)
        for term in FOUNDATION8_V1.terms[:2]
    )


def _vector(serial: int, values: tuple[float, float]) -> FlattenedFeatureVector:
    return FlattenedFeatureVector(
        compound=_compound(serial),
        coordinates=_coordinates(),
        values=values,
    )


def test_materialize_modeling_matrix_preserves_identity_and_order() -> None:
    matrix = materialize_modeling_matrix(
        (_vector(1, (1.0, 2.0)), _vector(2, (3.0, 4.0)))
    )

    assert matrix.values.tolist() == [[1.0, 2.0], [3.0, 4.0]]
    assert matrix.coordinate_ids == tuple(
        coordinate.coordinate_id for coordinate in _coordinates()
    )
    assert matrix.values.flags.writeable is False


def test_materialize_modeling_matrix_rejects_coordinate_drift() -> None:
    altered = FlattenedFeatureVector(
        compound=_compound(2),
        coordinates=tuple(reversed(_coordinates())),
        values=(3.0, 4.0),
    )

    with pytest.raises(ValueError, match="identical coordinates"):
        materialize_modeling_matrix((_vector(1, (1.0, 2.0)), altered))


def test_materialize_modeling_matrix_rejects_duplicate_compounds() -> None:
    with pytest.raises(ValueError, match="duplicate compounds"):
        materialize_modeling_matrix((_vector(1, (1.0, 2.0)), _vector(1, (3.0, 4.0))))


def test_align_regression_target_uses_identity_not_target_position() -> None:
    matrix = materialize_modeling_matrix(
        (_vector(1, (1.0, 2.0)), _vector(2, (3.0, 4.0)))
    )
    target = RegressionTarget(
        target_id="experimental_affinity",
        compounds=(_compound(2), _compound(1)),
        values=(-8.0, -7.0),
        unit="kcal/mol",
        description="Fixture target.",
    )

    aligned = align_regression_target(matrix, target)

    assert aligned.y.tolist() == [-7.0, -8.0]
    assert aligned.x.flags.writeable is False
    assert aligned.y.flags.writeable is False


def test_align_regression_target_rejects_different_compound_sets() -> None:
    matrix = materialize_modeling_matrix((_vector(1, (1.0, 2.0)),))
    target = RegressionTarget(
        target_id="experimental_affinity",
        compounds=(_compound(2),),
        values=(-8.0,),
        unit="kcal/mol",
        description="Fixture target.",
    )

    with pytest.raises(ValueError, match="exactly the same compounds"):
        align_regression_target(matrix, target)


def test_modeling_matrix_rejects_invalid_public_construction() -> None:
    compounds = (_compound(1), _compound(2))
    coordinates = _coordinates()

    with pytest.raises(ValueError, match="two-dimensional"):
        ModelingMatrix(
            compounds=compounds,
            coordinates=coordinates,
            values=np.asarray([1.0, 2.0]),
        )

    with pytest.raises(ValueError, match="shape must match"):
        ModelingMatrix(
            compounds=compounds,
            coordinates=coordinates,
            values=np.asarray([[1.0, 2.0]]),
        )

    with pytest.raises(ValueError, match="finite"):
        ModelingMatrix(
            compounds=compounds,
            coordinates=coordinates,
            values=np.asarray([[1.0, 2.0], [3.0, float("nan")]]),
        )

    with pytest.raises(ValueError, match="duplicate coordinate IDs"):
        ModelingMatrix(
            compounds=compounds,
            coordinates=(coordinates[0], coordinates[0]),
            values=np.asarray([[1.0, 2.0], [3.0, 4.0]]),
        )


def test_aligned_regression_data_rejects_invalid_array_contracts() -> None:
    compounds = (_compound(1), _compound(2))
    coordinates = _coordinates()
    valid_x = np.asarray([[1.0, 2.0], [3.0, 4.0]])
    valid_y = np.asarray([-7.0, -8.0])

    with pytest.raises(ValueError, match="x must be 2D and y must be 1D"):
        AlignedRegressionData(
            compounds=compounds,
            coordinates=coordinates,
            x=np.asarray([1.0, 2.0]),
            y=valid_y,
            target_id="experimental_affinity",
        )

    with pytest.raises(ValueError, match="x must be 2D and y must be 1D"):
        AlignedRegressionData(
            compounds=compounds,
            coordinates=coordinates,
            x=valid_x,
            y=np.asarray([[-7.0, -8.0]]),
            target_id="experimental_affinity",
        )

    with pytest.raises(ValueError, match="x shape does not match"):
        AlignedRegressionData(
            compounds=compounds,
            coordinates=coordinates,
            x=np.asarray([[1.0, 2.0]]),
            y=valid_y,
            target_id="experimental_affinity",
        )

    with pytest.raises(ValueError, match="y length does not match"):
        AlignedRegressionData(
            compounds=compounds,
            coordinates=coordinates,
            x=valid_x,
            y=np.asarray([-7.0]),
            target_id="experimental_affinity",
        )

    with pytest.raises(ValueError, match="finite"):
        AlignedRegressionData(
            compounds=compounds,
            coordinates=coordinates,
            x=np.asarray([[1.0, 2.0], [3.0, float("nan")]]),
            y=valid_y,
            target_id="experimental_affinity",
        )

    with pytest.raises(ValueError, match="finite"):
        AlignedRegressionData(
            compounds=compounds,
            coordinates=coordinates,
            x=valid_x,
            y=np.asarray([-7.0, float("inf")]),
            target_id="experimental_affinity",
        )
