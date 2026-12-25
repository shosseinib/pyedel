"""Unit tests for leakage-resistant modeling contracts."""

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.modeling.contracts import Fold, FoldPlan, PredictionVector, RegressionTarget


def _compound(serial: int) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=f"CMPD_{serial:06d}",
        preferred_name=f"ligand-{serial}",
    )


def test_regression_target_preserves_explicit_endpoint_semantics() -> None:
    target = RegressionTarget(
        target_id="experimental_affinity",
        compounds=(_compound(1), _compound(2)),
        values=(-7.1, -8.2),
        unit="kcal/mol",
        description="Fixture experimental affinity target.",
    )

    assert target.target_id == "experimental_affinity"
    assert target.values == (-7.1, -8.2)


def test_regression_target_rejects_compound_value_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        RegressionTarget(
            target_id="experimental_affinity",
            compounds=(_compound(1), _compound(2)),
            values=(-7.1,),
            unit="kcal/mol",
            description="Fixture target.",
        )


def test_regression_target_rejects_duplicate_compounds_and_nonfinite_values() -> None:
    compound = _compound(1)
    with pytest.raises(ValueError, match="duplicate"):
        RegressionTarget(
            target_id="experimental_affinity",
            compounds=(compound, compound),
            values=(-7.1, -7.2),
            unit="kcal/mol",
            description="Fixture target.",
        )

    with pytest.raises(ValueError, match="finite"):
        RegressionTarget(
            target_id="experimental_affinity",
            compounds=(_compound(1),),
            values=(float("nan"),),
            unit="kcal/mol",
            description="Fixture target.",
        )


def test_fold_rejects_training_validation_overlap() -> None:
    shared = _compound(1)
    with pytest.raises(ValueError, match="must not overlap"):
        Fold(
            fold_id="fold_one",
            training_compounds=(shared, _compound(2)),
            validation_compounds=(shared,),
        )


def test_fold_plan_rejects_repeated_validation_membership() -> None:
    compounds = tuple(_compound(serial) for serial in range(1, 4))
    with pytest.raises(ValueError, match="at most one fold"):
        FoldPlan(
            plan_id="fixture_plan",
            folds=(
                Fold(
                    fold_id="fold_one",
                    training_compounds=(compounds[1], compounds[2]),
                    validation_compounds=(compounds[0],),
                ),
                Fold(
                    fold_id="fold_two",
                    training_compounds=(compounds[1], compounds[2]),
                    validation_compounds=(compounds[0],),
                ),
            ),
        )


def test_fold_plan_rejects_duplicate_fold_ids() -> None:
    compounds = tuple(_compound(serial) for serial in range(1, 5))

    with pytest.raises(ValueError, match="duplicate fold IDs"):
        FoldPlan(
            plan_id="fixture_plan",
            folds=(
                Fold(
                    fold_id="fold_one",
                    training_compounds=compounds[1:],
                    validation_compounds=(compounds[0],),
                ),
                Fold(
                    fold_id="fold_one",
                    training_compounds=(compounds[0], compounds[2], compounds[3]),
                    validation_compounds=(compounds[1],),
                ),
            ),
        )


def test_prediction_vector_keeps_compound_identity_attached() -> None:
    prediction = PredictionVector(
        compounds=(_compound(1), _compound(2)),
        values=(-7.0, -8.0),
        learner_id="random_forest",
    )

    assert tuple(item.compound_id for item in prediction.compounds) == (
        "CMPD_000001",
        "CMPD_000002",
    )


def test_prediction_vector_rejects_invalid_identity_value_contracts() -> None:
    compound = _compound(1)

    with pytest.raises(ValueError, match="duplicate compounds"):
        PredictionVector(
            compounds=(compound, compound),
            values=(-7.0, -8.0),
            learner_id="random_forest",
        )

    with pytest.raises(ValueError, match="finite"):
        PredictionVector(
            compounds=(compound,),
            values=(float("nan"),),
            learner_id="random_forest",
        )

    with pytest.raises(ValueError, match="learner_id"):
        PredictionVector(
            compounds=(compound,),
            values=(-7.0,),
            learner_id="Random Forest",
        )

    with pytest.raises(ValueError, match="same length"):
        PredictionVector(
            compounds=(compound, _compound(2)),
            values=(-7.0,),
            learner_id="random_forest",
        )
