"""Target-independent keyed tensor and reducer behavior."""

from collections.abc import Mapping
from dataclasses import FrozenInstanceError, replace
from itertools import product
from statistics import median

import numpy as np
import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.modeling import (
    CandidateConfigurationIdentity,
    FittedLearnerIdentity,
    PredictionCell,
    PredictionTensor,
    uniform_mean,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)

PARENTS = tuple(
    CompoundIdentity(compound_id=f"CMPD_{i:06d}", preferred_name=f"compound {i}")
    for i in (1, 2)
)
TARGET = TargetIdentity(
    target_id="TOY_P00001_000001",
    canonical_name="TOY",
    protein_name="Toy protein",
    organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
    preferred_external_identifier=ExternalIdentifier(
        namespace="UniProt", value="P00001"
    ),
)
RECEPTORS = tuple(
    ReceptorStateIdentity(
        receptor_state_id=f"RSTATE_{i:06d}",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=TARGET,
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB", value=f"1X{i:02d}"
            ),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )
    for i in (1, 2, 3)
)
LEARNERS = tuple(FittedLearnerIdentity(f"learner_{i}") for i in (1, 2))
ARRAY = np.asarray(
    [[[0.1, 100.2], [1.3, 5.4], [2.5, 6.6]], [[1.7, 3.8], [6.9, 0.1], [4.2, 3.3]]]
)
CELLS = tuple(
    PredictionCell("outer_1", parent, receptor, member, float(value))
    for (parent, receptor, member), value in zip(
        product(PARENTS, RECEPTORS, LEARNERS), ARRAY.flat, strict=True
    )
)
type Cell = PredictionCell[FittedLearnerIdentity]


def make_tensor(
    cells: tuple[Cell, ...] = CELLS,
) -> PredictionTensor[FittedLearnerIdentity]:
    return PredictionTensor(
        context_id="outer_1",
        parents=PARENTS,
        receptors=RECEPTORS,
        members=LEARNERS,
        cells=cells,
    )


def keyed_median[K, A](groups: Mapping[K, Mapping[A, float]]) -> Mapping[K, float]:
    return {key: median(group.values()) for key, group in groups.items()}


def test_shuffled_input_and_permuted_axes() -> None:
    tensor = PredictionTensor(
        context_id="outer_1",
        parents=PARENTS[::-1],
        receptors=RECEPTORS[::-1],
        members=LEARNERS[::-1],
        cells=reversed(CELLS),
    )
    assert tensor.values == make_tensor().values == make_tensor(CELLS[::-1]).values
    assert tuple(tensor.values) == tuple(
        product(PARENTS[::-1], RECEPTORS[::-1], LEARNERS[::-1])
    )
    intermediate = tensor.reduce_learners(uniform_mean)
    assert intermediate.remaining_axis == RECEPTORS[::-1]
    result = intermediate.reduce(uniform_mean)
    assert tuple(result) == PARENTS[::-1]
    np.testing.assert_allclose(
        [result[parent] for parent in PARENTS],
        ARRAY.mean(axis=(1, 2)),
        rtol=0,
        atol=1e-12,
    )


def test_ordered_mean_and_median_match_independent_references() -> None:
    tensor = make_tensor()
    learner_first = tensor.reduce_learners(uniform_mean)
    receptor_first = tensor.reduce_receptors(keyed_median)
    assert learner_first.context_id == receptor_first.context_id == tensor.context_id
    assert receptor_first.remaining_axis == LEARNERS
    forward = learner_first.reduce(keyed_median)
    reverse = receptor_first.reduce(uniform_mean)
    np.testing.assert_allclose(
        tuple(forward.values()),
        np.median(ARRAY.mean(axis=2), axis=1),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        tuple(reverse.values()),
        np.median(ARRAY, axis=1).mean(axis=1),
        rtol=0,
        atol=1e-12,
    )
    assert forward != reverse
    np.testing.assert_allclose(
        tuple(tensor.reduce_receptors(uniform_mean).reduce(uniform_mean).values()),
        ARRAY.reshape(len(PARENTS), -1).mean(axis=1),
        rtol=0,
        atol=1e-12,
    )


def test_defensive_immutability() -> None:
    supplied = list(CELLS)
    tensor = PredictionTensor(
        context_id="outer_1",
        parents=PARENTS,
        receptors=RECEPTORS,
        members=LEARNERS,
        cells=supplied,
    )
    supplied.clear()
    with pytest.raises(FrozenInstanceError):
        setattr(tensor, "context_id", "other")  # noqa: B010
    with pytest.raises(TypeError):
        tensor.values[PARENTS[0], RECEPTORS[0], LEARNERS[0]] = 42  # pyright: ignore[reportIndexIssue]

    reducer_output: dict[tuple[CompoundIdentity, ReceptorStateIdentity], float] = {}

    def record(
        groups: Mapping[
            tuple[CompoundIdentity, ReceptorStateIdentity],
            Mapping[FittedLearnerIdentity, float],
        ],
    ) -> Mapping[tuple[CompoundIdentity, ReceptorStateIdentity], float]:
        reducer_output.update(uniform_mean(groups))
        return reducer_output

    intermediate = tensor.reduce_learners(record)
    result = intermediate.reduce(uniform_mean)
    reducer_output.clear()
    assert len(intermediate.values) == len(PARENTS) * len(RECEPTORS)
    assert len(result) == len(PARENTS)
    with pytest.raises(TypeError):
        result[PARENTS[0]] = 42  # pyright: ignore[reportIndexIssue]


def test_singleton_candidate_configuration_is_not_a_fitted_learner() -> None:
    member = CandidateConfigurationIdentity("same")
    assert not isinstance(member, FittedLearnerIdentity)
    tensor = PredictionTensor(
        context_id="outer_1",
        parents=PARENTS[:1],
        receptors=RECEPTORS[:1],
        members=(member,),
        cells=(PredictionCell("outer_1", PARENTS[0], RECEPTORS[0], member, 0.25),),
    )
    assert tensor.reduce_receptors(uniform_mean).remaining_axis == (member,)
    assert tensor.reduce_receptors(uniform_mean).reduce(uniform_mean) == {
        PARENTS[0]: 0.25
    }


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite(value: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        make_tensor((replace(CELLS[0], value=value), *CELLS[1:]))


def test_rejects_context_drift_and_wrong_coverage() -> None:
    with pytest.raises(ValueError, match="context"):
        make_tensor((replace(CELLS[0], context_id="outer_2"), *CELLS[1:]))
    with pytest.raises(ValueError, match="Duplicate prediction"):
        make_tensor((*CELLS, CELLS[0]))
    with pytest.raises(ValueError, match="output identities"):
        make_tensor(CELLS[1:])
    for unexpected in (
        replace(
            CELLS[0],
            parent=CompoundIdentity(compound_id="CMPD_000003", preferred_name="third"),
        ),
        replace(
            CELLS[0], receptor=replace(RECEPTORS[0], receptor_state_id="RSTATE_000004")
        ),
        replace(CELLS[0], member=FittedLearnerIdentity("other")),
    ):
        with pytest.raises(ValueError, match="output identities"):
            make_tensor((unexpected, *CELLS[1:]))


@pytest.mark.parametrize("parents", [(), (PARENTS[0], PARENTS[0])])
def test_rejects_empty_or_duplicate_axis(parents: tuple[CompoundIdentity, ...]) -> None:
    with pytest.raises(ValueError, match="parents"):
        PredictionTensor(
            context_id="outer_1",
            parents=parents,
            receptors=RECEPTORS,
            members=LEARNERS,
            cells=CELLS,
        )


def test_rejects_invalid_reducers_at_each_stage() -> None:
    tensor = make_tensor()
    with pytest.raises(ValueError, match="identity|identities"):
        tensor.reduce_learners(lambda groups: {})
    with pytest.raises(ValueError, match="identity|identities"):
        tensor.reduce_receptors(lambda groups: {(PARENTS[0], LEARNERS[0]): 0.1})
    with pytest.raises(ValueError, match="finite scalar"):
        tensor.reduce_learners(lambda groups: dict.fromkeys(groups, np.inf))
    intermediate = tensor.reduce_learners(uniform_mean)
    with pytest.raises(ValueError, match="identities"):
        intermediate.reduce(
            lambda groups: {key: 1.0 for key in groups if key != PARENTS[0]}
        )
    with pytest.raises(ValueError, match="finite scalar"):
        intermediate.reduce(lambda groups: dict.fromkeys(groups, float("nan")))
    with pytest.raises(ValueError, match="finite scalar"):
        intermediate.reduce(lambda groups: dict.fromkeys(groups, (1.0,)))  # pyright: ignore[reportArgumentType, reportReturnType]
