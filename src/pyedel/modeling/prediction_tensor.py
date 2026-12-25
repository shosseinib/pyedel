"""Identity-bound predictions and fixed, ordered reductions."""

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from itertools import product
from math import isfinite
from statistics import fmean
from types import MappingProxyType

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.receptors.states import ReceptorStateIdentity


def _validate_id(value: object) -> None:
    if not isinstance(value, str) or not value or value != value.strip():
        raise ValueError(
            "An identity must be a nonempty string without surrounding whitespace."
        )


@dataclass(frozen=True, slots=True)
class CandidateConfigurationIdentity:
    """Identify a candidate configuration, independently of any fitted learner."""

    value: str

    def __post_init__(self) -> None:
        _validate_id(self.value)


@dataclass(frozen=True, slots=True)
class FittedLearnerIdentity:
    """Identify a fitted learner within the declared context."""

    value: str

    def __post_init__(self) -> None:
        _validate_id(self.value)


type MemberIdentity = CandidateConfigurationIdentity | FittedLearnerIdentity
type PredictionReducer[K, A] = Callable[
    [Mapping[K, Mapping[A, float]]], Mapping[K, float]
]


def uniform_mean[K, A](groups: Mapping[K, Mapping[A, float]]) -> Mapping[K, float]:
    """Average each keyed group with equal weight along its supplied axis."""
    return {key: fmean(group.values()) for key, group in groups.items()}


def _validate_axis[A: Hashable](
    name: str,
    axis: tuple[A, ...],
    identity_types: type[object] | tuple[type[object], ...],
) -> None:
    if type(axis) is not tuple or not axis:
        raise ValueError(f"{name} must be a nonempty tuple.")
    if not all(isinstance(item, identity_types) for item in axis):
        raise ValueError(f"{name} must contain identities of the declared type.")
    if len(set(axis)) != len(axis):
        raise ValueError(f"{name} must not contain duplicate identities.")


def _finite_scalar(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and isfinite(value)
    )


def _require_mapping(value: object) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("Predictions must be a keyed mapping.")


def _validated_values[K](
    keys: tuple[K, ...], values: Mapping[K, float]
) -> Mapping[K, float]:
    _require_mapping(values)
    if set(values) != set(keys):
        raise ValueError(
            "Predictions must cover exactly the expected output identities."
        )
    snapshot = {key: values[key] for key in keys}
    if not all(map(_finite_scalar, snapshot.values())):
        raise ValueError("Predictions must be finite scalar numbers.")
    return MappingProxyType(snapshot)


def _reduce_groups[K, A](
    groups: dict[K, Mapping[A, float]], reducer: PredictionReducer[K, A]
) -> Mapping[K, float]:
    return _validated_values(tuple(groups), reducer(MappingProxyType(groups)))


@dataclass(frozen=True, slots=True)
class PredictionCell[M: MemberIdentity]:
    """A scalar identified by context and by all three coordinates."""

    context_id: str
    parent: CompoundIdentity
    receptor: ReceptorStateIdentity
    member: M
    value: float


@dataclass(frozen=True, slots=True, init=False, eq=False)
class AxisPredictions[A: ReceptorStateIdentity | MemberIdentity]:
    """Context-bound predictions with one remaining non-parent axis."""

    context_id: str
    parents: tuple[CompoundIdentity, ...]
    remaining_axis: tuple[A, ...]
    values: Mapping[tuple[CompoundIdentity, A], float]

    def __init__(
        self,
        *,
        context_id: str,
        parents: tuple[CompoundIdentity, ...],
        remaining_axis: tuple[A, ...],
        values: Mapping[tuple[CompoundIdentity, A], float],
    ) -> None:
        _validate_id(context_id)
        _validate_axis("parents", parents, CompoundIdentity)
        _validate_axis(
            "remaining_axis",
            remaining_axis,
            (
                ReceptorStateIdentity,
                CandidateConfigurationIdentity,
                FittedLearnerIdentity,
            ),
        )
        if any(type(item) is not type(remaining_axis[0]) for item in remaining_axis):
            raise ValueError("remaining_axis must contain one kind of identity.")
        object.__setattr__(self, "context_id", context_id)
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "remaining_axis", remaining_axis)
        object.__setattr__(
            self,
            "values",
            _validated_values(tuple(product(parents, remaining_axis)), values),
        )

    def reduce(
        self, reducer: PredictionReducer[CompoundIdentity, A]
    ) -> Mapping[CompoundIdentity, float]:
        """Reduce the remaining axis, returning an immutable parent-keyed mapping."""
        return _reduce_groups(
            {
                parent: MappingProxyType(
                    {item: self.values[parent, item] for item in self.remaining_axis}
                )
                for parent in self.parents
            },
            reducer,
        )


@dataclass(frozen=True, slots=True, init=False, eq=False)
class PredictionTensor[M: MemberIdentity]:
    """Complete keyed parent × receptor × member predictions in one context."""

    context_id: str
    parents: tuple[CompoundIdentity, ...]
    receptors: tuple[ReceptorStateIdentity, ...]
    members: tuple[M, ...]
    values: Mapping[tuple[CompoundIdentity, ReceptorStateIdentity, M], float]

    def __init__(
        self,
        *,
        context_id: str,
        parents: tuple[CompoundIdentity, ...],
        receptors: tuple[ReceptorStateIdentity, ...],
        members: tuple[M, ...],
        cells: Iterable[PredictionCell[M]],
    ) -> None:
        _validate_id(context_id)
        _validate_axis("parents", parents, CompoundIdentity)
        _validate_axis("receptors", receptors, ReceptorStateIdentity)
        _validate_axis(
            "members", members, (CandidateConfigurationIdentity, FittedLearnerIdentity)
        )
        if any(type(member) is not type(members[0]) for member in members):
            raise ValueError("members must contain one kind of member identity.")
        by_key: dict[tuple[CompoundIdentity, ReceptorStateIdentity, M], float] = {}
        for cell in cells:
            if cell.context_id != context_id:
                raise ValueError(
                    "Prediction cell context does not match the tensor context."
                )
            key = (cell.parent, cell.receptor, cell.member)
            if key in by_key:
                raise ValueError("Duplicate prediction cell.")
            by_key[key] = cell.value
        values = _validated_values(tuple(product(parents, receptors, members)), by_key)
        object.__setattr__(self, "context_id", context_id)
        object.__setattr__(self, "parents", parents)
        object.__setattr__(self, "receptors", receptors)
        object.__setattr__(self, "members", members)
        object.__setattr__(self, "values", values)

    def reduce_learners(
        self,
        reducer: PredictionReducer[tuple[CompoundIdentity, ReceptorStateIdentity], M],
    ) -> AxisPredictions[ReceptorStateIdentity]:
        """Reduce the member axis first, retaining ordered receptor identities."""
        values = _reduce_groups(
            {
                (parent, receptor): MappingProxyType(
                    {
                        member: self.values[parent, receptor, member]
                        for member in self.members
                    }
                )
                for parent, receptor in product(self.parents, self.receptors)
            },
            reducer,
        )
        return AxisPredictions(
            context_id=self.context_id,
            parents=self.parents,
            remaining_axis=self.receptors,
            values=values,
        )

    def reduce_receptors(
        self,
        reducer: PredictionReducer[tuple[CompoundIdentity, M], ReceptorStateIdentity],
    ) -> AxisPredictions[M]:
        """Reduce the receptor axis first, retaining ordered member identities."""
        values = _reduce_groups(
            {
                (parent, member): MappingProxyType(
                    {
                        receptor: self.values[parent, receptor, member]
                        for receptor in self.receptors
                    }
                )
                for parent, member in product(self.parents, self.members)
            },
            reducer,
        )
        return AxisPredictions(
            context_id=self.context_id,
            parents=self.parents,
            remaining_axis=self.members,
            values=values,
        )


def ordered_tensor_values[M: MemberIdentity](
    tensor: PredictionTensor[M],
) -> NDArray[np.float64]:
    """Materialize values in parent, receptor, and member order."""
    return np.asarray(
        tuple(
            tensor.values[key]
            for key in product(tensor.parents, tensor.receptors, tensor.members)
        ),
        dtype=np.float64,
    ).reshape(len(tensor.parents), len(tensor.receptors), len(tensor.members))
