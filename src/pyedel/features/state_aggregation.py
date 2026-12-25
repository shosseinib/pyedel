"""Deterministic, label-blind aggregation over explicitly enumerated ligand states."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite
from statistics import mean

import numpy as np

from pyedel.data.compounds import CompoundIdentity
from pyedel.features.representations import (
    FeatureFamily,
    FeatureTerm,
    LigandFeatureCoordinate,
    ReceptorFeatureCoordinate,
)
from pyedel.modeling.matrices import ModelingMatrix
from pyedel.receptors.states import ReceptorStateIdentity


@dataclass(frozen=True, slots=True, kw_only=True)
class StateMembership:
    """An explicit state-to-hypothesis-to-parent binding, not a population estimate."""

    parent_id: str
    hypothesis_id: str
    state_id: str

    def __post_init__(self) -> None:
        if any(
            not value or value.strip() != value
            for value in (
                self.parent_id,
                self.hypothesis_id,
                self.state_id,
            )
        ):
            raise ValueError("membership identifiers must be nonempty and trimmed")


@dataclass(frozen=True, slots=True, kw_only=True)
class StateVector:
    membership: StateMembership
    values: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.values or any(
            isinstance(value, bool) or not isfinite(value) for value in self.values
        ):
            raise ValueError("state values must be nonempty and finite")


def _checked_vectors(vectors: Sequence[StateVector]) -> tuple[StateVector, ...]:
    ordered = tuple(sorted(vectors, key=lambda row: row.membership.state_id))
    if not ordered:
        raise ValueError("no state vectors")
    if len({row.membership.parent_id for row in ordered}) != 1:
        raise ValueError("aggregation requires exactly one parent")
    if len({row.membership.state_id for row in ordered}) != len(ordered):
        raise ValueError("duplicate state identity")
    if len({len(row.values) for row in ordered}) != 1:
        raise ValueError("inconsistent vector widths")
    return ordered


def hierarchical_mean(vectors: Sequence[StateVector]) -> tuple[float, ...]:
    """Equal hypothesis weight, then equal state weight within each hypothesis."""
    groups: dict[str, list[tuple[float, ...]]] = defaultdict(list)
    for row in _checked_vectors(vectors):
        groups[row.membership.hypothesis_id].append(row.values)
    hypothesis_means = tuple(
        tuple(map(mean, zip(*groups[key], strict=True))) for key in sorted(groups)
    )
    return tuple(map(mean, zip(*hypothesis_means, strict=True)))


def select_minimum_score(
    vectors: Sequence[StateVector], *, score_index: int
) -> StateVector:
    """Select one coherent state vector; exact ties use stable state identity."""
    ordered = _checked_vectors(vectors)
    if not 0 <= score_index < len(ordered[0].values):
        raise ValueError("score index outside state vector")
    return min(
        ordered, key=lambda row: (row.values[score_index], row.membership.state_id)
    )


def materialize_context_matrix(
    *,
    ligand: ModelingMatrix,
    structural_by_pair: Mapping[tuple[str, str], tuple[float, ...]],
    compounds: tuple[CompoundIdentity, ...],
    receptors: Mapping[str, ReceptorStateIdentity],
    eligible_origins: tuple[str, ...],
    terms: tuple[FeatureTerm, ...],
    schema_id: str,
) -> ModelingMatrix:
    """Append only caller-authorized receptor blocks using registered identities.

    The caller must supply the independently frozen context membership/eligibility.
    No receptor identity is inferred, and missing values cause a hard failure.
    """
    if not eligible_origins or len(set(eligible_origins)) != len(eligible_origins):
        raise ValueError("eligible origins must be nonempty and unique")
    if not terms or any(
        term.family is not FeatureFamily.RECEPTOR_DEPENDENT for term in terms
    ):
        raise ValueError("structural terms must be receptor-dependent")
    if not all(
        isinstance(coordinate, LigandFeatureCoordinate)
        for coordinate in ligand.coordinates
    ):
        raise ValueError("ligand input must contain ligand-only coordinates")
    ligand_index = {
        compound.compound_id: i for i, compound in enumerate(ligand.compounds)
    }
    coordinates = tuple(
        ReceptorFeatureCoordinate(
            receptor_state=receptors[origin], schema_id=schema_id, term=term
        )
        for origin in eligible_origins
        for term in terms
    )
    rows: list[tuple[float, ...]] = []
    for compound in compounds:
        blocks = tuple(
            structural_by_pair[(compound.compound_id, origin)]
            for origin in eligible_origins
        )
        if any(len(block) != len(terms) for block in blocks):
            raise ValueError("structural block has incorrect width")
        rows.append(
            tuple(map(float, ligand.values[ligand_index[compound.compound_id]]))
            + tuple(value for block in blocks for value in block)
        )
    return ModelingMatrix(
        compounds=compounds,
        coordinates=(*ligand.coordinates, *coordinates),
        values=np.asarray(rows, dtype=np.float64),
    )
