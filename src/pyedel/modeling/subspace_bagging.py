"""Bagging with identity-preserving structural blocks and matched column control."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from pyedel.features.representations import (
    FeatureCoordinate,
    LigandFeatureCoordinate,
)
from pyedel.modeling.contracts import Regressor
from pyedel.modeling.sklearn_estimators import DecisionTreeRegressorFactory

SubspaceMode = Literal["receptor", "column"]


@dataclass(frozen=True, slots=True)
class SubspaceLayout:
    """Column partition derived from typed coordinates, never from responses."""

    ligand: tuple[int, ...]
    blocks: tuple[tuple[int, ...], ...]
    width: int

    def __post_init__(self) -> None:
        indices = (*self.ligand, *(i for block in self.blocks for i in block))
        if not self.ligand or not self.blocks or not self.blocks[0]:
            raise ValueError("ligand and structural blocks must be nonempty")
        if any(len(block) != len(self.blocks[0]) for block in self.blocks):
            raise ValueError("structural blocks must have equal width")
        if sorted(indices) != list(range(self.width)):
            raise ValueError("layout must partition the entire feature axis")

    @classmethod
    def from_coordinates(
        cls, coordinates: tuple[FeatureCoordinate, ...]
    ) -> SubspaceLayout:
        ligand: list[int] = []
        groups: dict[str, list[int]] = {}
        terms: dict[str, list[tuple[str, str]]] = {}
        for i, coordinate in enumerate(coordinates):
            if isinstance(coordinate, LigandFeatureCoordinate):
                ligand.append(i)
            else:
                key = coordinate.receptor_state.receptor_state_id
                groups.setdefault(key, []).append(i)
                terms.setdefault(key, []).append(
                    (coordinate.schema_id, coordinate.term.feature_id)
                )
        signatures = tuple(tuple(items) for items in terms.values())
        if not signatures or any(s != signatures[0] for s in signatures):
            raise ValueError("receptor blocks must have identical ordered terms")
        if len(set(signatures[0])) != len(signatures[0]):
            raise ValueError("duplicate receptor term")
        return cls(
            tuple(ligand), tuple(tuple(v) for v in groups.values()), len(coordinates)
        )


@dataclass(frozen=True, slots=True)
class SubspaceSpec:
    receptors: int
    n_estimators: int
    max_samples: float = 0.8

    def __post_init__(self) -> None:
        counts = cast("tuple[object, ...]", (self.receptors, self.n_estimators))
        if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in counts):
            raise ValueError("positive integer counts required")
        if not 0 < self.max_samples <= 1:
            raise ValueError("max_samples must be in (0, 1]")


@dataclass(frozen=True, slots=True, eq=False)
class MemberDraw:
    rows: NDArray[np.int64]
    columns: NDArray[np.int64]
    tree_seed: int


def member_draw(
    *,
    layout: SubspaceLayout,
    spec: SubspaceSpec,
    mode: SubspaceMode,
    n_rows: int,
    seed: int,
    member: int,
) -> MemberDraw:
    """Independent RNG streams ensure identical rows and tree seed across modes."""
    if (
        spec.receptors > len(layout.blocks)
        or n_rows <= 0
        or mode not in ("receptor", "column")
    ):
        raise ValueError("invalid sampling domain")
    row_rng, column_rng, tree_rng = map(
        np.random.default_rng, np.random.SeedSequence([seed, member]).spawn(3)
    )
    rows = row_rng.integers(
        0, n_rows, size=max(1, int(n_rows * spec.max_samples)), dtype=np.int64
    )
    if mode == "receptor":
        selected = column_rng.choice(
            len(layout.blocks), size=spec.receptors, replace=False
        )
        structural = tuple(i for j in selected for i in layout.blocks[int(j)])
    else:
        pool = tuple(i for block in layout.blocks for i in block)
        structural = tuple(
            int(i)
            for i in column_rng.choice(
                pool, size=spec.receptors * len(layout.blocks[0]), replace=False
            )
        )
    columns = np.asarray(sorted((*layout.ligand, *structural)), dtype=np.int64)
    rows.setflags(write=False)
    columns.setflags(write=False)
    return MemberDraw(rows, columns, int(tree_rng.integers(0, 2**32, dtype=np.uint64)))


class SubspaceBaggingRegressor:
    """Fit independent sklearn trees on paired row and structural subspaces."""

    def __init__(
        self,
        *,
        layout: SubspaceLayout,
        spec: SubspaceSpec,
        mode: SubspaceMode,
        seed: int,
    ) -> None:
        self.layout = layout
        self.spec = spec
        self.mode: SubspaceMode = mode
        self.seed = seed
        self._members: tuple[tuple[NDArray[np.int64], Regressor], ...] = ()

    def fit(
        self, x: NDArray[np.float64], y: NDArray[np.float64]
    ) -> SubspaceBaggingRegressor:
        self._members = ()
        if (
            x.ndim != 2
            or x.shape[1] != self.layout.width
            or y.shape != (x.shape[0],)
            or not np.isfinite(x).all()
            or not np.isfinite(y).all()
        ):
            raise ValueError("invalid aligned training matrix")
        members: list[tuple[NDArray[np.int64], Regressor]] = []
        for member in range(self.spec.n_estimators):
            draw = member_draw(
                layout=self.layout,
                spec=self.spec,
                mode=self.mode,
                n_rows=x.shape[0],
                seed=self.seed,
                member=member,
            )
            tree = DecisionTreeRegressorFactory().create(seed=draw.tree_seed)
            tree.fit(x[np.ix_(draw.rows, draw.columns)], y[draw.rows])
            members.append((draw.columns, tree))
        self._members = tuple(members)
        return self

    def predict(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        if not self._members:
            raise ValueError("regressor is not fitted")
        if x.ndim != 2 or x.shape[1] != self.layout.width or not np.isfinite(x).all():
            raise ValueError("invalid prediction matrix")
        return np.asarray(
            np.mean(
                [tree.predict(x[:, columns]) for columns, tree in self._members], axis=0
            ),
            dtype=np.float64,
        )
