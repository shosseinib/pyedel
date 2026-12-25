"""Matched representation views for the signed A/B/C/D evaluation.

Each view is a ``ModelingMatrix`` built from the frozen cohort and one approved
feature source. Views never rescale, select or reweight features: they only
concatenate pre-aligned columns in a declared order, so a ligand-only view and
its structural counterpart share the exact compound ordering and the exact
ligand columns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation._validation import is_of_type
from pyedel.evaluation.cohort import ATP_SITE_TERMS, RECEPTOR_IDS
from pyedel.features.representations import (
    FOUNDATION8_V1,
    FeatureCoordinate,
    FeatureFamily,
    FeatureTerm,
    LigandFeatureCoordinate,
    ReceptorFeatureCoordinate,
)
from pyedel.modeling.matrices import ModelingMatrix
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "ABLATION_SUBSETS",
    "REPRESENTATION_WIDTHS",
    "RepresentationView",
    "SENSITIVITY_EXCLUDED_RECEPTOR",
    "StructuralSubset",
    "build_representation_matrix",
    "default_ligand_coordinate_ids",
    "structural_subset_columns",
]


#: Receptor excluded only by the declared sensitivity view.
SENSITIVITY_EXCLUDED_RECEPTOR = "4GCJA"

_STRUCTURAL_WIDTH = len(RECEPTOR_IDS) * len(ATP_SITE_TERMS)
_FOUNDATION_TERMS = {term.feature_id: term for term in FOUNDATION8_V1.terms}
_LIGAND_ONLY_TERMS = tuple(term.feature_id for term in FOUNDATION8_V1.terms)
_FINGERPRINT_WIDTH = 2048

#: Width of every approved representation view, by identifier.
REPRESENTATION_WIDTHS: dict[str, int] = {
    "r_l1": _FINGERPRINT_WIDTH,
    "r_l2": len(_LIGAND_ONLY_TERMS),
    "structural": _STRUCTURAL_WIDTH,
    "r_l1_structural": _FINGERPRINT_WIDTH + _STRUCTURAL_WIDTH,
    "r_l2_structural": len(_LIGAND_ONLY_TERMS) + _STRUCTURAL_WIDTH,
    "structural_without_4gcja": _STRUCTURAL_WIDTH - len(ATP_SITE_TERMS),
    "r_l1_score_only": _FINGERPRINT_WIDTH + 2 * len(RECEPTOR_IDS),
    "r_l1_geometry_only": _FINGERPRINT_WIDTH + 4 * len(RECEPTOR_IDS),
}

_SCORE_TERMS = frozenset({"vina_affinity_seed_median", "vina_affinity_range_seed"})

_STRUCTURAL_SCHEMA_ID = "atp_site_localization_contact_descriptor_v2"
_FINGERPRINT_SCHEMA_ID = "morgan_r2_2048_chiral_v1"
_FOUNDATION_SCHEMA_ID = FOUNDATION8_V1.schema_id


class StructuralSubset:
    """Named structural column subsets used by the signed secondary analyses."""

    FULL = "full_48"
    SCORE_DERIVED = "score_derived_16"
    GEOMETRY_DERIVED = "geometry_derived_32"
    WITHOUT_4GCJA = "without_4gcja_42"


#: Structural subset implied by each ligand+structural ablation view.
ABLATION_SUBSETS: dict[str, str] = {
    "r_l1_structural": StructuralSubset.FULL,
    "r_l1_score_only": StructuralSubset.SCORE_DERIVED,
    "r_l1_geometry_only": StructuralSubset.GEOMETRY_DERIVED,
}


def structural_subset_columns(
    coordinates: tuple[str, ...],
    subset: str,
) -> tuple[int, ...]:
    """Return structural column positions for one declared subset."""
    if subset == StructuralSubset.FULL:
        return tuple(range(len(coordinates)))
    if subset == StructuralSubset.WITHOUT_4GCJA:
        return tuple(
            index
            for index, coordinate in enumerate(coordinates)
            if not coordinate.startswith(f"{SENSITIVITY_EXCLUDED_RECEPTOR}::")
        )
    if subset == StructuralSubset.SCORE_DERIVED:
        return tuple(
            index
            for index, coordinate in enumerate(coordinates)
            if coordinate.split("::", 1)[1] in _SCORE_TERMS
        )
    if subset == StructuralSubset.GEOMETRY_DERIVED:
        return tuple(
            index
            for index, coordinate in enumerate(coordinates)
            if coordinate.split("::", 1)[1] not in _SCORE_TERMS
        )
    raise ValueError(f"unknown structural subset {subset!r}.")


@dataclass(frozen=True, slots=True, kw_only=True)
class RepresentationView:
    """One named, width-checked feature view over the fixed compound ordering."""

    representation_id: str
    coordinate_ids: tuple[str, ...]
    matrix: ModelingMatrix

    def __post_init__(self) -> None:
        if self.representation_id not in REPRESENTATION_WIDTHS:
            raise ValueError(f"unknown representation {self.representation_id!r}.")
        if not is_of_type(self.matrix, ModelingMatrix):
            raise ValueError("matrix must be a ModelingMatrix.")
        expected = REPRESENTATION_WIDTHS[self.representation_id]
        width = int(self.matrix.values.shape[1])
        if width != expected:
            raise ValueError(
                f"{self.representation_id} must have {expected} columns, found {width}."
            )
        if len(self.coordinate_ids) != expected:
            raise ValueError("coordinate_ids must match the declared width.")

    @property
    def width(self) -> int:
        """Return the declared column count."""
        return REPRESENTATION_WIDTHS[self.representation_id]


def _ligand_term(schema_id: str, feature_id: str) -> FeatureTerm:
    """Return the declared ligand term for one column."""
    if schema_id == _FOUNDATION_SCHEMA_ID:
        return _FOUNDATION_TERMS[feature_id]
    return FeatureTerm(
        feature_id=feature_id,
        name=f"Morgan bit {feature_id}",
        family=FeatureFamily.LIGAND_ONLY,
        unit="binary",
        description="One bit of the chiral radius-2 Morgan fingerprint.",
    )


def _structural_term(feature_id: str) -> FeatureTerm:
    """Return the declared structural term for one receptor descriptor."""
    return FeatureTerm(
        feature_id=feature_id,
        name=feature_id.replace("_", " "),
        family=FeatureFamily.RECEPTOR_DEPENDENT,
        unit="angstrom"
        if "distance" in feature_id
        else ("count" if "contact" in feature_id else "kcal/mol"),
        description=f"Owner-signed structural descriptor {feature_id}.",
    )


def _coordinates(
    coordinate_ids: tuple[str, ...],
    *,
    ligand_schema_id: str | None,
    receptor_states: dict[str, ReceptorStateIdentity],
) -> tuple[FeatureCoordinate, ...]:
    """Build deterministic coordinate identity for one representation view."""
    markers: list[FeatureCoordinate] = []
    for identifier in coordinate_ids:
        if "::" in identifier:
            receptor_id, term_id = identifier.split("::", 1)
            if receptor_id not in RECEPTOR_IDS or term_id not in ATP_SITE_TERMS:
                raise ValueError(f"unexpected structural coordinate {identifier!r}.")
            if receptor_id not in receptor_states:
                raise ValueError(
                    f"missing receptor state identity for {receptor_id!r}."
                )
            markers.append(
                ReceptorFeatureCoordinate(
                    receptor_state=receptor_states[receptor_id],
                    schema_id=_STRUCTURAL_SCHEMA_ID,
                    term=_structural_term(term_id),
                )
            )
        else:
            if ligand_schema_id is None:
                raise ValueError("ligand columns require a ligand schema identity.")
            markers.append(
                LigandFeatureCoordinate(
                    schema_id=ligand_schema_id,
                    term=_ligand_term(ligand_schema_id, identifier),
                )
            )
    return tuple(markers)


def default_ligand_coordinate_ids(representation_id: str) -> tuple[str, ...]:
    """Return the canonical column identities for one ligand block."""
    if representation_id.startswith("r_l1"):
        return tuple(f"morgan_bit_{index}" for index in range(_FINGERPRINT_WIDTH))
    if representation_id.startswith("r_l2"):
        return _LIGAND_ONLY_TERMS
    return ()


def build_representation_matrix(
    *,
    representation_id: str,
    compounds: tuple[CompoundIdentity, ...],
    receptor_states: dict[str, ReceptorStateIdentity],
    ligand_values: NDArray[np.float64] | None = None,
    ligand_coordinate_ids: tuple[str, ...] | None = None,
    structural_values: NDArray[np.float64] | None = None,
    structural_coordinate_ids: tuple[str, ...] | None = None,
    structural_subset: str = StructuralSubset.FULL,
) -> RepresentationView:
    """Concatenate approved ligand and structural columns into one view."""
    if representation_id not in REPRESENTATION_WIDTHS:
        raise ValueError(f"unknown representation {representation_id!r}.")
    if not compounds:
        raise ValueError("compounds must not be empty.")
    rows = len(compounds)

    blocks: list[NDArray[np.float64]] = []
    coordinate_ids: list[str] = []
    ligand_schema_id: str | None = None

    ligand_width = (
        _FINGERPRINT_WIDTH
        if representation_id.startswith("r_l1")
        else len(_LIGAND_ONLY_TERMS)
        if representation_id.startswith("r_l2")
        else 0
    )
    if ligand_width:
        if ligand_coordinate_ids is None:
            ligand_coordinate_ids = default_ligand_coordinate_ids(representation_id)
        if ligand_values is None:
            raise ValueError(f"{representation_id} requires ligand values.")
        matrix = np.asarray(ligand_values, dtype=np.float64)
        if matrix.shape != (rows, ligand_width):
            raise ValueError(
                f"{representation_id} ligand block must be ({rows}, {ligand_width})."
            )
        if len(ligand_coordinate_ids) != ligand_width:
            raise ValueError("ligand coordinate ids must match the ligand width.")
        if not np.isfinite(matrix).all():
            raise ValueError("ligand features must be finite.")
        blocks.append(matrix)
        coordinate_ids.extend(ligand_coordinate_ids)
        ligand_schema_id = (
            _FINGERPRINT_SCHEMA_ID
            if representation_id.startswith("r_l1")
            else _FOUNDATION_SCHEMA_ID
        )

    needs_structure = representation_id not in {"r_l1", "r_l2"}
    if needs_structure:
        if structural_values is None or structural_coordinate_ids is None:
            raise ValueError(f"{representation_id} requires structural values.")
        matrix = np.asarray(structural_values, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != rows:
            raise ValueError("structural values must provide one row per compound.")
        if len(structural_coordinate_ids) != matrix.shape[1]:
            raise ValueError("structural coordinate ids must match the column count.")
        subset = (
            StructuralSubset.WITHOUT_4GCJA
            if representation_id == "structural_without_4gcja"
            else ABLATION_SUBSETS.get(representation_id, structural_subset)
        )
        columns = structural_subset_columns(structural_coordinate_ids, subset)
        selected = matrix[:, list(columns)]
        if not np.isfinite(selected).all():
            raise ValueError("structural features must be finite.")
        blocks.append(selected)
        coordinate_ids.extend(structural_coordinate_ids[index] for index in columns)

    values = np.concatenate(blocks, axis=1)
    expected = REPRESENTATION_WIDTHS[representation_id]
    if values.shape != (rows, expected):
        raise ValueError(
            f"{representation_id} width mismatch: {values.shape} for {rows} rows."
        )
    return RepresentationView(
        representation_id=representation_id,
        coordinate_ids=tuple(coordinate_ids),
        matrix=ModelingMatrix(
            compounds=compounds,
            coordinates=_coordinates(
                tuple(coordinate_ids),
                ligand_schema_id=ligand_schema_id,
                receptor_states=receptor_states,
            ),
            values=values,
        ),
    )
