"""Materialization of the frozen 120-compound matched-evaluation cohort.

The cohort is a pure projection of frozen, externally audited artifacts: the
123-compound fold assignment, the curated pKi labels, the docking plan, and the
owner-signed 48-feature structural matrix. Nothing is regenerated, regrouped or
imputed; a component that loses all of its members is removed as a whole and a
component that spans two outer folds stops the materialization.
"""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.contracts import (
    CompoundGrouping,
    GroupingAxis,
    GroupingConstraint,
    LeakageGroup,
)
from pyedel.modeling.contracts import Fold, FoldPlan, RegressionTarget


__all__ = [
    "ATP_SITE_TERMS",
    "CohortMaterializationError",
    "COHORT_SIZE",
    "EXPECTED_EXCLUDED_COMPOUNDS",
    "FOLD_ASSIGNMENT_FILE",
    "FOUNDATION8_TERM_IDS",
    "FrozenCohortInputs",
    "LABELS_FILE",
    "PLAN_FILE",
    "RECEPTOR_IDS",
    "STRUCTURAL_FEATURE_FILE",
    "STRUCTURAL_FEATURE_WIDTH",
    "load_structural_matrix",
    "materialize_cohort",
    "read_structural_matrix",
]


#: Signed structural feature identifiers in approved schema order.
ATP_SITE_TERMS: tuple[str, ...] = (
    "vina_affinity_seed_median",
    "vina_affinity_range_seed",
    "atp_site_min_distance_seed_median",
    "atp_site_contact_pairs_seed_median",
    "hinge_min_distance_seed_median",
    "hinge_contact_pairs_seed_median",
)
#: Approved receptor identifiers; ``2CCHA`` and ``2CCHC`` stay distinct.
RECEPTOR_IDS: tuple[str, ...] = (
    "1FINA",
    "2CCHA",
    "2CCHC",
    "2UUEA",
    "3DDQA",
    "3PY1A",
    "3QHWA",
    "4GCJA",
)
#: Curated R-L2 descriptor identifiers in approved schema order.
FOUNDATION8_TERM_IDS: tuple[str, ...] = (
    "molecular_weight",
    "alogp",
    "polar_surface_area",
    "hydrogen_bond_acceptor_count",
    "hydrogen_bond_donor_count",
    "rotatable_bond_count",
    "aromatic_ring_count",
    "heavy_atom_count",
)
STRUCTURAL_FEATURE_WIDTH = len(RECEPTOR_IDS) * len(ATP_SITE_TERMS)
COHORT_SIZE = 120
EXPECTED_EXCLUDED_COMPOUNDS = ("CMPD_000057", "CMPD_000060", "CMPD_000068")

FOLD_ASSIGNMENT_FILE = "fold_assignment_123.csv"
LABELS_FILE = "labels_123.csv"
PLAN_FILE = "production/plan.json"
STRUCTURAL_FEATURE_FILE = "structural_feature_matrix.csv"
LIGAND_SMILES_FILE = "accepted123_representation_comparison.csv"


class CohortMaterializationError(ValueError):
    """The frozen artifacts cannot produce the signed cohort without a change."""


@dataclass(frozen=True, slots=True, kw_only=True)
class FrozenCohortInputs:
    """Absolute paths of the frozen artifacts the cohort is projected from."""

    fold_assignment: Path
    labels: Path
    docking_plan: Path
    structural_matrix: Path
    ligand_smiles: Path

    def __post_init__(self) -> None:
        for field_name in (
            "fold_assignment",
            "labels",
            "docking_plan",
            "structural_matrix",
            "ligand_smiles",
        ):
            value = getattr(self, field_name)
            if not isinstance(value, Path):
                raise ValueError(f"{field_name} must be a pathlib.Path.")
            if not value.is_file():
                raise CohortMaterializationError(
                    f"{field_name} does not exist: {value}"
                )


@dataclass(frozen=True, slots=True, kw_only=True)
class MaterializedCohort:
    """The frozen 120-compound cohort with its folds, labels and structure."""

    compounds: tuple[CompoundIdentity, ...]
    target: RegressionTarget
    outer_plan: FoldPlan
    observations: tuple[CompoundGrouping, ...]
    retention_groups: tuple[LeakageGroup, ...]
    structural_matrix: NDArray[np.float64]
    structural_coordinates: tuple[str, ...]
    ligand_smiles: tuple[tuple[str, str], ...]
    inner_assignment: tuple[tuple[str, tuple[tuple[str, str], ...]], ...]
    excluded_compounds: tuple[str, ...]
    removed_components: tuple[str, ...]
    source_sha256: dict[str, str]

    def __post_init__(self) -> None:
        if len(self.compounds) != COHORT_SIZE:
            raise CohortMaterializationError("cohort must contain 120 compounds.")
        if self.structural_matrix.shape != (COHORT_SIZE, STRUCTURAL_FEATURE_WIDTH):
            raise CohortMaterializationError(
                "structural matrix shape must be (120, 48)."
            )
        if len(self.structural_coordinates) != STRUCTURAL_FEATURE_WIDTH:
            raise CohortMaterializationError(
                "structural coordinates must have 48 entries."
            )

    @property
    def compound_ids(self) -> tuple[str, ...]:
        """Return the canonical compound ordering."""
        return tuple(compound.compound_id for compound in self.compounds)

    def inner_token(self, compound_id: str, context: int) -> str:
        """Return the frozen inner-fold token for one compound and context."""
        for candidate_id, pairs in self.inner_assignment:
            if candidate_id == compound_id:
                return pairs[context][1]
        raise KeyError(compound_id)

    def inner_tokens(self, context: int) -> tuple[str, ...]:
        """Return the inner-fold tokens used in one context, in sorted order."""
        return tuple(sorted({pairs[context][1] for _, pairs in self.inner_assignment}))

    @property
    def retained_components(self) -> tuple[str, ...]:
        """Return the retained leakage-component identifiers in sorted order."""
        return tuple(group.group_id for group in self.retention_groups)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _index_unique_rows(
    rows: list[dict[str, str]], *, key: str, source: str
) -> dict[str, dict[str, str]]:
    """Index rows without discarding duplicate or empty scientific identities."""
    indexed: dict[str, dict[str, str]] = {}
    for row in rows:
        raw_identifier = row.get(key)
        identifier = (raw_identifier or "").strip()
        if not identifier:
            raise CohortMaterializationError(f"{source} has an empty {key}.")
        if raw_identifier != identifier:
            raise CohortMaterializationError(
                f"{source} has a non-canonical {key}: {raw_identifier!r}."
            )
        if identifier in indexed:
            raise CohortMaterializationError(
                f"{source} contains a duplicate {key}: {identifier}."
            )
        indexed[identifier] = row
    return indexed


def _docking_compound_ids(path: Path) -> tuple[str, ...]:
    import json

    payload = json.loads(path.read_text(encoding="utf-8"))
    identifiers = tuple(sorted({item["compound_id"] for item in payload["items"]}))
    if len(identifiers) != COHORT_SIZE:
        raise CohortMaterializationError(
            f"docking plan declares {len(identifiers)} compounds, expected {COHORT_SIZE}."
        )
    return identifiers


def read_structural_matrix(
    *,
    path: Path,
    expected_compound_ids: tuple[str, ...],
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Read the signed 48-feature matrix in a canonical compound order."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader)
        rows: dict[str, list[str]] = {}
        for row in reader:
            if not row or not row[0].strip():
                raise CohortMaterializationError(
                    "matrix contains an empty compound ID."
                )
            if row[0] in rows:
                raise CohortMaterializationError(
                    f"matrix contains a duplicate compound ID: {row[0]}."
                )
            rows[row[0]] = row[1:]
    if header[0] != "compound_id":
        raise CohortMaterializationError("matrix header must start with compound_id.")
    coordinates = tuple(header[1:])
    if len(coordinates) != STRUCTURAL_FEATURE_WIDTH:
        raise CohortMaterializationError(
            f"matrix has {len(coordinates)} structural columns, expected 48."
        )
    expected_coordinates = tuple(
        f"{receptor}::{term}" for receptor in RECEPTOR_IDS for term in ATP_SITE_TERMS
    )
    if coordinates != expected_coordinates:
        raise CohortMaterializationError(
            "structural column order does not match the signed schema order."
        )
    if set(rows) != set(expected_compound_ids):
        raise CohortMaterializationError(
            "matrix compound population differs from the cohort."
        )
    values = np.zeros((len(expected_compound_ids), STRUCTURAL_FEATURE_WIDTH))
    for index, compound_id in enumerate(expected_compound_ids):
        cells = rows[compound_id]
        if len(cells) != STRUCTURAL_FEATURE_WIDTH:
            raise CohortMaterializationError("matrix row is ragged.")
        if any(cell == "" for cell in cells):
            raise CohortMaterializationError(
                f"matrix row for {compound_id} is missing a value."
            )
        try:
            values[index] = [float(cell) for cell in cells]
        except ValueError as error:
            raise CohortMaterializationError(
                f"matrix row for {compound_id} is not numeric."
            ) from error
    if not np.isfinite(values).all():
        raise CohortMaterializationError("matrix must contain only finite values.")
    values.setflags(write=False)
    return values, coordinates


def load_structural_matrix(path: Path) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Load the signed structural matrix without a declared compound subset."""
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader)
        compound_ids = tuple(row[0] for row in reader)
    return read_structural_matrix(path=path, expected_compound_ids=compound_ids)


def materialize_cohort(
    inputs: FrozenCohortInputs,
    *,
    target_id: str = "cdk2_pki",
    unit: str = "pKi",
    description: str = (
        "Source-reported human CDK2 biochemical inhibitory pKi, single ChEMBL panel."
    ),
) -> MaterializedCohort:
    """Project the frozen 123-compound design onto the 120 docking compounds."""
    folds = _read_rows(inputs.fold_assignment)
    _index_unique_rows(folds, key="compound_id", source="fold assignment")
    labels = _index_unique_rows(
        _read_rows(inputs.labels), key="compound_id", source="curated labels"
    )
    if len(folds) != 123 or len(labels) != 123:
        raise CohortMaterializationError("expected 123 fold and label records.")

    docking_ids = _docking_compound_ids(inputs.docking_plan)
    fold_ids = {row["compound_id"] for row in folds}
    if not set(docking_ids) <= fold_ids:
        raise CohortMaterializationError(
            "docking compounds must be a subset of the frozen fold assignment."
        )
    removed = tuple(sorted(fold_ids - set(docking_ids)))
    if removed != EXPECTED_EXCLUDED_COMPOUNDS:
        raise CohortMaterializationError(f"unexpected excluded compound set: {removed}")

    component_members: dict[str, list[str]] = defaultdict(list)
    component_of: dict[str, str] = {}
    outer_of: dict[str, str] = {}
    for row in folds:
        compound_id = row["compound_id"]
        component_members[row["component_id"]].append(compound_id)
        component_of[compound_id] = row["component_id"]
        outer_of[compound_id] = row["outer_test_fold"]
        pairs = [pair.split(":") for pair in row["inner_fold_by_context"].split("|")]
        if len(pairs) != 4 or any(len(pair) != 2 for pair in pairs):
            raise CohortMaterializationError(
                f"inner fold encoding is malformed for {compound_id}."
            )

    docking_set = set(docking_ids)
    removed_components = tuple(
        sorted(
            component_id
            for component_id, members in component_members.items()
            if not any(member in docking_set for member in members)
        )
    )
    partial = tuple(
        sorted(
            component_id
            for component_id, members in component_members.items()
            if any(member in docking_set for member in members)
            and any(member not in docking_set for member in members)
        )
    )
    if partial:
        raise CohortMaterializationError(
            "a leakage component spans the retained and excluded populations: "
            + ", ".join(partial)
        )

    for component_id, members in component_members.items():
        outer_labels = {outer_of[member] for member in members}
        if len(outer_labels) > 1:
            raise CohortMaterializationError(
                f"component {component_id} crosses an outer fold boundary."
            )

    compound_ids = docking_ids
    compounds = tuple(
        CompoundIdentity(compound_id=compound_id, preferred_name=compound_id)
        for compound_id in compound_ids
    )
    values: list[float] = []
    for compound_id in compound_ids:
        record = labels[compound_id]
        try:
            values.append(float(record["pki"]))
        except (KeyError, ValueError) as error:
            raise CohortMaterializationError(
                f"label for {compound_id} is not a finite pKi value."
            ) from error
    target = RegressionTarget(
        target_id=target_id,
        compounds=compounds,
        values=tuple(values),
        unit=unit,
        description=description,
    )

    fold_ids_order = tuple(sorted({outer_of[c] for c in compound_ids}))
    if len(fold_ids_order) != 5:
        raise CohortMaterializationError("expected five outer folds.")
    outer_folds = tuple(
        Fold(
            fold_id=fold_id,
            training_compounds=tuple(
                compound
                for compound in compounds
                if outer_of[compound.compound_id] != fold_id
            ),
            validation_compounds=tuple(
                compound
                for compound in compounds
                if outer_of[compound.compound_id] == fold_id
            ),
        )
        for fold_id in fold_ids_order
    )
    outer_plan = FoldPlan(plan_id="cdk2_outer_5fold_projected_120", folds=outer_folds)

    observations = tuple(
        CompoundGrouping(
            compound=compound,
            constraints=(
                GroupingConstraint(
                    axis=GroupingAxis.CANONICAL_PARENT,
                    group_id=component_of[compound.compound_id],
                ),
            ),
        )
        for compound in compounds
    )
    retention_groups = tuple(
        LeakageGroup(
            group_id=component_id,
            compounds=tuple(
                compound
                for compound in compounds
                if component_of[compound.compound_id] == component_id
            ),
        )
        for component_id in sorted(
            {component_of[compound_id] for compound_id in compound_ids}
        )
    )

    matrix, coordinates = read_structural_matrix(
        path=inputs.structural_matrix,
        expected_compound_ids=compound_ids,
    )
    source = {
        "fold_assignment": _sha256(inputs.fold_assignment),
        "labels": _sha256(inputs.labels),
        "docking_plan": _sha256(inputs.docking_plan),
        "structural_matrix": _sha256(inputs.structural_matrix),
    }
    inner_assignment: list[tuple[str, tuple[tuple[str, str], ...]]] = []
    for row in folds:
        if row["compound_id"] in docking_set:
            inner_assignment.append(
                (
                    row["compound_id"],
                    tuple(
                        (pair.split(":")[0], pair.split(":")[1])
                        for pair in row["inner_fold_by_context"].split("|")
                    ),
                )
            )
    if len(inner_assignment) != len(compound_ids):
        raise CohortMaterializationError(
            "inner fold assignment does not cover the retained cohort."
        )
    smiles_records = _index_unique_rows(
        _read_rows(inputs.ligand_smiles), key="ligand", source="ligand SMILES"
    )
    smiles_by_ligand = {
        ligand: row["chembl_canonical_smiles"].strip()
        for ligand, row in smiles_records.items()
    }
    if len(smiles_by_ligand) != 123:
        raise CohortMaterializationError("expected 123 canonical SMILES records.")
    ligand_of = {
        compound_id: row["ligand"].strip() for compound_id, row in labels.items()
    }
    smiles: list[tuple[str, str]] = []
    for compound_id in compound_ids:
        smiles_text = smiles_by_ligand.get(ligand_of[compound_id], "")
        if not smiles_text:
            raise CohortMaterializationError(
                f"missing canonical SMILES for {compound_id}."
            )
        smiles.append((compound_id, smiles_text))
    source["ligand_smiles"] = _sha256(inputs.ligand_smiles)

    return MaterializedCohort(
        compounds=compounds,
        target=target,
        outer_plan=outer_plan,
        observations=observations,
        retention_groups=retention_groups,
        structural_matrix=matrix,
        structural_coordinates=coordinates,
        ligand_smiles=tuple(smiles),
        inner_assignment=tuple(inner_assignment),
        excluded_compounds=removed,
        removed_components=removed_components,
        source_sha256=source,
    )
