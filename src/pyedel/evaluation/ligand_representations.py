"""Ligand-only representation materialization for the matched evaluation.

R-L1 is the signed chiral Morgan fingerprint and is computed from the audited
canonical isomeric SMILES with the existing package materializer. R-L2 is the
eight-term ``foundation8_v1`` vocabulary; this module only projects values that
an existing audit artifact already recorded, so no descriptor is recomputed for
the evaluation slice.
"""

from __future__ import annotations

import csv
from importlib import import_module
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation._validation import is_of_type
from pyedel.evaluation.cohort import CohortMaterializationError, FOUNDATION8_TERM_IDS
from pyedel.features.fingerprints import MORGAN_V1


__all__ = [
    "LigandRepresentationError",
    "materialize_r_l1",
    "read_audited_r_l2",
]


class LigandRepresentationError(CohortMaterializationError):
    """A signed ligand representation cannot be materialized from evidence."""


def materialize_r_l1(
    *,
    compounds: tuple[CompoundIdentity, ...],
    smiles: tuple[tuple[str, str], ...],
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Compute the signed chiral Morgan fingerprint for the frozen cohort."""
    try:
        chem = import_module("rdkit.Chem")
        fingerprints = import_module("pyedel.features.fingerprints")
    except ImportError as error:  # pragma: no cover - optional dependency
        raise LigandRepresentationError(
            "R-L1 materialization requires the rdkit optional dependency."
        ) from error

    smiles_by_compound = dict(smiles)
    molecules = {}
    for compound in compounds:
        text = smiles_by_compound.get(compound.compound_id)
        if not text:
            raise LigandRepresentationError(
                f"missing audited canonical SMILES for {compound.compound_id}."
            )
        molecule = chem.MolFromSmiles(text)
        if molecule is None:
            raise LigandRepresentationError(
                f"canonical SMILES for {compound.compound_id} cannot be parsed."
            )
        molecules[compound.compound_id] = molecule

    matrix = fingerprints.materialize_fingerprints(
        spec=MORGAN_V1,
        compounds=compounds,
        molecules=molecules,
    )
    values = np.asarray(matrix.values, dtype=np.float64)
    if values.shape != (len(compounds), MORGAN_V1.element_count):
        raise LigandRepresentationError(
            "R-L1 fingerprint matrix has an unexpected shape."
        )
    coordinate_ids = tuple(f"morgan_bit_{index}" for index in range(values.shape[1]))
    return values, coordinate_ids


def read_audited_r_l2(
    *,
    path: Path,
    source_comment: str,
    compounds: tuple[CompoundIdentity, ...],
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Read the eight ``foundation8_v1`` terms from an existing audited artifact."""
    if not is_of_type(path, Path) or not path.is_file():
        raise LigandRepresentationError(f"R-L2 descriptor artifact is absent: {path}")
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise LigandRepresentationError("R-L2 descriptor artifact is empty.")
    header = tuple(rows[0].keys())
    if header[:1] != ("compound_id",):
        raise LigandRepresentationError(
            "R-L2 artifact must start with a compound_id column."
        )
    missing = tuple(term for term in FOUNDATION8_TERM_IDS if term not in header)
    if missing:
        raise LigandRepresentationError(
            "R-L2 artifact is missing descriptor columns: " + ", ".join(missing)
        )
    by_id = {row["compound_id"]: row for row in rows}
    if set(by_id) != {compound.compound_id for compound in compounds}:
        raise LigandRepresentationError(
            "R-L2 artifact population differs from the frozen cohort."
        )
    values = np.zeros((len(compounds), len(FOUNDATION8_TERM_IDS)), dtype=np.float64)
    for index, compound in enumerate(compounds):
        row = by_id[compound.compound_id]
        for position, term in enumerate(FOUNDATION8_TERM_IDS):
            cell = row[term].strip()
            if cell == "":
                raise LigandRepresentationError(
                    f"R-L2 artifact has no {term} value for {compound.compound_id}."
                )
            try:
                values[index, position] = float(cell)
            except ValueError as error:
                raise LigandRepresentationError(
                    f"R-L2 {term} value for {compound.compound_id} is not numeric."
                ) from error
    if not np.isfinite(values).all():
        raise LigandRepresentationError("R-L2 artifact must contain finite values.")
    del source_comment
    return values, FOUNDATION8_TERM_IDS
