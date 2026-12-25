"""Derivation of the eight ``foundation8_v1`` descriptors for the frozen cohort.

R-L2 is the interpretable ligand-only control. Its terms are the signed
``foundation8_v1`` vocabulary; this module derives them with RDKit from the
audited canonical isomeric SMILES through the existing
``pyedel.features.rdkit_projection`` public function, so no descriptor
definition is duplicated here.
"""

from __future__ import annotations

from importlib import import_module
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.evaluation.cohort import FOUNDATION8_TERM_IDS, CohortMaterializationError


__all__ = ["derive_r_l2"]


class LigandDescriptorError(CohortMaterializationError):
    """The signed R-L2 descriptors cannot be derived for the frozen cohort."""


def derive_r_l2(
    *,
    compounds: tuple[CompoundIdentity, ...],
    smiles: tuple[tuple[str, str], ...],
    source_reference: str,
) -> tuple[NDArray[np.float64], tuple[str, ...]]:
    """Derive the eight ``foundation8_v1`` terms for the frozen cohort."""
    try:
        chem = import_module("rdkit.Chem")
        projection = import_module("pyedel.features.rdkit_projection")
    except ImportError as error:  # pragma: no cover - optional dependency
        raise LigandDescriptorError(
            "R-L2 derivation requires the rdkit optional dependency "
            "(install the 'cheminformatics' or 'preparation' extra)."
        ) from error

    smiles_by_compound = dict(smiles)
    if len(smiles_by_compound) != len(compounds):
        raise LigandDescriptorError(
            "the audited SMILES set does not match the frozen cohort size."
        )
    rows: list[float] = []
    for compound in compounds:
        text = smiles_by_compound.get(compound.compound_id)
        if not text:
            raise LigandDescriptorError(
                f"missing audited canonical SMILES for {compound.compound_id}."
            )
        molecule = chem.MolFromSmiles(text)
        if molecule is None:
            raise LigandDescriptorError(
                f"canonical SMILES for {compound.compound_id} cannot be parsed."
            )
        vector = projection.project_rdkit_foundation8(
            compound=compound,
            mol=molecule,
            source_reference=source_reference,
        )
        if len(vector.values) != len(FOUNDATION8_TERM_IDS):
            raise LigandDescriptorError(
                f"foundation8 projected {len(vector.values)} terms."
            )
        rows.extend(float(value) for value in vector.values)

    values = np.asarray(rows, dtype=np.float64).reshape(
        len(compounds), len(FOUNDATION8_TERM_IDS)
    )
    if not np.isfinite(values).all():
        raise LigandDescriptorError("R-L2 descriptors must be finite.")
    return values, FOUNDATION8_TERM_IDS


def descriptor_source_reference(path: Path) -> str:
    """Return the provenance string recorded for derived R-L2 descriptors."""
    return f"rdkit:foundation8_v1;smiles_source:{path.name}"
