"""Fixed ligand-only Morgan fingerprint representation for baseline runs.

This module converts supplied RDKit molecules into one deterministic binary
fingerprint matrix. It never reads activity labels, never enumerates or invents
unspecified stereoisomers, and never derives features from a target or a
receptor. The specification is frozen so that two supervised learners of one
pilot compare the same representation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
from numpy.typing import NDArray

from pyedel.data.compounds import CompoundIdentity
from pyedel.features._validation import is_of_type

if TYPE_CHECKING:
    from rdkit.Chem.rdchem import Mol
    from rdkit.DataStructs.cDataStructs import ExplicitBitVect


__all__ = [
    "MORGAN_V1",
    "FingerprintMatrix",
    "FingerprintSpec",
    "materialize_fingerprints",
    "morgan_tanimoto_matrix",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class FingerprintSpec:
    """Declared construction parameters of one binary substructure view."""

    spec_id: str
    radius: int
    n_bits: int
    use_chirality: bool

    def __post_init__(self) -> None:
        """Validate the declared fingerprint construction parameters."""
        if not is_of_type(self.spec_id, str) or not self.spec_id:
            raise ValueError("spec_id must be a non-empty string.")
        for field_name, value in (
            ("radius", self.radius),
            ("n_bits", self.n_bits),
        ):
            if isinstance(value, bool) or not is_of_type(value, int) or value <= 0:
                raise ValueError(f"{field_name} must be a positive integer.")
        if not is_of_type(self.use_chirality, bool):
            raise ValueError("use_chirality must be a bool.")

    @property
    def element_count(self) -> int:
        """Return the number of binary features per compound."""
        return self.n_bits


MORGAN_V1 = FingerprintSpec(
    spec_id="morgan_r2_2048_chiral_v1",
    radius=2,
    n_bits=2048,
    use_chirality=True,
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FingerprintMatrix:
    """Immutable compound-aligned binary fingerprint matrix."""

    spec: FingerprintSpec
    compounds: tuple[CompoundIdentity, ...]
    values: NDArray[np.float64]

    def __post_init__(self) -> None:
        """Validate spec, ordering, uniqueness, and matrix shape."""
        if not is_of_type(self.spec, FingerprintSpec):
            raise ValueError("spec must be a FingerprintSpec.")
        if not is_of_type(self.compounds, tuple) or not self.compounds:
            raise ValueError("compounds must be a non-empty tuple.")
        if not all(
            map(lambda item: is_of_type(item, CompoundIdentity), self.compounds)
        ):
            raise ValueError("Every compounds item must be a CompoundIdentity.")
        compound_ids = tuple(map(lambda item: item.compound_id, self.compounds))
        if len(set(compound_ids)) != len(compound_ids):
            raise ValueError("compounds must not contain duplicates.")
        if compound_ids != tuple(sorted(compound_ids)):
            raise ValueError("compounds must be ordered by compound identifier.")
        if not is_of_type(self.values, np.ndarray):
            raise ValueError("values must be a numpy array.")
        if self.values.shape != (len(self.compounds), self.spec.element_count):
            raise ValueError(
                "values must have one row per compound and one column per bit."
            )
        if not bool(np.all(np.isfinite(self.values))):
            raise ValueError("fingerprint values must be finite.")

    def __len__(self) -> int:
        """Return the number of compounds."""
        return len(self.compounds)

    @property
    def compound_ids(self) -> tuple[str, ...]:
        """Return the ordered compound identifiers."""
        return tuple(map(lambda item: item.compound_id, self.compounds))

    def rows_for(self, compound_ids: tuple[str, ...]) -> NDArray[np.float64]:
        """Return the ordered rows of the requested compounds."""
        position = {
            compound_id: index for index, compound_id in enumerate(self.compound_ids)
        }
        missing = [item for item in compound_ids if item not in position]
        if missing:
            raise ValueError(f"unknown compound identifiers: {sorted(missing)}")
        return np.array(
            [self.values[position[item]] for item in compound_ids],
            dtype=np.float64,
        )


def materialize_fingerprints(
    *,
    spec: FingerprintSpec,
    compounds: tuple[CompoundIdentity, ...],
    molecules: dict[str, Mol],
) -> FingerprintMatrix:
    """Build one binary fingerprint matrix from supplied parsed molecules."""
    from rdkit import DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    if not is_of_type(spec, FingerprintSpec):
        raise ValueError("spec must be a FingerprintSpec.")
    if not is_of_type(molecules, dict):
        raise ValueError("molecules must be a dict of compound_id to Mol.")

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=spec.radius,
        fpSize=spec.n_bits,
        includeChirality=spec.use_chirality,
    )
    get_fingerprint = cast(
        "Callable[[Mol], ExplicitBitVect]", getattr(generator, "GetFingerprint")
    )
    rows: list[NDArray[np.float64]] = []
    for compound in compounds:
        molecule = molecules.get(compound.compound_id)
        if molecule is None:
            raise ValueError(
                f"{compound.compound_id} has no supplied molecule; fingerprint "
                "construction cannot proceed."
            )
        fingerprint = get_fingerprint(molecule)
        if fingerprint.GetNumBits() != spec.n_bits:
            raise ValueError(
                f"{compound.compound_id}: fingerprint size does not match the "
                "declared specification."
            )
        row = np.zeros((spec.n_bits,), dtype=np.float64)
        DataStructs.ConvertToNumpyArray(fingerprint, row)
        rows.append(row)

    ordered = tuple(sorted(compounds, key=lambda item: item.compound_id))
    by_id = {
        compound.compound_id: row for compound, row in zip(compounds, rows, strict=True)
    }
    values = np.array([by_id[item.compound_id] for item in ordered], dtype=np.float64)
    return FingerprintMatrix(spec=spec, compounds=ordered, values=values)


def morgan_tanimoto_matrix(
    *,
    fingerprint_rows: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Return the binary Tanimoto similarity matrix of supplied fingerprint rows."""
    if not is_of_type(fingerprint_rows, np.ndarray) or fingerprint_rows.ndim != 2:
        raise ValueError("fingerprint_rows must be a two-dimensional array.")
    if not bool(np.all((fingerprint_rows == 0.0) | (fingerprint_rows == 1.0))):
        raise ValueError("Tanimoto similarity requires a binary fingerprint matrix.")

    intersection = fingerprint_rows @ fingerprint_rows.T
    counts = fingerprint_rows.sum(axis=1)
    union = counts[:, None] + counts[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        similarity = np.where(union > 0.0, intersection / union, 0.0)
    return np.asarray(similarity, dtype=np.float64)
