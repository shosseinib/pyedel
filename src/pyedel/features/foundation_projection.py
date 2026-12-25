"""Foundation-study feature schemas and supplied-evidence projections."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pyedel.data.compounds import CompoundIdentity
from pyedel.features._validation import is_of_type
from pyedel.features.representations import (
    FOUNDATION8_V1,
    CompoundFeatureRepresentation,
    FeatureFamily,
    FeatureSchema,
    FeatureSourceKind,
    FeatureTerm,
    LigandFeatureVector,
    RepresentationProvenance,
    ReceptorFeatureVector,
)
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "AUTODOCK4_ELECTROSTATIC_ENERGY",
    "AUTODOCK4_FINAL_TOTAL_INTERNAL_ENERGY",
    "AUTODOCK4_FOUNDATION4_V1",
    "AUTODOCK4_TORSIONAL_FREE_ENERGY",
    "AUTODOCK4_VDW_HBOND_DESOLV_ENERGY",
    "FeatureProjectionError",
    "FoundationLigandValues",
    "FoundationReceptorRecord",
    "FoundationReceptorValues",
    "project_supplied_foundation_ligand",
    "project_supplied_foundation_receptor",
    "project_supplied_foundation_representation",
]


class FeatureProjectionError(ValueError):
    """Source evidence cannot be projected without changing its semantics."""


def _finite_number(field_name: str, value: int | float) -> None:
    """Validate one finite non-boolean source value."""
    if isinstance(value, bool) or not is_of_type(value, (int, float)):
        raise ValueError(f"{field_name} must be an int or float, not bool.")
    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be finite.")


def _nonnegative_count(field_name: str, value: int) -> None:
    """Validate one non-negative integer count."""
    if isinstance(value, bool) or not is_of_type(value, int) or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer.")


def _source_reference(value: str) -> str:
    """Validate one explicit supplied-data provenance reference."""
    if not is_of_type(value, str) or not value or value != value.strip():
        raise ValueError(
            "source_reference must be non-empty text without surrounding whitespace."
        )
    return value


AUTODOCK4_VDW_HBOND_DESOLV_ENERGY = FeatureTerm(
    feature_id="autodock4_vdw_hbond_desolv_energy",
    name="AutoDock4 vdW + H-bond + desolvation energy",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="kcal/mol",
    description=(
        "AutoDock4 van der Waals, hydrogen-bond, and desolvation energy term."
    ),
)
AUTODOCK4_ELECTROSTATIC_ENERGY = FeatureTerm(
    feature_id="autodock4_electrostatic_energy",
    name="AutoDock4 electrostatic energy",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="kcal/mol",
    description="AutoDock4 electrostatic interaction energy term.",
)
AUTODOCK4_TORSIONAL_FREE_ENERGY = FeatureTerm(
    feature_id="autodock4_torsional_free_energy",
    name="AutoDock4 torsional free energy",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="kcal/mol",
    description="AutoDock4 torsional free-energy contribution.",
)
AUTODOCK4_FINAL_TOTAL_INTERNAL_ENERGY = FeatureTerm(
    feature_id="autodock4_final_total_internal_energy",
    name="AutoDock4 final total internal energy",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    unit="kcal/mol",
    description="AutoDock4 final total internal-energy contribution.",
)

AUTODOCK4_FOUNDATION4_V1 = FeatureSchema(
    schema_id="autodock4_foundation4_v1",
    family=FeatureFamily.RECEPTOR_DEPENDENT,
    terms=(
        AUTODOCK4_VDW_HBOND_DESOLV_ENERGY,
        AUTODOCK4_ELECTROSTATIC_ENERGY,
        AUTODOCK4_TORSIONAL_FREE_ENERGY,
        AUTODOCK4_FINAL_TOTAL_INTERNAL_ENERGY,
    ),
    purpose=(
        "Four receptor-dependent AutoDock4 energy contributions used by the "
        "Mohammadi et al. ensemble-docking representation, in paper order."
    ),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class FoundationLigandValues:
    """Eight supplied ligand properties in the foundation-paper vocabulary."""

    molecular_weight: float
    alogp: float
    polar_surface_area: float
    hydrogen_bond_acceptor_count: int
    hydrogen_bond_donor_count: int
    rotatable_bond_count: int
    aromatic_ring_count: int
    heavy_atom_count: int

    def __post_init__(self) -> None:
        """Validate continuous quantities and non-negative count descriptors."""
        tuple(
            map(
                lambda item: _finite_number(*item),
                (
                    ("molecular_weight", self.molecular_weight),
                    ("alogp", self.alogp),
                    ("polar_surface_area", self.polar_surface_area),
                ),
            )
        )
        tuple(
            map(
                lambda item: _nonnegative_count(*item),
                (
                    (
                        "hydrogen_bond_acceptor_count",
                        self.hydrogen_bond_acceptor_count,
                    ),
                    (
                        "hydrogen_bond_donor_count",
                        self.hydrogen_bond_donor_count,
                    ),
                    ("rotatable_bond_count", self.rotatable_bond_count),
                    ("aromatic_ring_count", self.aromatic_ring_count),
                    ("heavy_atom_count", self.heavy_atom_count),
                ),
            )
        )

    @property
    def ordered_values(self) -> tuple[int | float, ...]:
        """Return values in the exact ``foundation8_v1`` schema order."""
        return (
            self.molecular_weight,
            self.alogp,
            self.polar_surface_area,
            self.hydrogen_bond_acceptor_count,
            self.hydrogen_bond_donor_count,
            self.rotatable_bond_count,
            self.aromatic_ring_count,
            self.heavy_atom_count,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FoundationReceptorValues:
    """Four supplied receptor-dependent AutoDock4 contributions."""

    vdw_hbond_desolv_energy: float
    electrostatic_energy: float
    torsional_free_energy: float
    final_total_internal_energy: float

    def __post_init__(self) -> None:
        """Validate every supplied energy as a finite source value."""
        tuple(
            map(
                lambda item: _finite_number(*item),
                (
                    (
                        "vdw_hbond_desolv_energy",
                        self.vdw_hbond_desolv_energy,
                    ),
                    ("electrostatic_energy", self.electrostatic_energy),
                    ("torsional_free_energy", self.torsional_free_energy),
                    (
                        "final_total_internal_energy",
                        self.final_total_internal_energy,
                    ),
                ),
            )
        )

    @property
    def ordered_values(self) -> tuple[float, float, float, float]:
        """Return values in the published VHD, ELC, TOR, INT order."""
        return (
            self.vdw_hbond_desolv_energy,
            self.electrostatic_energy,
            self.torsional_free_energy,
            self.final_total_internal_energy,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FoundationReceptorRecord:
    """One resolved receptor state plus supplied foundation energy values."""

    receptor_state: ReceptorStateIdentity
    values: FoundationReceptorValues

    def __post_init__(self) -> None:
        """Require explicit receptor identity and typed supplied values."""
        if not is_of_type(self.receptor_state, ReceptorStateIdentity):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")
        if not is_of_type(self.values, FoundationReceptorValues):
            raise ValueError("values must be FoundationReceptorValues.")


def project_supplied_foundation_ligand(
    *,
    compound: CompoundIdentity,
    values: FoundationLigandValues,
    source_reference: str,
) -> LigandFeatureVector:
    """Project supplied ligand evidence without recomputing descriptors."""
    if not is_of_type(values, FoundationLigandValues):
        raise FeatureProjectionError("values must be FoundationLigandValues.")

    try:
        return LigandFeatureVector(
            compound=compound,
            schema=FOUNDATION8_V1,
            values=values.ordered_values,
            provenance=RepresentationProvenance(
                source_kind=FeatureSourceKind.SUPPLIED_DATA,
                method_id="foundation8_supplied_v1",
                source_reference=_source_reference(source_reference),
            ),
        )
    except ValueError as exc:
        raise FeatureProjectionError(
            f"Supplied foundation ligand values could not be projected: {exc}"
        ) from exc


def project_supplied_foundation_receptor(
    *,
    compound: CompoundIdentity,
    receptor_state: ReceptorStateIdentity,
    values: FoundationReceptorValues,
    source_reference: str,
) -> ReceptorFeatureVector:
    """Project supplied receptor evidence into the foundation structural schema."""
    if not is_of_type(values, FoundationReceptorValues):
        raise FeatureProjectionError("values must be FoundationReceptorValues.")

    try:
        return ReceptorFeatureVector(
            compound=compound,
            receptor_state=receptor_state,
            schema=AUTODOCK4_FOUNDATION4_V1,
            values=values.ordered_values,
            provenance=RepresentationProvenance(
                source_kind=FeatureSourceKind.SUPPLIED_DATA,
                method_id="autodock4_foundation4_supplied_v1",
                source_reference=_source_reference(source_reference),
            ),
        )
    except ValueError as exc:
        raise FeatureProjectionError(
            f"Supplied foundation receptor values could not be projected: {exc}"
        ) from exc


def project_supplied_foundation_representation(
    *,
    compound: CompoundIdentity,
    ligand_values: FoundationLigandValues,
    receptor_records: tuple[FoundationReceptorRecord, ...],
    source_reference: str,
) -> CompoundFeatureRepresentation:
    """Project supplied ligand and receptor evidence for one compound."""
    if not is_of_type(receptor_records, tuple):
        raise FeatureProjectionError("receptor_records must be a tuple.")
    if not all(
        map(
            lambda record: is_of_type(record, FoundationReceptorRecord),
            receptor_records,
        )
    ):
        raise FeatureProjectionError(
            "Every receptor_records item must be a FoundationReceptorRecord."
        )

    ligand = project_supplied_foundation_ligand(
        compound=compound,
        values=ligand_values,
        source_reference=source_reference,
    )
    receptors = tuple(
        map(
            lambda record: project_supplied_foundation_receptor(
                compound=compound,
                receptor_state=record.receptor_state,
                values=record.values,
                source_reference=source_reference,
            ),
            receptor_records,
        )
    )

    try:
        return CompoundFeatureRepresentation(
            compound=compound,
            ligand=ligand,
            receptor_features=receptors,
        )
    except ValueError as exc:
        raise FeatureProjectionError(
            f"Supplied foundation representation is inconsistent: {exc}"
        ) from exc
