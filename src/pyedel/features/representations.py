"""Typed scientific contracts for ligand and receptor feature representations."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import StrEnum

from pyedel.data.compounds import CompoundIdentity
from pyedel.features._validation import is_of_type
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "ATOM_STEREOCENTER_COUNT",
    "ALOGP",
    "AROMATIC_RING_COUNT",
    "CompoundFeatureRepresentation",
    "EARLY_FUSION_COORDINATE_SEPARATOR",
    "ESTATE_VSA1",
    "FORMAL_CHARGE",
    "FOUNDATION8_V1",
    "FeatureFamily",
    "FeatureSchema",
    "FeatureSourceKind",
    "FeatureTerm",
    "FeatureValue",
    "FlattenedFeatureVector",
    "FRACTION_CSP3",
    "HEAVY_ATOM_COUNT",
    "HYDROGEN_BOND_ACCEPTOR_COUNT",
    "HYDROGEN_BOND_DONOR_COUNT",
    "LEGACY14_V1",
    "LigandFeatureCoordinate",
    "LigandFeatureVector",
    "MOLECULAR_WEIGHT",
    "MOLAR_REFRACTIVITY",
    "POLAR_SURFACE_AREA",
    "ROTATABLE_BOND_COUNT",
    "RING_COUNT",
    "RepresentationProvenance",
    "ReceptorFeatureCoordinate",
    "ReceptorFeatureVector",
    "build_early_fusion_view",
    "build_ligand_only_view",
    "build_receptor_expert_views",
    "select_receptor_subspace",
]


_FEATURE_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_SCHEMA_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*_v[1-9][0-9]*")
_METHOD_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
EARLY_FUSION_COORDINATE_SEPARATOR = "::"


type FeatureValue = int | float


class FeatureFamily(StrEnum):
    """Scientific information family represented by a feature term."""

    LIGAND_ONLY = "ligand_only"
    RECEPTOR_DEPENDENT = "receptor_dependent"


class FeatureSourceKind(StrEnum):
    """High-level provenance category for one generated representation."""

    SUPPLIED_DATA = "supplied_data"
    COMPUTED = "computed"
    DOCKING_RESULT = "docking_result"


def _clean_text(field_name: str, value: str) -> str:
    """Validate and return source-faithful non-empty text."""
    if not is_of_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")

    return value


def _optional_clean_text(
    field_name: str,
    value: str | None,
) -> str | None:
    """Validate optional source-faithful text."""
    if value is None:
        return None

    return _clean_text(field_name, value)


def _validate_feature_value(
    field_name: str,
    value: FeatureValue,
) -> None:
    """Validate one finite non-boolean numerical feature value."""
    if isinstance(value, bool) or not is_of_type(value, (int, float)):
        raise ValueError(f"{field_name} must be an int or float and must not be bool.")

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{field_name} must be finite.")


@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureTerm:
    """Stable scientific identity and semantics of one feature."""

    feature_id: str
    name: str
    family: FeatureFamily
    unit: str
    description: str

    def __post_init__(self) -> None:
        """Validate stable identity, family, unit, and description."""
        _clean_text("feature_id", self.feature_id)
        if _FEATURE_ID_PATTERN.fullmatch(self.feature_id) is None:
            raise ValueError(
                "feature_id must use lowercase letters, digits, and "
                "underscores and must start with a letter."
            )

        _clean_text("name", self.name)
        if not is_of_type(self.family, FeatureFamily):
            raise ValueError("family must be a FeatureFamily.")
        _clean_text("unit", self.unit)
        _clean_text("description", self.description)


@dataclass(frozen=True, slots=True, kw_only=True)
class FeatureSchema:
    """Ordered immutable vocabulary for one feature-representation family."""

    schema_id: str
    family: FeatureFamily
    terms: tuple[FeatureTerm, ...]
    purpose: str

    def __post_init__(self) -> None:
        """Validate schema identity, ordered terms, and family consistency."""
        _clean_text("schema_id", self.schema_id)
        if _SCHEMA_ID_PATTERN.fullmatch(self.schema_id) is None:
            raise ValueError(
                "schema_id must use the form <lowercase_name>_v<positive_version>."
            )

        if not is_of_type(self.family, FeatureFamily):
            raise ValueError("family must be a FeatureFamily.")

        if not is_of_type(self.terms, tuple):
            raise ValueError("terms must be a tuple.")

        if not self.terms:
            raise ValueError("terms must not be empty.")

        if not all(map(lambda term: is_of_type(term, FeatureTerm), self.terms)):
            raise ValueError("Every terms item must be a FeatureTerm.")

        if not all(map(lambda term: term.family is self.family, self.terms)):
            raise ValueError("Every feature term must belong to the schema family.")

        feature_ids = tuple(map(lambda term: term.feature_id, self.terms))
        if len(set(feature_ids)) != len(feature_ids):
            raise ValueError("terms must not contain duplicate feature IDs.")

        feature_names = tuple(map(lambda term: term.name.casefold(), self.terms))
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("terms must not contain duplicate feature names.")

        _clean_text("purpose", self.purpose)


@dataclass(frozen=True, slots=True, kw_only=True)
class RepresentationProvenance:
    """Engine-neutral provenance for one generated feature representation."""

    source_kind: FeatureSourceKind
    method_id: str
    source_reference: str | None = None
    execution_id: str | None = None
    result_id: str | None = None
    pose_selection_policy: str | None = None

    def __post_init__(self) -> None:
        """Validate source category and docking-specific lineage semantics."""
        if not is_of_type(self.source_kind, FeatureSourceKind):
            raise ValueError("source_kind must be a FeatureSourceKind.")

        _clean_text("method_id", self.method_id)
        if _METHOD_ID_PATTERN.fullmatch(self.method_id) is None:
            raise ValueError(
                "method_id must use lowercase letters, digits, and "
                "underscores and must start with a letter."
            )

        _optional_clean_text("source_reference", self.source_reference)
        _optional_clean_text("execution_id", self.execution_id)
        _optional_clean_text("result_id", self.result_id)
        _optional_clean_text(
            "pose_selection_policy",
            self.pose_selection_policy,
        )

        docking_fields = (
            self.execution_id,
            self.result_id,
            self.pose_selection_policy,
        )

        if self.source_kind is FeatureSourceKind.DOCKING_RESULT:
            if any(map(lambda value: value is None, docking_fields)):
                raise ValueError(
                    "Docking-result provenance requires execution_id, "
                    "result_id, and pose_selection_policy."
                )
        elif any(map(lambda value: value is not None, docking_fields)):
            raise ValueError(
                "Docking-specific provenance fields require source_kind=docking_result."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class LigandFeatureVector:
    """Receptor-independent features for one identified compound."""

    compound: CompoundIdentity
    schema: FeatureSchema
    values: tuple[FeatureValue, ...]
    provenance: RepresentationProvenance

    def __post_init__(self) -> None:
        """Validate compound, ligand-only schema, values, and provenance."""
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")

        if not is_of_type(self.schema, FeatureSchema):
            raise ValueError("schema must be a FeatureSchema.")

        if self.schema.family is not FeatureFamily.LIGAND_ONLY:
            raise ValueError("LigandFeatureVector requires a ligand-only schema.")

        _validate_values(self.schema, self.values)

        if not is_of_type(self.provenance, RepresentationProvenance):
            raise ValueError("provenance must be a RepresentationProvenance.")

        if self.provenance.source_kind is FeatureSourceKind.DOCKING_RESULT:
            raise ValueError(
                "Ligand-only features must not use docking-result provenance."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorFeatureVector:
    """Receptor-dependent features for one compound and receptor state."""

    compound: CompoundIdentity
    receptor_state: ReceptorStateIdentity
    schema: FeatureSchema
    values: tuple[FeatureValue, ...]
    provenance: RepresentationProvenance

    def __post_init__(self) -> None:
        """Validate compound, receptor state, structural schema, and values."""
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")

        if not is_of_type(self.receptor_state, ReceptorStateIdentity):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")

        if not is_of_type(self.schema, FeatureSchema):
            raise ValueError("schema must be a FeatureSchema.")

        if self.schema.family is not FeatureFamily.RECEPTOR_DEPENDENT:
            raise ValueError(
                "ReceptorFeatureVector requires a receptor-dependent schema."
            )

        _validate_values(self.schema, self.values)

        if not is_of_type(self.provenance, RepresentationProvenance):
            raise ValueError("provenance must be a RepresentationProvenance.")


def _validate_values(
    schema: FeatureSchema,
    values: tuple[FeatureValue, ...],
) -> None:
    """Validate an immutable feature vector against its ordered schema."""
    if not is_of_type(values, tuple):
        raise ValueError("values must be a tuple.")

    if len(values) != len(schema.terms):
        raise ValueError("values length must match the number of schema terms.")

    for index, value in enumerate(values):
        _validate_feature_value(f"values[{index}]", value)


@dataclass(frozen=True, slots=True, kw_only=True)
class CompoundFeatureRepresentation:
    """Lossless ligand plus receptor-resolved evidence for one compound."""

    compound: CompoundIdentity
    ligand: LigandFeatureVector
    receptor_features: tuple[ReceptorFeatureVector, ...] = ()

    def __post_init__(self) -> None:
        """Validate compound consistency, receptor uniqueness, and schema."""
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")

        if not is_of_type(self.ligand, LigandFeatureVector):
            raise ValueError("ligand must be a LigandFeatureVector.")

        if self.ligand.compound != self.compound:
            raise ValueError("ligand compound must match representation compound.")

        if not is_of_type(self.receptor_features, tuple):
            raise ValueError("receptor_features must be a tuple.")

        if not all(
            map(
                lambda vector: is_of_type(vector, ReceptorFeatureVector),
                self.receptor_features,
            )
        ):
            raise ValueError(
                "Every receptor_features item must be a ReceptorFeatureVector."
            )

        if not all(
            map(
                lambda vector: vector.compound == self.compound,
                self.receptor_features,
            )
        ):
            raise ValueError(
                "Every receptor feature vector must reference the "
                "representation compound."
            )

        receptor_ids = tuple(
            map(
                lambda vector: vector.receptor_state.receptor_state_id,
                self.receptor_features,
            )
        )
        if len(set(receptor_ids)) != len(receptor_ids):
            raise ValueError(
                "receptor_features must not contain duplicate receptor states."
            )

        if self.receptor_features:
            structural_schema = self.receptor_features[0].schema
            if not all(
                map(
                    lambda vector: vector.schema == structural_schema,
                    self.receptor_features,
                )
            ):
                raise ValueError(
                    "All receptor feature vectors in one representation "
                    "must use the same structural schema."
                )


@dataclass(frozen=True, slots=True, kw_only=True)
class LigandFeatureCoordinate:
    """Flattened coordinate that retains ligand feature-schema identity."""

    schema_id: str
    term: FeatureTerm

    def __post_init__(self) -> None:
        """Validate ligand coordinate semantics."""
        _clean_text("schema_id", self.schema_id)
        if not is_of_type(self.term, FeatureTerm):
            raise ValueError("term must be a FeatureTerm.")
        if self.term.family is not FeatureFamily.LIGAND_ONLY:
            raise ValueError("LigandFeatureCoordinate requires a ligand-only term.")

    @property
    def coordinate_id(self) -> str:
        """Return the stable flattened coordinate identifier."""
        return EARLY_FUSION_COORDINATE_SEPARATOR.join(
            ("ligand", self.schema_id, self.term.feature_id)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorFeatureCoordinate:
    """Flattened coordinate retaining receptor and schema identity."""

    receptor_state: ReceptorStateIdentity
    schema_id: str
    term: FeatureTerm

    def __post_init__(self) -> None:
        """Validate receptor-resolved coordinate semantics."""
        if not is_of_type(self.receptor_state, ReceptorStateIdentity):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")

        _clean_text("schema_id", self.schema_id)
        if not is_of_type(self.term, FeatureTerm):
            raise ValueError("term must be a FeatureTerm.")
        if self.term.family is not FeatureFamily.RECEPTOR_DEPENDENT:
            raise ValueError(
                "ReceptorFeatureCoordinate requires a receptor-dependent term."
            )

    @property
    def coordinate_id(self) -> str:
        """Return the stable flattened coordinate identifier."""
        return EARLY_FUSION_COORDINATE_SEPARATOR.join(
            (
                self.receptor_state.receptor_state_id,
                self.schema_id,
                self.term.feature_id,
            )
        )


type FeatureCoordinate = LigandFeatureCoordinate | ReceptorFeatureCoordinate


@dataclass(frozen=True, slots=True, kw_only=True)
class FlattenedFeatureVector:
    """Deterministic typed view suitable for later matrix materialization."""

    compound: CompoundIdentity
    coordinates: tuple[FeatureCoordinate, ...]
    values: tuple[FeatureValue, ...]

    def __post_init__(self) -> None:
        """Validate coordinate/value alignment and coordinate uniqueness."""
        if not is_of_type(self.compound, CompoundIdentity):
            raise ValueError("compound must be a CompoundIdentity.")

        if not is_of_type(self.coordinates, tuple):
            raise ValueError("coordinates must be a tuple.")

        if not all(
            map(
                lambda coordinate: is_of_type(
                    coordinate,
                    (LigandFeatureCoordinate, ReceptorFeatureCoordinate),
                ),
                self.coordinates,
            )
        ):
            raise ValueError(
                "Every coordinates item must be a typed feature coordinate."
            )

        if not is_of_type(self.values, tuple):
            raise ValueError("values must be a tuple.")

        if len(self.coordinates) != len(self.values):
            raise ValueError("coordinates and values must have the same length.")

        coordinate_ids = tuple(
            map(lambda coordinate: coordinate.coordinate_id, self.coordinates)
        )
        if len(set(coordinate_ids)) != len(coordinate_ids):
            raise ValueError("coordinates must not contain duplicate coordinate IDs.")

        for index, value in enumerate(self.values):
            _validate_feature_value(f"values[{index}]", value)


MOLECULAR_WEIGHT = FeatureTerm(
    feature_id="molecular_weight",
    name="Molecular weight",
    family=FeatureFamily.LIGAND_ONLY,
    unit="g/mol",
    description="Molecular weight of the ligand representation.",
)
ALOGP = FeatureTerm(
    feature_id="alogp",
    name="AlogP",
    family=FeatureFamily.LIGAND_ONLY,
    unit="1",
    description="LogP-style ligand lipophilicity estimate.",
)
POLAR_SURFACE_AREA = FeatureTerm(
    feature_id="polar_surface_area",
    name="Polar surface area",
    family=FeatureFamily.LIGAND_ONLY,
    unit="angstrom^2",
    description="Ligand polar surface-area descriptor.",
)
HYDROGEN_BOND_ACCEPTOR_COUNT = FeatureTerm(
    feature_id="hydrogen_bond_acceptor_count",
    name="Hydrogen-bond acceptor count",
    family=FeatureFamily.LIGAND_ONLY,
    unit="count",
    description="Number of ligand hydrogen-bond acceptors.",
)
HYDROGEN_BOND_DONOR_COUNT = FeatureTerm(
    feature_id="hydrogen_bond_donor_count",
    name="Hydrogen-bond donor count",
    family=FeatureFamily.LIGAND_ONLY,
    unit="count",
    description="Number of ligand hydrogen-bond donors.",
)
ROTATABLE_BOND_COUNT = FeatureTerm(
    feature_id="rotatable_bond_count",
    name="Rotatable-bond count",
    family=FeatureFamily.LIGAND_ONLY,
    unit="count",
    description="Number of ligand rotatable bonds.",
)
AROMATIC_RING_COUNT = FeatureTerm(
    feature_id="aromatic_ring_count",
    name="Aromatic-ring count",
    family=FeatureFamily.LIGAND_ONLY,
    unit="count",
    description="Number of ligand aromatic rings.",
)
HEAVY_ATOM_COUNT = FeatureTerm(
    feature_id="heavy_atom_count",
    name="Heavy-atom count",
    family=FeatureFamily.LIGAND_ONLY,
    unit="count",
    description="Number of non-hydrogen atoms in the ligand.",
)
MOLAR_REFRACTIVITY = FeatureTerm(
    feature_id="molar_refractivity",
    name="Molar refractivity",
    family=FeatureFamily.LIGAND_ONLY,
    unit="cm^3/mol",
    description="Ligand molar-refractivity descriptor.",
)
FORMAL_CHARGE = FeatureTerm(
    feature_id="formal_charge",
    name="Formal charge",
    family=FeatureFamily.LIGAND_ONLY,
    unit="e",
    description="Net formal charge of the ligand representation.",
)
RING_COUNT = FeatureTerm(
    feature_id="ring_count",
    name="Ring count",
    family=FeatureFamily.LIGAND_ONLY,
    unit="count",
    description="Total number of ligand rings.",
)
FRACTION_CSP3 = FeatureTerm(
    feature_id="fraction_csp3",
    name="Fraction Csp3",
    family=FeatureFamily.LIGAND_ONLY,
    unit="1",
    description="Fraction of ligand carbon atoms that are sp3 hybridized.",
)
ESTATE_VSA1 = FeatureTerm(
    feature_id="estate_vsa1",
    name="EState VSA1",
    family=FeatureFamily.LIGAND_ONLY,
    unit="angstrom^2",
    description=(
        "First EState-VSA surface-area bin preserved for historical "
        "PyEDEL compatibility."
    ),
)
ATOM_STEREOCENTER_COUNT = FeatureTerm(
    feature_id="atom_stereocenter_count",
    name="Atom stereocenter count",
    family=FeatureFamily.LIGAND_ONLY,
    unit="count",
    description="Number of atomic stereocenters represented for the ligand.",
)


FOUNDATION8_V1 = FeatureSchema(
    schema_id="foundation8_v1",
    family=FeatureFamily.LIGAND_ONLY,
    terms=(
        MOLECULAR_WEIGHT,
        ALOGP,
        POLAR_SURFACE_AREA,
        HYDROGEN_BOND_ACCEPTOR_COUNT,
        HYDROGEN_BOND_DONOR_COUNT,
        ROTATABLE_BOND_COUNT,
        AROMATIC_RING_COUNT,
        HEAVY_ATOM_COUNT,
    ),
    purpose=(
        "Ligand-only feature vocabulary used to reproduce the eight "
        "receptor-independent molecular properties reported by "
        "Mohammadi et al."
    ),
)


LEGACY14_V1 = FeatureSchema(
    schema_id="legacy14_v1",
    family=FeatureFamily.LIGAND_ONLY,
    terms=(
        MOLECULAR_WEIGHT,
        POLAR_SURFACE_AREA,
        HYDROGEN_BOND_ACCEPTOR_COUNT,
        HYDROGEN_BOND_DONOR_COUNT,
        ALOGP,
        ROTATABLE_BOND_COUNT,
        AROMATIC_RING_COUNT,
        HEAVY_ATOM_COUNT,
        MOLAR_REFRACTIVITY,
        FORMAL_CHARGE,
        RING_COUNT,
        FRACTION_CSP3,
        ESTATE_VSA1,
        ATOM_STEREOCENTER_COUNT,
    ),
    purpose=(
        "Historical fourteen-feature PyEDEL ligand vocabulary retained "
        "for exact legacy continuity."
    ),
)


def _ligand_coordinates(
    vector: LigandFeatureVector,
) -> tuple[LigandFeatureCoordinate, ...]:
    """Return ordered coordinates for one ligand-only vector."""
    return tuple(
        map(
            lambda term: LigandFeatureCoordinate(
                schema_id=vector.schema.schema_id,
                term=term,
            ),
            vector.schema.terms,
        )
    )


def _receptor_coordinates(
    vector: ReceptorFeatureVector,
) -> tuple[ReceptorFeatureCoordinate, ...]:
    """Return ordered coordinates for one receptor-resolved vector."""
    return tuple(
        map(
            lambda term: ReceptorFeatureCoordinate(
                receptor_state=vector.receptor_state,
                schema_id=vector.schema.schema_id,
                term=term,
            ),
            vector.schema.terms,
        )
    )


def build_ligand_only_view(
    representation: CompoundFeatureRepresentation,
) -> FlattenedFeatureVector:
    """Build a deterministic ligand-only view without altering evidence."""
    return FlattenedFeatureVector(
        compound=representation.compound,
        coordinates=_ligand_coordinates(representation.ligand),
        values=representation.ligand.values,
    )


def build_early_fusion_view(
    representation: CompoundFeatureRepresentation,
) -> FlattenedFeatureVector:
    """Flatten ligand then receptor-resolved evidence in explicit order."""
    receptor_coordinates = tuple(
        coordinate
        for vector in representation.receptor_features
        for coordinate in _receptor_coordinates(vector)
    )
    receptor_values = tuple(
        value for vector in representation.receptor_features for value in vector.values
    )

    return FlattenedFeatureVector(
        compound=representation.compound,
        coordinates=(
            *_ligand_coordinates(representation.ligand),
            *receptor_coordinates,
        ),
        values=(
            *representation.ligand.values,
            *receptor_values,
        ),
    )


def build_receptor_expert_views(
    representation: CompoundFeatureRepresentation,
) -> tuple[FlattenedFeatureVector, ...]:
    """Build one ligand-plus-one-receptor view per receptor state."""
    return tuple(
        map(
            lambda receptor_vector: build_early_fusion_view(
                CompoundFeatureRepresentation(
                    compound=representation.compound,
                    ligand=representation.ligand,
                    receptor_features=(receptor_vector,),
                )
            ),
            representation.receptor_features,
        )
    )


def select_receptor_subspace(
    representation: CompoundFeatureRepresentation,
    receptor_state_ids: tuple[str, ...],
) -> CompoundFeatureRepresentation:
    """Return an explicit receptor subset in the caller-provided order."""
    if not is_of_type(receptor_state_ids, tuple):
        raise ValueError("receptor_state_ids must be a tuple.")

    if len(set(receptor_state_ids)) != len(receptor_state_ids):
        raise ValueError("receptor_state_ids must not contain duplicates.")

    for receptor_state_id in receptor_state_ids:
        _clean_text("receptor_state_id", receptor_state_id)

    by_id = {
        vector.receptor_state.receptor_state_id: vector
        for vector in representation.receptor_features
    }

    missing = tuple(
        filter(
            lambda receptor_state_id: receptor_state_id not in by_id,
            receptor_state_ids,
        )
    )
    if missing:
        raise ValueError("Unknown receptor_state_ids requested: " + ", ".join(missing))

    return CompoundFeatureRepresentation(
        compound=representation.compound,
        ligand=representation.ligand,
        receptor_features=tuple(map(by_id.__getitem__, receptor_state_ids)),
    )
