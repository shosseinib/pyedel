"""Pure versioned JSON codec for immutable run manifests."""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import cast

from pyedel._validation import is_of_type
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    AminoAcidSubstitution,
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
    TargetSequenceSegment,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingEngineIdentity,
    DockingExecutionFailure,
    DockingExecutionOutcome,
    DockingExecutionProvenance,
    DockingExecutionSuccess,
    DockingFailure,
    DockingFailureCategory,
    DockingFailureStage,
    ExecutionParameter,
    ExecutionParameterScalar,
    InputArtifactDigest,
    OutputArtifactDigest,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    CoordinateLengthUnit,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.results import (
    DockingPoseResult,
    DockingResultIdentity,
    DockingScore,
    DockingScoreTerm,
    PoseMetric,
    PoseMetricTerm,
    ScoreDirection,
)
from pyedel.receptors.states import (
    BoundComponent,
    BoundComponentRole,
    ModificationState,
    ReceptorStateAnnotation,
    ReceptorStateIdentity,
    ResidueModification,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.runs import RunIdentity, RunManifest


__all__ = [
    "RunManifestFormatError",
    "parse_run_manifest",
    "render_run_manifest",
]


_RUN_MANIFEST_SCHEMA_VERSION = 1


type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]
type JsonObject = dict[str, JsonValue]


class RunManifestFormatError(ValueError):
    """Raised when persisted run-manifest content is structurally invalid."""


def _strict_json_object(
    pairs: list[tuple[str, JsonValue]],
) -> JsonObject:
    """Build one JSON object while rejecting duplicate member names."""
    result: JsonObject = {}
    for key, value in pairs:
        if key in result:
            raise RunManifestFormatError(f"Duplicate JSON object key: {key!r}.")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> JsonValue:
    """Reject non-standard NaN and infinity JSON constants."""
    raise RunManifestFormatError(f"Non-finite JSON constant is not permitted: {value}.")


def _json_object(field_name: str, value: JsonValue) -> JsonObject:
    """Require a JSON object."""
    if not isinstance(value, dict):
        raise RunManifestFormatError(f"{field_name} must be a JSON object.")
    return value


def _json_array(field_name: str, value: JsonValue) -> list[JsonValue]:
    """Require a JSON array."""
    if not isinstance(value, list):
        raise RunManifestFormatError(f"{field_name} must be a JSON array.")
    return value


def _json_string(field_name: str, value: JsonValue) -> str:
    """Require a JSON string."""
    if not isinstance(value, str):
        raise RunManifestFormatError(f"{field_name} must be a JSON string.")
    return value


def _json_optional_string(
    field_name: str,
    value: JsonValue,
) -> str | None:
    """Require a JSON string or null."""
    if value is None:
        return None
    return _json_string(field_name, value)


def _json_integer(field_name: str, value: JsonValue) -> int:
    """Require a JSON integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise RunManifestFormatError(f"{field_name} must be a JSON integer.")
    return value


def _json_optional_integer(
    field_name: str,
    value: JsonValue,
) -> int | None:
    """Require a JSON integer or null."""
    if value is None:
        return None
    return _json_integer(field_name, value)


def _json_number(field_name: str, value: JsonValue) -> float:
    """Require one finite real-valued JSON number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RunManifestFormatError(f"{field_name} must be a finite JSON number.")
    number = float(value)
    if not math.isfinite(number):
        raise RunManifestFormatError(f"{field_name} must be a finite JSON number.")
    return number


def _require_keys(
    field_name: str,
    value: JsonObject,
    expected: frozenset[str],
) -> None:
    """Require an exact JSON-object schema at one nested boundary."""
    observed = frozenset(value)
    missing = sorted(expected - observed)
    unexpected = sorted(observed - expected)
    if not missing and not unexpected:
        return

    details: list[str] = []
    if missing:
        details.append(f"missing keys: {', '.join(missing)}")
    if unexpected:
        details.append(f"unexpected keys: {', '.join(unexpected)}")
    raise RunManifestFormatError(
        f"{field_name} has an invalid schema ({'; '.join(details)})."
    )


def _external_identifier_to_json(
    identifier: ExternalIdentifier,
) -> JsonObject:
    return {
        "namespace": identifier.namespace,
        "value": identifier.value,
    }


def _external_identifier_from_json(
    field_name: str,
    value: JsonValue,
) -> ExternalIdentifier:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"namespace", "value"}),
    )
    return ExternalIdentifier(
        namespace=_json_string(f"{field_name}.namespace", obj["namespace"]),
        value=_json_string(f"{field_name}.value", obj["value"]),
    )


def _organism_to_json(organism: OrganismIdentity) -> JsonObject:
    return {
        "taxonomy_id": organism.taxonomy_id,
        "scientific_name": organism.scientific_name,
    }


def _organism_from_json(
    field_name: str,
    value: JsonValue,
) -> OrganismIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"taxonomy_id", "scientific_name"}),
    )
    return OrganismIdentity(
        taxonomy_id=_json_integer(
            f"{field_name}.taxonomy_id",
            obj["taxonomy_id"],
        ),
        scientific_name=_json_string(
            f"{field_name}.scientific_name",
            obj["scientific_name"],
        ),
    )


def _target_to_json(target: TargetIdentity) -> JsonObject:
    preferred = target.preferred_external_identifier
    return {
        "target_id": target.target_id,
        "canonical_name": target.canonical_name,
        "protein_name": target.protein_name,
        "organism": _organism_to_json(target.organism),
        "preferred_external_identifier": (
            None if preferred is None else _external_identifier_to_json(preferred)
        ),
        "external_identifiers": [
            _external_identifier_to_json(identifier)
            for identifier in target.external_identifiers
        ],
    }


def _target_from_json(field_name: str, value: JsonValue) -> TargetIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset(
            {
                "target_id",
                "canonical_name",
                "protein_name",
                "organism",
                "preferred_external_identifier",
                "external_identifiers",
            }
        ),
    )
    preferred_value = obj["preferred_external_identifier"]
    return TargetIdentity(
        target_id=_json_string(f"{field_name}.target_id", obj["target_id"]),
        canonical_name=_json_string(
            f"{field_name}.canonical_name",
            obj["canonical_name"],
        ),
        protein_name=_json_string(
            f"{field_name}.protein_name",
            obj["protein_name"],
        ),
        organism=_organism_from_json(
            f"{field_name}.organism",
            obj["organism"],
        ),
        preferred_external_identifier=(
            None
            if preferred_value is None
            else _external_identifier_from_json(
                f"{field_name}.preferred_external_identifier",
                preferred_value,
            )
        ),
        external_identifiers=tuple(
            _external_identifier_from_json(
                f"{field_name}.external_identifiers item",
                item,
            )
            for item in _json_array(
                f"{field_name}.external_identifiers",
                obj["external_identifiers"],
            )
        ),
    )


def _compound_to_json(compound: CompoundIdentity) -> JsonObject:
    preferred = compound.preferred_external_identifier
    return {
        "compound_id": compound.compound_id,
        "preferred_name": compound.preferred_name,
        "preferred_external_identifier": (
            None if preferred is None else _external_identifier_to_json(preferred)
        ),
        "external_identifiers": [
            _external_identifier_to_json(identifier)
            for identifier in compound.external_identifiers
        ],
    }


def _compound_from_json(
    field_name: str,
    value: JsonValue,
) -> CompoundIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset(
            {
                "compound_id",
                "preferred_name",
                "preferred_external_identifier",
                "external_identifiers",
            }
        ),
    )
    preferred_value = obj["preferred_external_identifier"]
    return CompoundIdentity(
        compound_id=_json_string(
            f"{field_name}.compound_id",
            obj["compound_id"],
        ),
        preferred_name=_json_optional_string(
            f"{field_name}.preferred_name",
            obj["preferred_name"],
        ),
        preferred_external_identifier=(
            None
            if preferred_value is None
            else _external_identifier_from_json(
                f"{field_name}.preferred_external_identifier",
                preferred_value,
            )
        ),
        external_identifiers=tuple(
            _external_identifier_from_json(
                f"{field_name}.external_identifiers item",
                item,
            )
            for item in _json_array(
                f"{field_name}.external_identifiers",
                obj["external_identifiers"],
            )
        ),
    )


def _segment_to_json(segment: TargetSequenceSegment) -> JsonObject:
    return {"start": segment.start, "end": segment.end}


def _segment_from_json(
    field_name: str,
    value: JsonValue,
) -> TargetSequenceSegment:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"start", "end"}))
    return TargetSequenceSegment(
        start=_json_integer(f"{field_name}.start", obj["start"]),
        end=_json_integer(f"{field_name}.end", obj["end"]),
    )


def _substitution_to_json(
    substitution: AminoAcidSubstitution,
) -> JsonObject:
    return {
        "position": substitution.position,
        "reference_residue": substitution.reference_residue,
        "alternate_residue": substitution.alternate_residue,
    }


def _substitution_from_json(
    field_name: str,
    value: JsonValue,
) -> AminoAcidSubstitution:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"position", "reference_residue", "alternate_residue"}),
    )
    return AminoAcidSubstitution(
        position=_json_integer(
            f"{field_name}.position",
            obj["position"],
        ),
        reference_residue=_json_string(
            f"{field_name}.reference_residue",
            obj["reference_residue"],
        ),
        alternate_residue=_json_string(
            f"{field_name}.alternate_residue",
            obj["alternate_residue"],
        ),
    )


def _construct_to_json(construct: ConstructIdentity) -> JsonObject:
    return {
        "construct_id": construct.construct_id,
        "target": _target_to_json(construct.target),
        "extent": construct.extent.value,
        "variant_state": construct.variant_state.value,
        "sequence_segments": [
            _segment_to_json(segment) for segment in construct.sequence_segments
        ],
        "mutations": [
            _substitution_to_json(mutation) for mutation in construct.mutations
        ],
    }


def _construct_from_json(
    field_name: str,
    value: JsonValue,
) -> ConstructIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset(
            {
                "construct_id",
                "target",
                "extent",
                "variant_state",
                "sequence_segments",
                "mutations",
            }
        ),
    )
    return ConstructIdentity(
        construct_id=_json_string(
            f"{field_name}.construct_id",
            obj["construct_id"],
        ),
        target=_target_from_json(f"{field_name}.target", obj["target"]),
        extent=ConstructExtent(_json_string(f"{field_name}.extent", obj["extent"])),
        variant_state=ConstructVariantState(
            _json_string(
                f"{field_name}.variant_state",
                obj["variant_state"],
            )
        ),
        sequence_segments=tuple(
            _segment_from_json(
                f"{field_name}.sequence_segments item",
                item,
            )
            for item in _json_array(
                f"{field_name}.sequence_segments",
                obj["sequence_segments"],
            )
        ),
        mutations=tuple(
            _substitution_from_json(
                f"{field_name}.mutations item",
                item,
            )
            for item in _json_array(
                f"{field_name}.mutations",
                obj["mutations"],
            )
        ),
    )


def _chain_to_json(chain: StructureChainReference) -> JsonObject:
    return {
        "label_asym_id": chain.label_asym_id,
        "auth_asym_id": chain.auth_asym_id,
    }


def _chain_from_json(
    field_name: str,
    value: JsonValue,
) -> StructureChainReference:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"label_asym_id", "auth_asym_id"}),
    )
    return StructureChainReference(
        label_asym_id=_json_optional_string(
            f"{field_name}.label_asym_id",
            obj["label_asym_id"],
        ),
        auth_asym_id=_json_optional_string(
            f"{field_name}.auth_asym_id",
            obj["auth_asym_id"],
        ),
    )


def _structure_reference_to_json(
    reference: StructureReference,
) -> JsonObject:
    return {
        "structure_identifier": _external_identifier_to_json(
            reference.structure_identifier
        ),
        "chains": [_chain_to_json(chain) for chain in reference.chains],
        "version": reference.version,
    }


def _structure_reference_from_json(
    field_name: str,
    value: JsonValue,
) -> StructureReference:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"structure_identifier", "chains", "version"}),
    )
    return StructureReference(
        structure_identifier=_external_identifier_from_json(
            f"{field_name}.structure_identifier",
            obj["structure_identifier"],
        ),
        chains=tuple(
            _chain_from_json(f"{field_name}.chains item", item)
            for item in _json_array(
                f"{field_name}.chains",
                obj["chains"],
            )
        ),
        version=_json_optional_string(
            f"{field_name}.version",
            obj["version"],
        ),
    )


def _residue_modification_to_json(
    modification: ResidueModification,
) -> JsonObject:
    return {
        "position": modification.position,
        "residue": modification.residue,
        "modification": modification.modification,
    }


def _residue_modification_from_json(
    field_name: str,
    value: JsonValue,
) -> ResidueModification:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"position", "residue", "modification"}),
    )
    return ResidueModification(
        position=_json_integer(
            f"{field_name}.position",
            obj["position"],
        ),
        residue=_json_string(
            f"{field_name}.residue",
            obj["residue"],
        ),
        modification=_json_string(
            f"{field_name}.modification",
            obj["modification"],
        ),
    )


def _bound_component_to_json(component: BoundComponent) -> JsonObject:
    return {
        "component_identifier": _external_identifier_to_json(
            component.component_identifier
        ),
        "role": component.role.value,
        "instance_count": component.instance_count,
    }


def _bound_component_from_json(
    field_name: str,
    value: JsonValue,
) -> BoundComponent:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"component_identifier", "role", "instance_count"}),
    )
    return BoundComponent(
        component_identifier=_external_identifier_from_json(
            f"{field_name}.component_identifier",
            obj["component_identifier"],
        ),
        role=BoundComponentRole(_json_string(f"{field_name}.role", obj["role"])),
        instance_count=_json_optional_integer(
            f"{field_name}.instance_count",
            obj["instance_count"],
        ),
    )


def _annotation_to_json(
    annotation: ReceptorStateAnnotation,
) -> JsonObject:
    return {
        "dimension": annotation.dimension,
        "value": annotation.value,
    }


def _annotation_from_json(
    field_name: str,
    value: JsonValue,
) -> ReceptorStateAnnotation:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"dimension", "value"}))
    return ReceptorStateAnnotation(
        dimension=_json_string(
            f"{field_name}.dimension",
            obj["dimension"],
        ),
        value=_json_string(f"{field_name}.value", obj["value"]),
    )


def _receptor_state_to_json(
    state: ReceptorStateIdentity,
) -> JsonObject:
    return {
        "receptor_state_id": state.receptor_state_id,
        "construct": _construct_to_json(state.construct),
        "structure_reference": _structure_reference_to_json(state.structure_reference),
        "completeness": state.completeness.value,
        "modification_state": state.modification_state.value,
        "unresolved_segments": [
            _segment_to_json(segment) for segment in state.unresolved_segments
        ],
        "residue_modifications": [
            _residue_modification_to_json(modification)
            for modification in state.residue_modifications
        ],
        "bound_components": [
            _bound_component_to_json(component) for component in state.bound_components
        ],
        "state_annotations": [
            _annotation_to_json(annotation) for annotation in state.state_annotations
        ],
    }


def _receptor_state_from_json(
    field_name: str,
    value: JsonValue,
) -> ReceptorStateIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset(
            {
                "receptor_state_id",
                "construct",
                "structure_reference",
                "completeness",
                "modification_state",
                "unresolved_segments",
                "residue_modifications",
                "bound_components",
                "state_annotations",
            }
        ),
    )
    return ReceptorStateIdentity(
        receptor_state_id=_json_string(
            f"{field_name}.receptor_state_id",
            obj["receptor_state_id"],
        ),
        construct=_construct_from_json(
            f"{field_name}.construct",
            obj["construct"],
        ),
        structure_reference=_structure_reference_from_json(
            f"{field_name}.structure_reference",
            obj["structure_reference"],
        ),
        completeness=StructureCompleteness(
            _json_string(
                f"{field_name}.completeness",
                obj["completeness"],
            )
        ),
        modification_state=ModificationState(
            _json_string(
                f"{field_name}.modification_state",
                obj["modification_state"],
            )
        ),
        unresolved_segments=tuple(
            _segment_from_json(
                f"{field_name}.unresolved_segments item",
                item,
            )
            for item in _json_array(
                f"{field_name}.unresolved_segments",
                obj["unresolved_segments"],
            )
        ),
        residue_modifications=tuple(
            _residue_modification_from_json(
                f"{field_name}.residue_modifications item",
                item,
            )
            for item in _json_array(
                f"{field_name}.residue_modifications",
                obj["residue_modifications"],
            )
        ),
        bound_components=tuple(
            _bound_component_from_json(
                f"{field_name}.bound_components item",
                item,
            )
            for item in _json_array(
                f"{field_name}.bound_components",
                obj["bound_components"],
            )
        ),
        state_annotations=tuple(
            _annotation_from_json(
                f"{field_name}.state_annotations item",
                item,
            )
            for item in _json_array(
                f"{field_name}.state_annotations",
                obj["state_annotations"],
            )
        ),
    )


def _coordinate_frame_to_json(
    frame: CoordinateFrameIdentity,
) -> JsonObject:
    return {
        "frame_id": frame.frame_id,
        "description": frame.description,
    }


def _coordinate_frame_from_json(
    field_name: str,
    value: JsonValue,
) -> CoordinateFrameIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"frame_id", "description"}),
    )
    return CoordinateFrameIdentity(
        frame_id=_json_string(
            f"{field_name}.frame_id",
            obj["frame_id"],
        ),
        description=_json_optional_string(
            f"{field_name}.description",
            obj["description"],
        ),
    )


def _pose_atom_to_json(atom: PoseAtomCoordinate) -> JsonObject:
    return {
        "local_atom_index": atom.local_atom_index,
        "atomic_number": atom.atomic_number,
        "x": float(atom.x),
        "y": float(atom.y),
        "z": float(atom.z),
    }


def _pose_atom_from_json(
    field_name: str,
    value: JsonValue,
) -> PoseAtomCoordinate:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"local_atom_index", "atomic_number", "x", "y", "z"}),
    )
    return PoseAtomCoordinate(
        local_atom_index=_json_integer(
            f"{field_name}.local_atom_index",
            obj["local_atom_index"],
        ),
        atomic_number=_json_integer(
            f"{field_name}.atomic_number",
            obj["atomic_number"],
        ),
        x=_json_number(f"{field_name}.x", obj["x"]),
        y=_json_number(f"{field_name}.y", obj["y"]),
        z=_json_number(f"{field_name}.z", obj["z"]),
    )


def _pose_geometry_to_json(geometry: PoseGeometry) -> JsonObject:
    return {
        "coordinate_frame": _coordinate_frame_to_json(geometry.coordinate_frame),
        "atoms": [_pose_atom_to_json(atom) for atom in geometry.atoms],
        "length_unit": geometry.length_unit.value,
    }


def _pose_geometry_from_json(
    field_name: str,
    value: JsonValue,
) -> PoseGeometry:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"coordinate_frame", "atoms", "length_unit"}),
    )
    return PoseGeometry(
        coordinate_frame=_coordinate_frame_from_json(
            f"{field_name}.coordinate_frame",
            obj["coordinate_frame"],
        ),
        atoms=tuple(
            _pose_atom_from_json(f"{field_name}.atoms item", item)
            for item in _json_array(f"{field_name}.atoms", obj["atoms"])
        ),
        length_unit=CoordinateLengthUnit(
            _json_string(
                f"{field_name}.length_unit",
                obj["length_unit"],
            )
        ),
    )


def _pose_to_json(pose: PoseIdentity) -> JsonObject:
    return {
        "pose_id": pose.pose_id,
        "compound": _compound_to_json(pose.compound),
        "receptor_state": _receptor_state_to_json(pose.receptor_state),
        "geometry": _pose_geometry_to_json(pose.geometry),
    }


def _pose_from_json(field_name: str, value: JsonValue) -> PoseIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"pose_id", "compound", "receptor_state", "geometry"}),
    )
    return PoseIdentity(
        pose_id=_json_string(f"{field_name}.pose_id", obj["pose_id"]),
        compound=_compound_from_json(
            f"{field_name}.compound",
            obj["compound"],
        ),
        receptor_state=_receptor_state_from_json(
            f"{field_name}.receptor_state",
            obj["receptor_state"],
        ),
        geometry=_pose_geometry_from_json(
            f"{field_name}.geometry",
            obj["geometry"],
        ),
    )


def _score_term_to_json(term: DockingScoreTerm) -> JsonObject:
    return {
        "name": term.name,
        "unit": term.unit,
        "direction": term.direction.value,
    }


def _score_term_from_json(
    field_name: str,
    value: JsonValue,
) -> DockingScoreTerm:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"name", "unit", "direction"}),
    )
    return DockingScoreTerm(
        name=_json_string(f"{field_name}.name", obj["name"]),
        unit=_json_optional_string(f"{field_name}.unit", obj["unit"]),
        direction=ScoreDirection(
            _json_string(
                f"{field_name}.direction",
                obj["direction"],
            )
        ),
    )


def _score_to_json(score: DockingScore) -> JsonObject:
    return {
        "term": _score_term_to_json(score.term),
        "value": float(score.value),
    }


def _score_from_json(field_name: str, value: JsonValue) -> DockingScore:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"term", "value"}))
    return DockingScore(
        term=_score_term_from_json(f"{field_name}.term", obj["term"]),
        value=_json_number(f"{field_name}.value", obj["value"]),
    )


def _metric_term_to_json(term: PoseMetricTerm) -> JsonObject:
    return {"name": term.name, "unit": term.unit}


def _metric_term_from_json(
    field_name: str,
    value: JsonValue,
) -> PoseMetricTerm:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"name", "unit"}))
    return PoseMetricTerm(
        name=_json_string(f"{field_name}.name", obj["name"]),
        unit=_json_optional_string(f"{field_name}.unit", obj["unit"]),
    )


def _metric_to_json(metric: PoseMetric) -> JsonObject:
    return {
        "term": _metric_term_to_json(metric.term),
        "value": float(metric.value),
    }


def _metric_from_json(field_name: str, value: JsonValue) -> PoseMetric:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"term", "value"}))
    return PoseMetric(
        term=_metric_term_from_json(f"{field_name}.term", obj["term"]),
        value=_json_number(f"{field_name}.value", obj["value"]),
    )


def _pose_result_to_json(result: DockingPoseResult) -> JsonObject:
    return {
        "pose": _pose_to_json(result.pose),
        "scores": [_score_to_json(score) for score in result.scores],
        "metrics": [_metric_to_json(metric) for metric in result.metrics],
        "rank": result.rank,
    }


def _pose_result_from_json(
    field_name: str,
    value: JsonValue,
) -> DockingPoseResult:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"pose", "scores", "metrics", "rank"}),
    )
    return DockingPoseResult(
        pose=_pose_from_json(f"{field_name}.pose", obj["pose"]),
        scores=tuple(
            _score_from_json(f"{field_name}.scores item", item)
            for item in _json_array(
                f"{field_name}.scores",
                obj["scores"],
            )
        ),
        metrics=tuple(
            _metric_from_json(f"{field_name}.metrics item", item)
            for item in _json_array(
                f"{field_name}.metrics",
                obj["metrics"],
            )
        ),
        rank=_json_optional_integer(f"{field_name}.rank", obj["rank"]),
    )


def _result_to_json(result: DockingResultIdentity) -> JsonObject:
    return {
        "result_id": result.result_id,
        "compound": _compound_to_json(result.compound),
        "receptor_state": _receptor_state_to_json(result.receptor_state),
        "pose_results": [
            _pose_result_to_json(pose_result) for pose_result in result.pose_results
        ],
    }


def _result_from_json(
    field_name: str,
    value: JsonValue,
) -> DockingResultIdentity:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"result_id", "compound", "receptor_state", "pose_results"}),
    )
    return DockingResultIdentity(
        result_id=_json_string(
            f"{field_name}.result_id",
            obj["result_id"],
        ),
        compound=_compound_from_json(
            f"{field_name}.compound",
            obj["compound"],
        ),
        receptor_state=_receptor_state_from_json(
            f"{field_name}.receptor_state",
            obj["receptor_state"],
        ),
        pose_results=tuple(
            _pose_result_from_json(
                f"{field_name}.pose_results item",
                item,
            )
            for item in _json_array(
                f"{field_name}.pose_results",
                obj["pose_results"],
            )
        ),
    )


def _engine_to_json(engine: DockingEngineIdentity) -> JsonObject:
    return {"name": engine.name, "version": engine.version}


def _engine_from_json(
    field_name: str,
    value: JsonValue,
) -> DockingEngineIdentity:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"name", "version"}))
    return DockingEngineIdentity(
        name=_json_string(f"{field_name}.name", obj["name"]),
        version=_json_optional_string(
            f"{field_name}.version",
            obj["version"],
        ),
    )


def _parameter_value_to_json(
    value: ExecutionParameterScalar | tuple[ExecutionParameterScalar, ...],
) -> JsonValue:
    if isinstance(value, tuple):
        return list(value)
    return value


def _parameter_scalar_from_json(
    field_name: str,
    value: JsonValue,
) -> ExecutionParameterScalar:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise RunManifestFormatError(f"{field_name} float values must be finite.")
        return value
    if isinstance(value, str):
        return value
    raise RunManifestFormatError(
        f"{field_name} must be a string, integer, finite float, or boolean."
    )


def _parameter_value_from_json(
    field_name: str,
    value: JsonValue,
) -> ExecutionParameterScalar | tuple[ExecutionParameterScalar, ...]:
    if isinstance(value, list):
        return tuple(
            _parameter_scalar_from_json(f"{field_name} item", item) for item in value
        )
    return _parameter_scalar_from_json(field_name, value)


def _parameter_to_json(parameter: ExecutionParameter) -> JsonObject:
    return {
        "name": parameter.name,
        "value": _parameter_value_to_json(parameter.value),
    }


def _parameter_from_json(
    field_name: str,
    value: JsonValue,
) -> ExecutionParameter:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"name", "value"}))
    return ExecutionParameter(
        name=_json_string(f"{field_name}.name", obj["name"]),
        value=_parameter_value_from_json(
            f"{field_name}.value",
            obj["value"],
        ),
    )


def _artifact_to_json(
    artifact: InputArtifactDigest | OutputArtifactDigest | AssociatedArtifactDigest,
) -> JsonObject:
    return {"role": artifact.role, "sha256": artifact.sha256}


def _artifact_fields_from_json(
    field_name: str,
    value: JsonValue,
) -> tuple[str, str]:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"role", "sha256"}))
    return (
        _json_string(f"{field_name}.role", obj["role"]),
        _json_string(f"{field_name}.sha256", obj["sha256"]),
    )


def _input_artifact_from_json(
    field_name: str,
    value: JsonValue,
) -> InputArtifactDigest:
    role, sha256 = _artifact_fields_from_json(field_name, value)
    return InputArtifactDigest(role=role, sha256=sha256)


def _output_artifact_from_json(
    field_name: str,
    value: JsonValue,
) -> OutputArtifactDigest:
    role, sha256 = _artifact_fields_from_json(field_name, value)
    return OutputArtifactDigest(role=role, sha256=sha256)


def _associated_artifact_from_json(
    field_name: str,
    value: JsonValue,
) -> AssociatedArtifactDigest:
    role, sha256 = _artifact_fields_from_json(field_name, value)
    return AssociatedArtifactDigest(role=role, sha256=sha256)


def _datetime_to_json(value: datetime | None) -> JsonValue:
    if value is None:
        return None
    return value.isoformat()


def _datetime_from_json(
    field_name: str,
    value: JsonValue,
) -> datetime | None:
    text = _json_optional_string(field_name, value)
    if text is None:
        return None
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise RunManifestFormatError(
            f"{field_name} must be an ISO 8601 datetime."
        ) from exc
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise RunManifestFormatError(f"{field_name} must be timezone-aware.")
    return parsed


def _provenance_to_json(
    provenance: DockingExecutionProvenance,
) -> JsonObject:
    return {
        "engine": _engine_to_json(provenance.engine),
        "parameters": [
            _parameter_to_json(parameter) for parameter in provenance.parameters
        ],
        "input_artifacts": [
            _artifact_to_json(artifact) for artifact in provenance.input_artifacts
        ],
        "output_artifacts": [
            _artifact_to_json(artifact) for artifact in provenance.output_artifacts
        ],
        "associated_artifacts": [
            _artifact_to_json(artifact) for artifact in provenance.associated_artifacts
        ],
        "started_at": _datetime_to_json(provenance.started_at),
        "finished_at": _datetime_to_json(provenance.finished_at),
        "exit_code": provenance.exit_code,
        "retry_of_execution_id": provenance.retry_of_execution_id,
    }


def _provenance_from_json(
    field_name: str,
    value: JsonValue,
) -> DockingExecutionProvenance:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset(
            {
                "engine",
                "parameters",
                "input_artifacts",
                "output_artifacts",
                "associated_artifacts",
                "started_at",
                "finished_at",
                "exit_code",
                "retry_of_execution_id",
            }
        ),
    )
    return DockingExecutionProvenance(
        engine=_engine_from_json(f"{field_name}.engine", obj["engine"]),
        parameters=tuple(
            _parameter_from_json(f"{field_name}.parameters item", item)
            for item in _json_array(
                f"{field_name}.parameters",
                obj["parameters"],
            )
        ),
        input_artifacts=tuple(
            _input_artifact_from_json(
                f"{field_name}.input_artifacts item",
                item,
            )
            for item in _json_array(
                f"{field_name}.input_artifacts",
                obj["input_artifacts"],
            )
        ),
        output_artifacts=tuple(
            _output_artifact_from_json(
                f"{field_name}.output_artifacts item",
                item,
            )
            for item in _json_array(
                f"{field_name}.output_artifacts",
                obj["output_artifacts"],
            )
        ),
        associated_artifacts=tuple(
            _associated_artifact_from_json(
                f"{field_name}.associated_artifacts item",
                item,
            )
            for item in _json_array(
                f"{field_name}.associated_artifacts",
                obj["associated_artifacts"],
            )
        ),
        started_at=_datetime_from_json(
            f"{field_name}.started_at",
            obj["started_at"],
        ),
        finished_at=_datetime_from_json(
            f"{field_name}.finished_at",
            obj["finished_at"],
        ),
        exit_code=_json_optional_integer(
            f"{field_name}.exit_code",
            obj["exit_code"],
        ),
        retry_of_execution_id=_json_optional_string(
            f"{field_name}.retry_of_execution_id",
            obj["retry_of_execution_id"],
        ),
    )


def _failure_to_json(failure: DockingFailure) -> JsonObject:
    return {
        "stage": failure.stage.value,
        "category": failure.category.value,
        "message": failure.message,
        "diagnostics": list(failure.diagnostics),
    }


def _failure_from_json(
    field_name: str,
    value: JsonValue,
) -> DockingFailure:
    obj = _json_object(field_name, value)
    _require_keys(
        field_name,
        obj,
        frozenset({"stage", "category", "message", "diagnostics"}),
    )
    return DockingFailure(
        stage=DockingFailureStage(_json_string(f"{field_name}.stage", obj["stage"])),
        category=DockingFailureCategory(
            _json_string(f"{field_name}.category", obj["category"])
        ),
        message=_json_optional_string(
            f"{field_name}.message",
            obj["message"],
        ),
        diagnostics=tuple(
            _json_string(f"{field_name}.diagnostics item", item)
            for item in _json_array(
                f"{field_name}.diagnostics",
                obj["diagnostics"],
            )
        ),
    )


def _outcome_to_json(outcome: DockingExecutionOutcome) -> JsonObject:
    common: JsonObject = {
        "execution_id": outcome.execution_id,
        "compound": _compound_to_json(outcome.compound),
        "receptor_state": _receptor_state_to_json(outcome.receptor_state),
        "provenance": _provenance_to_json(outcome.provenance),
    }
    if isinstance(outcome, DockingExecutionSuccess):
        return {
            "kind": "success",
            **common,
            "result": _result_to_json(outcome.result),
        }
    if is_of_type(outcome, DockingExecutionFailure):
        return {
            "kind": "failure",
            **common,
            "failure": _failure_to_json(outcome.failure),
        }
    raise ValueError("outcome must be a DockingExecutionOutcome.")


def _outcome_from_json(
    field_name: str,
    value: JsonValue,
) -> DockingExecutionOutcome:
    obj = _json_object(field_name, value)
    kind = _json_string(f"{field_name}.kind", obj.get("kind"))
    common_keys = {
        "kind",
        "execution_id",
        "compound",
        "receptor_state",
        "provenance",
    }
    if kind == "success":
        _require_keys(
            field_name,
            obj,
            frozenset(common_keys | {"result"}),
        )
        return DockingExecutionSuccess(
            execution_id=_json_string(
                f"{field_name}.execution_id",
                obj["execution_id"],
            ),
            compound=_compound_from_json(
                f"{field_name}.compound",
                obj["compound"],
            ),
            receptor_state=_receptor_state_from_json(
                f"{field_name}.receptor_state",
                obj["receptor_state"],
            ),
            provenance=_provenance_from_json(
                f"{field_name}.provenance",
                obj["provenance"],
            ),
            result=_result_from_json(
                f"{field_name}.result",
                obj["result"],
            ),
        )
    if kind == "failure":
        _require_keys(
            field_name,
            obj,
            frozenset(common_keys | {"failure"}),
        )
        return DockingExecutionFailure(
            execution_id=_json_string(
                f"{field_name}.execution_id",
                obj["execution_id"],
            ),
            compound=_compound_from_json(
                f"{field_name}.compound",
                obj["compound"],
            ),
            receptor_state=_receptor_state_from_json(
                f"{field_name}.receptor_state",
                obj["receptor_state"],
            ),
            provenance=_provenance_from_json(
                f"{field_name}.provenance",
                obj["provenance"],
            ),
            failure=_failure_from_json(
                f"{field_name}.failure",
                obj["failure"],
            ),
        )
    raise RunManifestFormatError(f"{field_name}.kind must be 'success' or 'failure'.")


def _run_to_json(run: RunIdentity) -> JsonObject:
    return {"run_id": run.run_id}


def _run_from_json(field_name: str, value: JsonValue) -> RunIdentity:
    obj = _json_object(field_name, value)
    _require_keys(field_name, obj, frozenset({"run_id"}))
    return RunIdentity(run_id=_json_string(f"{field_name}.run_id", obj["run_id"]))


def _manifest_to_json(manifest: RunManifest) -> JsonObject:
    parent = manifest.parent_run
    return {
        "schema_version": _RUN_MANIFEST_SCHEMA_VERSION,
        "run": _run_to_json(manifest.run),
        "parent_run": None if parent is None else _run_to_json(parent),
        "executions": [_outcome_to_json(outcome) for outcome in manifest.executions],
    }


def render_run_manifest(manifest: RunManifest) -> str:
    """Render one validated run manifest as deterministic JSON text."""
    if not is_of_type(manifest, RunManifest):
        raise ValueError("manifest must be a RunManifest.")
    return (
        json.dumps(
            _manifest_to_json(manifest),
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n"
    )


def parse_run_manifest(text: str) -> RunManifest:
    """Parse one strict versioned run-manifest JSON document."""
    if not is_of_type(text, str):
        raise RunManifestFormatError("Run-manifest JSON must be a string.")
    if not text.strip():
        raise RunManifestFormatError("Run-manifest JSON must not be empty.")

    try:
        parsed = cast(
            JsonValue,
            json.loads(
                text,
                object_pairs_hook=_strict_json_object,
                parse_constant=_reject_json_constant,
            ),
        )
        obj = _json_object("manifest", parsed)
        _require_keys(
            "manifest",
            obj,
            frozenset({"schema_version", "run", "parent_run", "executions"}),
        )
        schema_version = _json_integer(
            "manifest.schema_version",
            obj["schema_version"],
        )
        if schema_version != _RUN_MANIFEST_SCHEMA_VERSION:
            raise RunManifestFormatError(
                f"manifest.schema_version must equal {_RUN_MANIFEST_SCHEMA_VERSION}."
            )

        parent_value = obj["parent_run"]
        return RunManifest(
            run=_run_from_json("manifest.run", obj["run"]),
            parent_run=(
                None
                if parent_value is None
                else _run_from_json("manifest.parent_run", parent_value)
            ),
            executions=tuple(
                _outcome_from_json("manifest.executions item", item)
                for item in _json_array(
                    "manifest.executions",
                    obj["executions"],
                )
            ),
        )
    except RunManifestFormatError:
        raise
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise RunManifestFormatError(f"Invalid run manifest: {exc}") from exc
