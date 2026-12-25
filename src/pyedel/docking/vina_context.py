"""Versioned context manifests for AutoDock Vina result assembly."""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.context_binding import require_result_context_bindings
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    InputArtifactDigest,
)
from pyedel.docking.poses import CoordinateFrameIdentity
from pyedel.docking.vina_pdbqt import VinaPdbqtOutput
from pyedel.docking.vina_results import (
    VinaAuxiliaryAtomReference,
    VinaCompoundAtomReference,
    VinaLigandAtomMap,
    VinaResultAssemblyContext,
    VinaResultContextError,
    VinaResultContextResolution,
)


__all__ = [
    "VinaJsonResultContextResolver",
    "VinaLigandMappingProvenance",
    "VinaResultContextManifest",
    "parse_vina_result_context_manifest",
    "render_vina_result_context_manifest",
    "resolve_vina_result_context",
]


_CONTEXT_SCHEMA_VERSION = 1
_EXECUTION_ID_PATTERN = re.compile(r"DEXEC_[0-9]{6}")
_DOCKING_RESULT_ID_PATTERN = re.compile(r"DRESULT_[0-9]{6}")
_POSE_ID_PATTERN = re.compile(r"POSE_[0-9]{6}")
_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")
_ALLOWED_INPUT_ROLES = frozenset({"receptor", "ligand", "flex"})


type JsonScalar = str | int | float | bool | None
type JsonValue = JsonScalar | list[JsonValue] | dict[str, JsonValue]


def _clean_text(field_name: str, value: str) -> None:
    """Validate required manifest text without rewriting stored content."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value:
        raise ValueError(f"{field_name} must not be empty.")
    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _optional_clean_text(field_name: str, value: str | None) -> None:
    """Validate optional manifest text."""
    if value is not None:
        _clean_text(field_name, value)


def _validate_serial_id(
    *,
    field_name: str,
    value: str,
    pattern: re.Pattern[str],
    prefix: str,
) -> None:
    """Validate one stable six-digit PyEDEL identity supplied by a manifest."""
    _clean_text(field_name, value)
    if pattern.fullmatch(value) is None:
        raise ValueError(f"{field_name} must use the form {prefix}_<six_digit_serial>.")
    if value.endswith("_000000"):
        raise ValueError(f"{field_name} serial must be between 000001 and 999999.")


def _validate_execution_id(value: str) -> None:
    """Validate an execution identity before using it in a manifest path."""
    _validate_serial_id(
        field_name="execution_id",
        value=value,
        pattern=_EXECUTION_ID_PATTERN,
        prefix="DEXEC",
    )


def _validate_result_id(value: str) -> None:
    """Validate a docking-result identity carried by the context manifest."""
    _validate_serial_id(
        field_name="result_id",
        value=value,
        pattern=_DOCKING_RESULT_ID_PATTERN,
        prefix="DRESULT",
    )


def _validate_pose_id(value: str) -> None:
    """Validate a preallocated pose identity carried by the context manifest."""
    _validate_serial_id(
        field_name="pose_id_pool item",
        value=value,
        pattern=_POSE_ID_PATTERN,
        prefix="POSE",
    )


def _validate_sha256(field_name: str, value: str) -> None:
    """Validate one SHA-256 hexadecimal digest."""
    _clean_text(field_name, value)
    if _SHA256_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} must contain exactly 64 hexadecimal characters."
        )


def _input_roles(
    artifacts: tuple[InputArtifactDigest, ...],
) -> tuple[str, ...]:
    """Return normalized input roles preserving manifest order."""
    return tuple(map(lambda artifact: artifact.role.casefold(), artifacts))


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaLigandMappingProvenance:
    """Inspectable provenance for one explicit ligand atom mapping."""

    producer: str
    method: str
    source_sha256: str
    producer_version: str | None = None

    def __post_init__(self) -> None:
        """Validate mapping provenance without interpreting producer semantics."""
        _clean_text("producer", self.producer)
        _clean_text("method", self.method)
        _validate_sha256("source_sha256", self.source_sha256)
        _optional_clean_text("producer_version", self.producer_version)


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaResultContextManifest:
    """Versioned non-engine context reserved for one Vina execution."""

    schema_version: int
    execution_id: str
    compound_id: str
    receptor_state_id: str
    input_artifacts: tuple[InputArtifactDigest, ...]
    result_id: str
    pose_id_pool: tuple[str, ...]
    coordinate_frame: CoordinateFrameIdentity
    ligand_atom_map: VinaLigandAtomMap
    mapping_provenance: VinaLigandMappingProvenance

    def __post_init__(self) -> None:
        """Validate one self-contained single-ligand context manifest."""
        if (
            isinstance(self.schema_version, bool)
            or not has_runtime_type(self.schema_version, int)
            or self.schema_version != _CONTEXT_SCHEMA_VERSION
        ):
            raise ValueError(f"schema_version must equal {_CONTEXT_SCHEMA_VERSION}.")

        _validate_execution_id(self.execution_id)
        _clean_text("compound_id", self.compound_id)
        _clean_text("receptor_state_id", self.receptor_state_id)
        _validate_result_id(self.result_id)

        if not has_runtime_type(self.input_artifacts, tuple):
            raise ValueError("input_artifacts must be a tuple.")
        if not self.input_artifacts:
            raise ValueError("input_artifacts must not be empty.")
        if not all(
            map(
                lambda artifact: has_runtime_type(artifact, InputArtifactDigest),
                self.input_artifacts,
            )
        ):
            raise ValueError(
                "Every input_artifacts item must be an InputArtifactDigest."
            )

        roles = _input_roles(self.input_artifacts)
        if len(set(roles)) != len(roles):
            raise ValueError("input_artifacts must not repeat an input role.")
        if not set(roles).issubset(_ALLOWED_INPUT_ROLES):
            raise ValueError("input_artifacts contains an unsupported Vina role.")
        if "receptor" not in roles or "ligand" not in roles:
            raise ValueError("input_artifacts must contain receptor and ligand roles.")

        if not has_runtime_type(self.pose_id_pool, tuple):
            raise ValueError("pose_id_pool must be a tuple.")
        if not self.pose_id_pool:
            raise ValueError("pose_id_pool must not be empty.")
        tuple(map(_validate_pose_id, self.pose_id_pool))
        if len(set(self.pose_id_pool)) != len(self.pose_id_pool):
            raise ValueError("pose_id_pool must not contain duplicate identities.")

        if not has_runtime_type(self.coordinate_frame, CoordinateFrameIdentity):
            raise ValueError("coordinate_frame must be a CoordinateFrameIdentity.")
        if not has_runtime_type(self.ligand_atom_map, VinaLigandAtomMap):
            raise ValueError("ligand_atom_map must be a VinaLigandAtomMap.")
        if not has_runtime_type(
            self.mapping_provenance,
            VinaLigandMappingProvenance,
        ):
            raise ValueError(
                "mapping_provenance must be a VinaLigandMappingProvenance."
            )


def _strict_json_object(
    pairs: list[tuple[str, JsonValue]],
) -> dict[str, JsonValue]:
    """Build one JSON object while rejecting duplicate keys."""
    keys = tuple(map(lambda pair: pair[0], pairs))
    if len(set(keys)) != len(keys):
        raise ValueError("JSON objects must not contain duplicate keys.")
    return dict(pairs)


def _reject_json_constant(value: str) -> JsonValue:
    """Reject non-standard NaN and infinity JSON constants."""
    raise ValueError(f"Non-standard JSON numeric constant is not allowed: {value}.")


def _json_object(field_name: str, value: JsonValue) -> dict[str, JsonValue]:
    """Return one JSON object with a field-aware failure."""
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be a JSON object.")
    return value


def _json_array(field_name: str, value: JsonValue) -> list[JsonValue]:
    """Return one JSON array with a field-aware failure."""
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a JSON array.")
    return value


def _json_string(field_name: str, value: JsonValue) -> str:
    """Return one strict JSON string."""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a JSON string.")
    return value


def _json_optional_string(field_name: str, value: JsonValue) -> str | None:
    """Return one optional JSON string."""
    if value is None:
        return None
    return _json_string(field_name, value)


def _json_integer(field_name: str, value: JsonValue) -> int:
    """Return one strict JSON integer while rejecting booleans."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be a JSON integer.")
    return value


def _require_keys(
    field_name: str,
    value: dict[str, JsonValue],
    expected: frozenset[str],
) -> None:
    """Require an exact versioned JSON object shape."""
    actual = frozenset(value)
    if actual != expected:
        missing = tuple(sorted(expected - actual))
        extra = tuple(sorted(actual - expected))
        raise ValueError(
            f"{field_name} has invalid keys; missing={missing}, extra={extra}."
        )


def _input_artifact_from_json(value: JsonValue) -> InputArtifactDigest:
    """Decode one execution-input digest from versioned JSON."""
    obj = _json_object("input_artifacts item", value)
    _require_keys(
        "input_artifacts item",
        obj,
        frozenset({"role", "sha256"}),
    )
    return InputArtifactDigest(
        role=_json_string("input_artifacts.role", obj["role"]),
        sha256=_json_string("input_artifacts.sha256", obj["sha256"]),
    )


def _coordinate_frame_from_json(value: JsonValue) -> CoordinateFrameIdentity:
    """Decode one coordinate-frame identity from versioned JSON."""
    obj = _json_object("coordinate_frame", value)
    _require_keys(
        "coordinate_frame",
        obj,
        frozenset({"frame_id", "description"}),
    )
    return CoordinateFrameIdentity(
        frame_id=_json_string("coordinate_frame.frame_id", obj["frame_id"]),
        description=_json_optional_string(
            "coordinate_frame.description",
            obj["description"],
        ),
    )


def _atom_reference_from_json(
    value: JsonValue,
) -> VinaCompoundAtomReference | VinaAuxiliaryAtomReference:
    """Decode one explicit physical or auxiliary ligand-atom reference."""
    obj = _json_object("ligand_atom_map item", value)
    kind = _json_string("ligand_atom_map.kind", obj.get("kind"))

    if kind == "compound":
        _require_keys(
            "ligand_atom_map compound item",
            obj,
            frozenset(
                {
                    "kind",
                    "pdbqt_serial",
                    "local_atom_index",
                    "atomic_number",
                }
            ),
        )
        return VinaCompoundAtomReference(
            pdbqt_serial=_json_integer(
                "ligand_atom_map.pdbqt_serial",
                obj["pdbqt_serial"],
            ),
            local_atom_index=_json_integer(
                "ligand_atom_map.local_atom_index",
                obj["local_atom_index"],
            ),
            atomic_number=_json_integer(
                "ligand_atom_map.atomic_number",
                obj["atomic_number"],
            ),
        )

    if kind == "auxiliary":
        _require_keys(
            "ligand_atom_map auxiliary item",
            obj,
            frozenset({"kind", "pdbqt_serial"}),
        )
        return VinaAuxiliaryAtomReference(
            pdbqt_serial=_json_integer(
                "ligand_atom_map.pdbqt_serial",
                obj["pdbqt_serial"],
            )
        )

    raise ValueError("ligand_atom_map.kind must be 'compound' or 'auxiliary'.")


def _mapping_provenance_from_json(
    value: JsonValue,
) -> VinaLigandMappingProvenance:
    """Decode inspectable ligand-mapping provenance from versioned JSON."""
    obj = _json_object("mapping_provenance", value)
    _require_keys(
        "mapping_provenance",
        obj,
        frozenset(
            {
                "producer",
                "producer_version",
                "method",
                "source_sha256",
            }
        ),
    )
    return VinaLigandMappingProvenance(
        producer=_json_string(
            "mapping_provenance.producer",
            obj["producer"],
        ),
        producer_version=_json_optional_string(
            "mapping_provenance.producer_version",
            obj["producer_version"],
        ),
        method=_json_string(
            "mapping_provenance.method",
            obj["method"],
        ),
        source_sha256=_json_string(
            "mapping_provenance.source_sha256",
            obj["source_sha256"],
        ),
    )


def parse_vina_result_context_manifest(text: str) -> VinaResultContextManifest:
    """Parse one strict versioned Vina result-context JSON document."""
    if not has_runtime_type(text, str):
        raise VinaResultContextError("Vina result-context JSON must be a string.")
    if not text.strip():
        raise VinaResultContextError("Vina result-context JSON must not be empty.")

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
            frozenset(
                {
                    "schema_version",
                    "execution_id",
                    "compound_id",
                    "receptor_state_id",
                    "input_artifacts",
                    "result_id",
                    "pose_id_pool",
                    "coordinate_frame",
                    "ligand_atom_map",
                    "mapping_provenance",
                }
            ),
        )

        input_artifacts = tuple(
            map(
                _input_artifact_from_json,
                _json_array("input_artifacts", obj["input_artifacts"]),
            )
        )
        pose_id_pool = tuple(
            map(
                lambda value: _json_string("pose_id_pool item", value),
                _json_array("pose_id_pool", obj["pose_id_pool"]),
            )
        )
        ligand_atom_map = VinaLigandAtomMap(
            references=tuple(
                map(
                    _atom_reference_from_json,
                    _json_array("ligand_atom_map", obj["ligand_atom_map"]),
                )
            )
        )

        return VinaResultContextManifest(
            schema_version=_json_integer(
                "schema_version",
                obj["schema_version"],
            ),
            execution_id=_json_string("execution_id", obj["execution_id"]),
            compound_id=_json_string("compound_id", obj["compound_id"]),
            receptor_state_id=_json_string(
                "receptor_state_id",
                obj["receptor_state_id"],
            ),
            input_artifacts=input_artifacts,
            result_id=_json_string("result_id", obj["result_id"]),
            pose_id_pool=pose_id_pool,
            coordinate_frame=_coordinate_frame_from_json(obj["coordinate_frame"]),
            ligand_atom_map=ligand_atom_map,
            mapping_provenance=_mapping_provenance_from_json(obj["mapping_provenance"]),
        )
    except VinaResultContextError:
        raise
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise VinaResultContextError(
            f"Invalid Vina result-context manifest: {exc}"
        ) from exc


def _atom_reference_to_json(
    reference: VinaCompoundAtomReference | VinaAuxiliaryAtomReference,
) -> dict[str, JsonValue]:
    """Encode one ligand-atom reference without chemistry inference."""
    if isinstance(reference, VinaCompoundAtomReference):
        return {
            "kind": "compound",
            "pdbqt_serial": reference.pdbqt_serial,
            "local_atom_index": reference.local_atom_index,
            "atomic_number": reference.atomic_number,
        }
    return {
        "kind": "auxiliary",
        "pdbqt_serial": reference.pdbqt_serial,
    }


def _manifest_to_json(manifest: VinaResultContextManifest) -> dict[str, JsonValue]:
    """Project one validated context manifest into deterministic JSON data."""
    return {
        "schema_version": manifest.schema_version,
        "execution_id": manifest.execution_id,
        "compound_id": manifest.compound_id,
        "receptor_state_id": manifest.receptor_state_id,
        "input_artifacts": [
            {
                "role": artifact.role,
                "sha256": artifact.sha256,
            }
            for artifact in manifest.input_artifacts
        ],
        "result_id": manifest.result_id,
        "pose_id_pool": list(manifest.pose_id_pool),
        "coordinate_frame": {
            "frame_id": manifest.coordinate_frame.frame_id,
            "description": manifest.coordinate_frame.description,
        },
        "ligand_atom_map": list(
            map(_atom_reference_to_json, manifest.ligand_atom_map.references)
        ),
        "mapping_provenance": {
            "producer": manifest.mapping_provenance.producer,
            "producer_version": manifest.mapping_provenance.producer_version,
            "method": manifest.mapping_provenance.method,
            "source_sha256": manifest.mapping_provenance.source_sha256,
        },
    }


def render_vina_result_context_manifest(
    manifest: VinaResultContextManifest,
) -> str:
    """Render one validated manifest as deterministic UTF-8 JSON text."""
    if not has_runtime_type(manifest, VinaResultContextManifest):
        raise ValueError("manifest must be a VinaResultContextManifest.")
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


def _validate_resolution_inputs(
    *,
    execution_id: str,
    request: DockingExecutionRequest,
    parsed_output: VinaPdbqtOutput,
    input_artifacts: tuple[InputArtifactDigest, ...],
) -> None:
    """Validate concrete resolver inputs before comparing manifest bindings."""
    _validate_execution_id(execution_id)
    if not has_runtime_type(request, DockingExecutionRequest):
        raise VinaResultContextError("request must be a DockingExecutionRequest.")
    if not has_runtime_type(parsed_output, VinaPdbqtOutput):
        raise VinaResultContextError("parsed_output must be a VinaPdbqtOutput.")
    if not has_runtime_type(input_artifacts, tuple):
        raise VinaResultContextError("input_artifacts must be a tuple.")
    if not input_artifacts or not all(
        map(
            lambda artifact: has_runtime_type(artifact, InputArtifactDigest),
            input_artifacts,
        )
    ):
        raise VinaResultContextError(
            "input_artifacts must contain InputArtifactDigest values."
        )

    digest_roles = _input_roles(input_artifacts)
    request_roles = tuple(
        map(lambda artifact: artifact.role.casefold(), request.inputs)
    )
    if sorted(digest_roles) != sorted(request_roles):
        raise VinaResultContextError(
            "input_artifacts roles must exactly match the execution request."
        )


def resolve_vina_result_context(
    *,
    manifest: VinaResultContextManifest,
    execution_id: str,
    request: DockingExecutionRequest,
    parsed_output: VinaPdbqtOutput,
    input_artifacts: tuple[InputArtifactDigest, ...],
) -> VinaResultAssemblyContext:
    """Purely validate manifest bindings and select identities for parsed poses."""
    if not has_runtime_type(manifest, VinaResultContextManifest):
        raise VinaResultContextError("manifest must be a VinaResultContextManifest.")

    _validate_resolution_inputs(
        execution_id=execution_id,
        request=request,
        parsed_output=parsed_output,
        input_artifacts=input_artifacts,
    )

    try:
        require_result_context_bindings(
            engine_name="Vina",
            manifest_execution_id=manifest.execution_id,
            execution_id=execution_id,
            manifest_compound_id=manifest.compound_id,
            request_compound_id=request.compound.compound_id,
            manifest_receptor_state_id=manifest.receptor_state_id,
            request_receptor_state_id=request.receptor_state.receptor_state_id,
            manifest_input_artifacts=manifest.input_artifacts,
            resolved_input_artifacts=input_artifacts,
        )
    except ValueError as exc:
        raise VinaResultContextError(str(exc)) from exc

    pose_count = len(parsed_output.poses)
    if len(manifest.pose_id_pool) < pose_count:
        raise VinaResultContextError(
            "Context manifest pose_id_pool does not contain enough reserved "
            "identities for the parsed Vina poses."
        )

    return VinaResultAssemblyContext(
        result_id=manifest.result_id,
        pose_ids=manifest.pose_id_pool[:pose_count],
        coordinate_frame=manifest.coordinate_frame,
        ligand_atom_map=manifest.ligand_atom_map,
    )


def _associated_artifact_from_bytes(
    *,
    role: str,
    content: bytes,
) -> AssociatedArtifactDigest:
    """Create provenance identity from exact artifact bytes."""
    return AssociatedArtifactDigest(
        role=role,
        sha256=hashlib.sha256(content).hexdigest(),
    )


class VinaJsonResultContextResolver:
    """Load and validate one deterministic JSON context sidecar per execution."""

    __slots__ = ("_context_root",)

    def __init__(self, *, context_root: Path) -> None:
        """Configure an absolute directory containing versioned context sidecars."""
        if not has_runtime_type(context_root, Path):
            raise ValueError("context_root must be a pathlib.Path.")
        if not context_root.is_absolute():
            raise ValueError("context_root must be an absolute path.")
        self._context_root = context_root

    def __call__(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parsed_output: VinaPdbqtOutput,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> VinaResultContextResolution:
        """Resolve one assembly context and sidecar provenance."""
        try:
            _validate_execution_id(execution_id)
            path = self._context_root / f"{execution_id}_vina_result_context.json"
            content = path.read_bytes()
            associated_artifact = _associated_artifact_from_bytes(
                role="vina_result_context",
                content=content,
            )
            text = content.decode("utf-8")
            manifest = parse_vina_result_context_manifest(text)
            return VinaResultContextResolution(
                context=resolve_vina_result_context(
                    manifest=manifest,
                    execution_id=execution_id,
                    request=request,
                    parsed_output=parsed_output,
                    input_artifacts=input_artifacts,
                ),
                associated_artifacts=(associated_artifact,),
            )
        except VinaResultContextError:
            raise
        except (OSError, ValueError) as exc:
            raise VinaResultContextError(
                f"Vina result context could not be resolved: {exc}"
            ) from exc
