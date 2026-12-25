"""Unit tests for generic associated-artifact provenance preflight."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import pytest

from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import (
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.docking.base import (
    DockingExecutionRequest,
    DockingInputArtifact,
)
from pyedel.docking.executions import AssociatedArtifactDigest
from pyedel.docking.preflight import DockingPreflightValidator
from pyedel.docking.provenance_preflight import (
    GenericProvenancePreflightValidator,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="example ligand",
    )


def _target() -> TargetIdentity:
    return TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(
            taxonomy_id=9606,
            scientific_name="Homo sapiens",
        ),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt",
            value="P24941",
        ),
    )


def _receptor_state() -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=_target(),
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
            ),
            chains=(
                StructureChainReference(
                    label_asym_id="A",
                    auth_asym_id="A",
                ),
            ),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _request(tmp_path: Path) -> DockingExecutionRequest:
    return DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=(
            DockingInputArtifact(
                role="receptor",
                path=tmp_path / "receptor.pdbqt",
            ),
            DockingInputArtifact(
                role="ligand",
                path=tmp_path / "ligand.pdbqt",
            ),
        ),
    )


def _accepts_validator(
    validator: DockingPreflightValidator,
) -> DockingPreflightValidator:
    return validator


def test_validator_satisfies_preflight_protocol_contract() -> None:
    validator = _accepts_validator(GenericProvenancePreflightValidator())

    assert callable(validator)


def test_accepts_valid_artifact_provenance(tmp_path: Path) -> None:
    result = GenericProvenancePreflightValidator()(
        request=_request(tmp_path),
        associated_artifacts=(
            AssociatedArtifactDigest(
                role="context",
                sha256="a" * 64,
            ),
        ),
    )

    assert result.accepted is True
    assert result.failures == ()


def test_accepts_empty_associated_artifact_collection(tmp_path: Path) -> None:
    result = GenericProvenancePreflightValidator()(
        request=_request(tmp_path),
        associated_artifacts=(),
    )

    assert result.accepted is True
    assert result.failures == ()


def test_rejects_duplicate_artifact_identity(tmp_path: Path) -> None:
    artifact = AssociatedArtifactDigest(
        role="context",
        sha256="a" * 64,
    )

    result = GenericProvenancePreflightValidator()(
        request=_request(tmp_path),
        associated_artifacts=(artifact, artifact),
    )

    assert result.accepted is False
    assert result.failures[0].category == "ARTIFACT_DUPLICATE"
    assert result.failures[0].subject == "context"
    assert result.failures[0].expected == "one occurrence"
    assert "2 occurrences" in (result.failures[0].observed or "")


def test_duplicate_detection_is_case_insensitive(tmp_path: Path) -> None:
    result = GenericProvenancePreflightValidator()(
        request=_request(tmp_path),
        associated_artifacts=(
            AssociatedArtifactDigest(
                role="Context",
                sha256="A" * 64,
            ),
            AssociatedArtifactDigest(
                role="context",
                sha256="a" * 64,
            ),
        ),
    )

    assert result.accepted is False
    assert len(result.failures) == 1


def test_rejects_non_tuple_collection(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="must be a tuple"):
        GenericProvenancePreflightValidator()(
            request=_request(tmp_path),
            associated_artifacts=cast(
                tuple[AssociatedArtifactDigest, ...],
                [
                    AssociatedArtifactDigest(
                        role="context",
                        sha256="a" * 64,
                    )
                ],
            ),
        )


def test_rejects_invalid_artifact_member(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="AssociatedArtifactDigest"):
        GenericProvenancePreflightValidator()(
            request=_request(tmp_path),
            associated_artifacts=cast(
                tuple[AssociatedArtifactDigest, ...],
                (object(),),
            ),
        )
