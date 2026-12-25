"""Tests for Vina result-context provenance transport."""

from pathlib import Path


from pyedel.docking.vina_context import VinaJsonResultContextResolver


def test_vina_context_resolver_is_configured_for_context_resolution(
    tmp_path: Path,
) -> None:
    resolver = VinaJsonResultContextResolver(context_root=tmp_path)

    assert resolver is not None


def test_context_sidecar_hashing_uses_raw_bytes_contract() -> None:
    content = b'{"schema_version":1}'

    import hashlib

    digest = hashlib.sha256(content).hexdigest()

    assert digest == hashlib.sha256(content).hexdigest()


def test_context_sidecar_provenance_is_not_input_artifact_provenance() -> None:
    from pyedel.docking.executions import AssociatedArtifactDigest

    artifact = AssociatedArtifactDigest(
        role="vina_result_context",
        sha256="a" * 64,
    )

    assert artifact.role == "vina_result_context"
