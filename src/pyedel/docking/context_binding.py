"""Engine-neutral provenance binding checks for docking result contexts."""

from pyedel.docking.executions import InputArtifactDigest


__all__: list[str] = []


def _artifact_signature(
    artifacts: tuple[InputArtifactDigest, ...],
) -> tuple[tuple[str, str], ...]:
    """Return order-independent normalized identity for hashed input artifacts."""
    return tuple(
        sorted(
            map(
                lambda artifact: (
                    artifact.role.casefold(),
                    artifact.sha256.casefold(),
                ),
                artifacts,
            )
        )
    )


def require_result_context_bindings(
    *,
    engine_name: str,
    manifest_execution_id: str,
    execution_id: str,
    manifest_compound_id: str,
    request_compound_id: str,
    manifest_receptor_state_id: str,
    request_receptor_state_id: str,
    manifest_input_artifacts: tuple[InputArtifactDigest, ...],
    resolved_input_artifacts: tuple[InputArtifactDigest, ...],
) -> None:
    """Require one context manifest to bind exactly to its execution inputs."""
    if manifest_execution_id != execution_id:
        raise ValueError(
            f"Context manifest execution_id does not match the {engine_name} execution."
        )
    if manifest_compound_id != request_compound_id:
        raise ValueError(
            "Context manifest compound_id does not match the execution request."
        )
    if manifest_receptor_state_id != request_receptor_state_id:
        raise ValueError(
            "Context manifest receptor_state_id does not match the execution request."
        )
    if _artifact_signature(manifest_input_artifacts) != _artifact_signature(
        resolved_input_artifacts
    ):
        raise ValueError(
            "Context manifest input_artifacts do not match the hashed "
            f"{engine_name} inputs."
        )
