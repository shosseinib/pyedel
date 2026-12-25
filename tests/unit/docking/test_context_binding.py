"""Unit tests for the shared result-context binding contract."""

import pytest

from pyedel.docking.context_binding import require_result_context_bindings
from pyedel.docking.executions import InputArtifactDigest


def _artifacts(
    *,
    ligand_sha256: str = "b" * 64,
) -> tuple[InputArtifactDigest, ...]:
    return (
        InputArtifactDigest(role="receptor", sha256="a" * 64),
        InputArtifactDigest(role="ligand", sha256=ligand_sha256),
    )


def _require_bindings(
    *,
    execution_id: str = "DEXEC_000001",
    request_compound_id: str = "CMPD_000001",
    request_receptor_state_id: str = "RSTATE_000001",
    resolved_input_artifacts: tuple[InputArtifactDigest, ...] | None = None,
) -> None:
    require_result_context_bindings(
        engine_name="Vina",
        manifest_execution_id="DEXEC_000001",
        execution_id=execution_id,
        manifest_compound_id="CMPD_000001",
        request_compound_id=request_compound_id,
        manifest_receptor_state_id="RSTATE_000001",
        request_receptor_state_id=request_receptor_state_id,
        manifest_input_artifacts=_artifacts(),
        resolved_input_artifacts=(
            tuple(reversed(_artifacts()))
            if resolved_input_artifacts is None
            else resolved_input_artifacts
        ),
    )


def test_shared_result_context_binding_accepts_exact_semantic_identity() -> None:
    _require_bindings()


@pytest.mark.parametrize(
    (
        "execution_id",
        "request_compound_id",
        "request_receptor_state_id",
        "resolved_input_artifacts",
        "message",
    ),
    (
        (
            "DEXEC_000002",
            "CMPD_000001",
            "RSTATE_000001",
            None,
            "execution_id does not match",
        ),
        (
            "DEXEC_000001",
            "CMPD_000002",
            "RSTATE_000001",
            None,
            "compound_id does not match",
        ),
        (
            "DEXEC_000001",
            "CMPD_000001",
            "RSTATE_000002",
            None,
            "receptor_state_id does not match",
        ),
        (
            "DEXEC_000001",
            "CMPD_000001",
            "RSTATE_000001",
            _artifacts(ligand_sha256="c" * 64),
            "input_artifacts do not match",
        ),
    ),
)
def test_shared_result_context_binding_rejects_each_identity_dimension(
    execution_id: str,
    request_compound_id: str,
    request_receptor_state_id: str,
    resolved_input_artifacts: tuple[InputArtifactDigest, ...] | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        _require_bindings(
            execution_id=execution_id,
            request_compound_id=request_compound_id,
            request_receptor_state_id=request_receptor_state_id,
            resolved_input_artifacts=resolved_input_artifacts,
        )
