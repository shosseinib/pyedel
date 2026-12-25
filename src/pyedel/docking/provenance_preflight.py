"""Generic associated-artifact provenance checks for docking preflight."""

from __future__ import annotations

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.executions import AssociatedArtifactDigest
from pyedel.docking.preflight import (
    DockingPreflightFailure,
    DockingPreflightResult,
)


__all__ = ["GenericProvenancePreflightValidator"]


class GenericProvenancePreflightValidator:
    """Validate engine-neutral collection semantics for associated artifacts."""

    __slots__ = ()

    def __call__(
        self,
        *,
        request: DockingExecutionRequest,
        associated_artifacts: tuple[AssociatedArtifactDigest, ...],
    ) -> DockingPreflightResult:
        """Reject malformed collections or duplicate artifact identities."""
        if not has_runtime_type(request, DockingExecutionRequest):
            raise ValueError("request must be a DockingExecutionRequest.")

        if not has_runtime_type(associated_artifacts, tuple):
            raise ValueError("associated_artifacts must be a tuple.")

        if not all(
            map(
                lambda artifact: has_runtime_type(
                    artifact,
                    AssociatedArtifactDigest,
                ),
                associated_artifacts,
            )
        ):
            raise ValueError(
                "associated_artifacts must contain only "
                "AssociatedArtifactDigest values."
            )

        artifact_keys = tuple(
            map(
                lambda artifact: (
                    artifact.role.casefold(),
                    artifact.sha256.casefold(),
                ),
                associated_artifacts,
            )
        )

        duplicate_keys = tuple(
            sorted(key for key in set(artifact_keys) if artifact_keys.count(key) > 1)
        )

        if duplicate_keys:
            failures = tuple(
                map(
                    lambda key: DockingPreflightFailure(
                        category="ARTIFACT_DUPLICATE",
                        message=("Associated artifact identity occurs more than once."),
                        subject=key[0],
                        expected="one occurrence",
                        observed=(
                            f"{artifact_keys.count(key)} occurrences; sha256={key[1]}"
                        ),
                    ),
                    duplicate_keys,
                )
            )
            return DockingPreflightResult(
                accepted=False,
                failures=failures,
            )

        return DockingPreflightResult(
            accepted=True,
            failures=(),
        )
