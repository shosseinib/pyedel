"""Engine-neutral scoring of an existing pose with independent lineage."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Protocol, TypeVar

from pyedel.config import RuntimeConfig

from .executions import DockingEngineIdentity, InputArtifactDigest, OutputArtifactDigest
from .poses import PoseIdentity
from .results import DockingScore


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedPoseScoringRequest:
    pose: PoseIdentity
    source_execution_id: str
    source_result_id: str
    source_artifact: Path
    source_sha256: str
    source_selector: int
    producer: DockingEngineIdentity
    prepared_ligand: Path
    ligand_sha256: str
    prepared_receptor: Path
    receptor_sha256: str


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedPoseScoringSuccess:
    evaluation_id: str
    request: FixedPoseScoringRequest
    scorer: DockingEngineIdentity
    scoring_method: str
    executable_sha256: str
    scores: tuple[DockingScore, ...]
    diagnostics: tuple[tuple[str, float], ...]
    inputs: tuple[InputArtifactDigest, ...]
    outputs: tuple[OutputArtifactDigest, ...]
    started_at: datetime
    finished_at: datetime
    directory: Path


@dataclass(frozen=True, slots=True, kw_only=True)
class FixedPoseScoringFailure:
    evaluation_id: str
    request: FixedPoseScoringRequest
    stage: str
    diagnostic: str
    directory: Path | None


FixedPoseScoringOutcome = FixedPoseScoringSuccess | FixedPoseScoringFailure
_ParametersT = TypeVar("_ParametersT", contravariant=True)


class FixedPoseScoringAdapter(Protocol[_ParametersT]):
    def evaluate(
        self,
        *,
        evaluation_id: str,
        request: FixedPoseScoringRequest,
        parameters: _ParametersT,
        runtime: RuntimeConfig,
    ) -> FixedPoseScoringOutcome: ...
