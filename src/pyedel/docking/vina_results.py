"""AutoDock Vina result assembly into engine-independent docking contracts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.base import DockingExecutionRequest
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingLoadedResult,
    InputArtifactDigest,
)
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
    require_exact_atom_mapping_coverage,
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
from pyedel.docking.vina_pdbqt import (
    VinaPdbqtOutput,
    VinaPdbqtPose,
    VinaPdbqtScore,
    parse_vina_pdbqt,
)


__all__ = [
    "VinaAuxiliaryAtomReference",
    "VinaCompoundAtomReference",
    "VinaLigandAtomMap",
    "VinaPdbqtResultLoader",
    "VinaResultAssemblyContext",
    "VinaResultContextResolution",
    "VinaResultContextError",
    "VinaResultContextResolver",
    "assemble_vina_result",
]


type VinaLigandAtomReference = VinaCompoundAtomReference | VinaAuxiliaryAtomReference


class VinaResultContextError(ValueError):
    """Missing, malformed, or execution-inconsistent Vina result context."""


_VINA_AFFINITY_TERM = DockingScoreTerm(
    name="vina_affinity",
    unit="kcal/mol",
    direction=ScoreDirection.LOWER_IS_BETTER,
)
_VINA_INTER_PLUS_INTRA_TERM = DockingScoreTerm(
    name="vina_inter_plus_intra",
    unit="kcal/mol",
)
_VINA_INTER_TERM = DockingScoreTerm(
    name="vina_inter",
    unit="kcal/mol",
)
_VINA_INTRA_TERM = DockingScoreTerm(
    name="vina_intra",
    unit="kcal/mol",
)
_VINA_CONF_INDEPENDENT_TERM = DockingScoreTerm(
    name="vina_conf_independent",
    unit="kcal/mol",
)
_VINA_UNBOUND_TERM = DockingScoreTerm(
    name="vina_unbound",
    unit="kcal/mol",
)
_VINARDO_AFFINITY_TERM = DockingScoreTerm(
    name="vinardo_affinity",
    unit="kcal/mol",
    direction=ScoreDirection.LOWER_IS_BETTER,
)
_VINARDO_INTER_PLUS_INTRA_TERM = DockingScoreTerm(
    name="vinardo_inter_plus_intra",
    unit="kcal/mol",
)
_VINARDO_INTER_TERM = DockingScoreTerm(
    name="vinardo_inter",
    unit="kcal/mol",
)
_VINARDO_INTRA_TERM = DockingScoreTerm(
    name="vinardo_intra",
    unit="kcal/mol",
)
_VINARDO_CONF_INDEPENDENT_TERM = DockingScoreTerm(
    name="vinardo_conf_independent",
    unit="kcal/mol",
)
_VINARDO_UNBOUND_TERM = DockingScoreTerm(
    name="vinardo_unbound",
    unit="kcal/mol",
)
_VINA_RMSD_LOWER_BOUND_TERM = PoseMetricTerm(
    name="vina_rmsd_lower_bound_from_best_mode",
    unit="angstrom",
)
_VINA_RMSD_UPPER_BOUND_TERM = PoseMetricTerm(
    name="vina_rmsd_upper_bound_from_best_mode",
    unit="angstrom",
)


def _positive_integer(field_name: str, value: object) -> int:
    """Return one strict positive integer."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")
    return value


def _clean_text(field_name: str, value: str) -> None:
    """Validate required text without rewriting stored content."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not value:
        raise ValueError(f"{field_name} must not be empty.")
    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaCompoundAtomReference:
    """Explicit mapping from one Vina PDBQT atom to a compound pose atom."""

    pdbqt_serial: int
    local_atom_index: int
    atomic_number: int

    def __post_init__(self) -> None:
        """Validate one physical compound-atom mapping."""
        _positive_integer("pdbqt_serial", self.pdbqt_serial)
        _positive_integer("local_atom_index", self.local_atom_index)
        atomic_number = _positive_integer("atomic_number", self.atomic_number)
        if atomic_number > 118:
            raise ValueError("atomic_number must be between 1 and 118.")


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaAuxiliaryAtomReference:
    """Mark one Vina ligand PDBQT atom as non-compound auxiliary geometry."""

    pdbqt_serial: int

    def __post_init__(self) -> None:
        """Validate one explicitly auxiliary PDBQT atom serial."""
        _positive_integer("pdbqt_serial", self.pdbqt_serial)


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaLigandAtomMap:
    """Complete explicit mapping for ligand-side atoms written by Vina."""

    references: tuple[VinaLigandAtomReference, ...]

    def __post_init__(self) -> None:
        """Validate complete immutable mapping metadata."""
        if not has_runtime_type(self.references, tuple):
            raise ValueError("references must be a tuple.")
        if not self.references:
            raise ValueError("references must not be empty.")
        if not all(
            map(
                lambda reference: has_runtime_type(
                    reference,
                    (VinaCompoundAtomReference, VinaAuxiliaryAtomReference),
                ),
                self.references,
            )
        ):
            raise ValueError(
                "Every references item must be a Vina compound or auxiliary "
                "atom reference."
            )

        pdbqt_serials = tuple(
            map(lambda reference: reference.pdbqt_serial, self.references)
        )
        if len(set(pdbqt_serials)) != len(pdbqt_serials):
            raise ValueError("references must not repeat a PDBQT atom serial.")

        compound_references = tuple(
            filter(
                lambda reference: isinstance(
                    reference,
                    VinaCompoundAtomReference,
                ),
                self.references,
            )
        )
        if not compound_references:
            raise ValueError("references must contain at least one compound atom.")

        local_indices = tuple(
            reference.local_atom_index
            for reference in compound_references
            if isinstance(reference, VinaCompoundAtomReference)
        )
        if len(set(local_indices)) != len(local_indices):
            raise ValueError(
                "compound atom references must not repeat local_atom_index."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaResultAssemblyContext:
    """Explicit non-engine facts required to construct PyEDEL result identity."""

    result_id: str
    pose_ids: tuple[str, ...]
    coordinate_frame: CoordinateFrameIdentity
    ligand_atom_map: VinaLigandAtomMap

    def __post_init__(self) -> None:
        """Validate context shape without allocating or rewriting identities."""
        _clean_text("result_id", self.result_id)

        if not has_runtime_type(self.pose_ids, tuple):
            raise ValueError("pose_ids must be a tuple.")
        if not self.pose_ids:
            raise ValueError("pose_ids must not be empty.")
        tuple(map(lambda value: _clean_text("pose_id", value), self.pose_ids))
        if len(set(self.pose_ids)) != len(self.pose_ids):
            raise ValueError("pose_ids must not contain duplicates.")

        if not has_runtime_type(self.coordinate_frame, CoordinateFrameIdentity):
            raise ValueError("coordinate_frame must be a CoordinateFrameIdentity.")
        if not has_runtime_type(self.ligand_atom_map, VinaLigandAtomMap):
            raise ValueError("ligand_atom_map must be a VinaLigandAtomMap.")


@dataclass(frozen=True, slots=True, kw_only=True)
class VinaResultContextResolution:
    """Resolved Vina context together with supporting provenance artifacts."""

    context: VinaResultAssemblyContext
    associated_artifacts: tuple[AssociatedArtifactDigest, ...]

    def __post_init__(self) -> None:
        """Validate associated artifact provenance transport."""
        if not has_runtime_type(self.associated_artifacts, tuple):
            raise ValueError("associated_artifacts must be a tuple.")
        if not all(
            map(
                lambda artifact: has_runtime_type(
                    artifact,
                    AssociatedArtifactDigest,
                ),
                self.associated_artifacts,
            )
        ):
            raise ValueError(
                "associated_artifacts must contain only "
                "AssociatedArtifactDigest values."
            )


class VinaResultContextResolver(Protocol):
    """Resolve atom identity, frame, and internal IDs outside the Vina parser."""

    def __call__(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parsed_output: VinaPdbqtOutput,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> VinaResultContextResolution:
        """Return explicit assembly context and provenance for one parsed Vina output."""
        ...


def _reference_index(
    atom_map: VinaLigandAtomMap,
) -> dict[int, VinaLigandAtomReference]:
    """Index one validated atom map by PDBQT serial."""
    return {reference.pdbqt_serial: reference for reference in atom_map.references}


def _pose_geometry(
    *,
    pose: VinaPdbqtPose,
    context: VinaResultAssemblyContext,
) -> PoseGeometry:
    """Project explicitly mapped physical ligand atoms into standardized geometry."""
    references = _reference_index(context.ligand_atom_map)
    require_exact_atom_mapping_coverage(
        source_serials=tuple(map(lambda atom: atom.serial, pose.ligand_atoms)),
        mapped_serials=tuple(references),
        mapping_name="Vina ligand atom mapping",
        source_name="every ligand-side PDBQT atom serial",
    )

    coordinates: list[PoseAtomCoordinate] = []
    for atom in pose.ligand_atoms:
        reference = references[atom.serial]
        if isinstance(reference, VinaAuxiliaryAtomReference):
            continue

        coordinates.append(
            PoseAtomCoordinate(
                local_atom_index=reference.local_atom_index,
                atomic_number=reference.atomic_number,
                x=atom.x,
                y=atom.y,
                z=atom.z,
            )
        )

    if not coordinates:
        raise ValueError(
            "Vina ligand atom mapping must retain at least one compound atom."
        )

    return PoseGeometry(
        coordinate_frame=context.coordinate_frame,
        atoms=tuple(
            sorted(
                coordinates,
                key=lambda coordinate: coordinate.local_atom_index,
            )
        ),
    )


def _score_terms(
    scoring: Literal["vina", "vinardo"],
) -> tuple[DockingScoreTerm, ...]:
    """Return score-term semantics for the executed Vina scoring function."""
    if scoring == "vina":
        return (
            _VINA_AFFINITY_TERM,
            _VINA_INTER_PLUS_INTRA_TERM,
            _VINA_INTER_TERM,
            _VINA_INTRA_TERM,
            _VINA_CONF_INDEPENDENT_TERM,
            _VINA_UNBOUND_TERM,
        )
    if scoring == "vinardo":
        return (
            _VINARDO_AFFINITY_TERM,
            _VINARDO_INTER_PLUS_INTRA_TERM,
            _VINARDO_INTER_TERM,
            _VINARDO_INTRA_TERM,
            _VINARDO_CONF_INDEPENDENT_TERM,
            _VINARDO_UNBOUND_TERM,
        )
    raise ValueError("scoring must be either 'vina' or 'vinardo'.")


def _docking_scores(
    score: VinaPdbqtScore | None,
    *,
    scoring: Literal["vina", "vinardo"],
) -> tuple[DockingScore, ...]:
    """Project source-reported energies with explicit scoring provenance."""
    if score is None:
        return ()

    terms = _score_terms(scoring)
    values = (
        score.affinity,
        score.inter_plus_intra,
        score.inter,
        score.intra,
        score.conf_independent,
        score.unbound,
    )
    return tuple(
        DockingScore(term=term, value=value)
        for term, value in zip(terms, values, strict=True)
        if value is not None
    )


def _pose_metrics(
    score: VinaPdbqtScore | None,
) -> tuple[PoseMetric, ...]:
    """Preserve Vina RMSD bounds as pose metrics, not docking scores."""
    if score is None:
        return ()

    return (
        PoseMetric(
            term=_VINA_RMSD_LOWER_BOUND_TERM,
            value=score.rmsd_lower_bound,
        ),
        PoseMetric(
            term=_VINA_RMSD_UPPER_BOUND_TERM,
            value=score.rmsd_upper_bound,
        ),
    )


def _pose_result(
    *,
    pose_id: str,
    parsed_pose: VinaPdbqtPose,
    request: DockingExecutionRequest,
    context: VinaResultAssemblyContext,
    scoring: Literal["vina", "vinardo"],
) -> DockingPoseResult:
    """Construct one engine-independent pose result from one parsed Vina pose."""
    pose = PoseIdentity(
        pose_id=pose_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        geometry=_pose_geometry(
            pose=parsed_pose,
            context=context,
        ),
    )
    return DockingPoseResult(
        pose=pose,
        scores=_docking_scores(parsed_pose.score, scoring=scoring),
        metrics=_pose_metrics(parsed_pose.score),
        rank=parsed_pose.model_number,
    )


def assemble_vina_result(
    *,
    parsed_output: VinaPdbqtOutput,
    request: DockingExecutionRequest,
    context: VinaResultAssemblyContext,
    scoring: Literal["vina", "vinardo"] = "vina",
) -> DockingResultIdentity:
    """Purely assemble one parsed Vina output into PyEDEL result contracts."""
    if not has_runtime_type(parsed_output, VinaPdbqtOutput):
        raise ValueError("parsed_output must be a VinaPdbqtOutput.")
    if not has_runtime_type(request, DockingExecutionRequest):
        raise ValueError("request must be a DockingExecutionRequest.")
    if not has_runtime_type(context, VinaResultAssemblyContext):
        raise ValueError("context must be a VinaResultAssemblyContext.")
    _score_terms(scoring)

    if len(context.pose_ids) != len(parsed_output.poses):
        raise ValueError(
            "pose_ids must contain exactly one identity for every parsed pose."
        )

    pose_results = tuple(
        map(
            lambda item: _pose_result(
                pose_id=item[0],
                parsed_pose=item[1],
                request=request,
                context=context,
                scoring=scoring,
            ),
            zip(context.pose_ids, parsed_output.poses, strict=True),
        )
    )
    return DockingResultIdentity(
        result_id=context.result_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        pose_results=pose_results,
    )


def apply_vina_scoring_provenance(
    loaded_result: DockingLoadedResult,
    *,
    scoring: Literal["vina", "vinardo"],
) -> DockingLoadedResult:
    """Retag known Vina score terms using authoritative execution provenance."""
    if not has_runtime_type(loaded_result, DockingLoadedResult):
        raise ValueError("loaded_result must be a DockingLoadedResult.")

    target_terms = _score_terms(scoring)
    vina_terms = _score_terms("vina")
    vinardo_terms = _score_terms("vinardo")
    target_by_position = {
        source.name.casefold(): target
        for sources, target in zip(
            zip(vina_terms, vinardo_terms, strict=True),
            target_terms,
            strict=True,
        )
        for source in sources
    }

    def retag_score(score: DockingScore) -> DockingScore:
        term = target_by_position.get(score.term.name.casefold())
        if term is None:
            return score
        return DockingScore(term=term, value=score.value)

    pose_results = tuple(
        DockingPoseResult(
            pose=pose_result.pose,
            scores=tuple(map(retag_score, pose_result.scores)),
            metrics=pose_result.metrics,
            rank=pose_result.rank,
        )
        for pose_result in loaded_result.result.pose_results
    )
    result = DockingResultIdentity(
        result_id=loaded_result.result.result_id,
        compound=loaded_result.result.compound,
        receptor_state=loaded_result.result.receptor_state,
        pose_results=pose_results,
    )
    return DockingLoadedResult(
        result=result,
        associated_artifacts=loaded_result.associated_artifacts,
    )


class VinaPdbqtResultLoader:
    """Effect boundary reading Vina PDBQT before pure result assembly."""

    __slots__ = ("_context_resolver",)

    def __init__(
        self,
        *,
        context_resolver: VinaResultContextResolver,
    ) -> None:
        """Configure an internal resolver for non-engine result identity facts."""
        if not callable(context_resolver):
            raise ValueError("context_resolver must be callable.")
        self._context_resolver = context_resolver

    def __call__(
        self,
        *,
        execution_id: str,
        output_path: Path,
        request: DockingExecutionRequest,
        input_artifacts: tuple[InputArtifactDigest, ...],
        scoring: Literal["vina", "vinardo"] = "vina",
    ) -> DockingLoadedResult:
        """Read, parse, resolve context, and assemble one Vina PDBQT result."""
        if not has_runtime_type(output_path, Path):
            raise ValueError("output_path must be a pathlib.Path.")
        if not has_runtime_type(request, DockingExecutionRequest):
            raise ValueError("request must be a DockingExecutionRequest.")
        if not has_runtime_type(input_artifacts, tuple) or not all(
            map(
                lambda artifact: has_runtime_type(artifact, InputArtifactDigest),
                input_artifacts,
            )
        ):
            raise ValueError(
                "input_artifacts must be a tuple of InputArtifactDigest values."
            )

        text = output_path.read_text(encoding="utf-8")
        parsed_output = parse_vina_pdbqt(text)
        try:
            resolution = self._context_resolver(
                execution_id=execution_id,
                request=request,
                parsed_output=parsed_output,
                input_artifacts=input_artifacts,
            )
            if isinstance(resolution, VinaResultAssemblyContext):
                context = resolution
                associated_artifacts: tuple[AssociatedArtifactDigest, ...] = ()
            elif has_runtime_type(resolution, VinaResultContextResolution):
                context = resolution.context
                associated_artifacts = resolution.associated_artifacts
            else:
                raise VinaResultContextError(
                    "context_resolver must return a VinaResultAssemblyContext "
                    "or VinaResultContextResolution."
                )

            return DockingLoadedResult(
                result=assemble_vina_result(
                    parsed_output=parsed_output,
                    request=request,
                    context=context,
                    scoring=scoring,
                ),
                associated_artifacts=associated_artifacts,
            )
        except VinaResultContextError:
            raise
        except (OSError, ValueError) as exc:
            raise VinaResultContextError(
                f"Vina result context could not be applied: {exc}"
            ) from exc
