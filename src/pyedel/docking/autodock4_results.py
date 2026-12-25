"""AutoDock4 DLG result assembly into engine-independent docking contracts."""

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pyedel.docking._validation import has_runtime_type
from pyedel.docking.autodock4_dlg import (
    AutoDock4DlgConformation,
    AutoDock4DlgEnergyBreakdown,
    AutoDock4DlgOutput,
    AutoDock4DlgRmsdEntry,
    AutoDock4DlgRun,
    parse_autodock4_all_runs,
    parse_autodock4_dlg,
)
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
from pyedel.docking._autodock4_terms import (
    AUTODOCK4_VDW_HBOND_DESOLV_TERM,
    AUTODOCK4_ELECTROSTATIC_TERM,
    AUTODOCK4_FINAL_INTERNAL_TERM,
    AUTODOCK4_TORSIONAL_FREE_ENERGY_TERM,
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


__all__ = [
    "AutoDock4AuxiliaryAtomReference",
    "AutoDock4CompoundAtomReference",
    "AutoDock4DlgResultLoader",
    "AutoDock4LigandAtomMap",
    "AutoDock4PoseIdAssignment",
    "AutoDock4ResultAssemblyContext",
    "AutoDock4ResultContextError",
    "AutoDock4ResultContextResolution",
    "AutoDock4ResultContextResolver",
    "assemble_autodock4_result",
    "assemble_autodock4_all_run_result",
]


type AutoDock4LigandAtomReference = (
    AutoDock4CompoundAtomReference | AutoDock4AuxiliaryAtomReference
)


class AutoDock4ResultContextError(ValueError):
    """Missing, malformed, or execution-inconsistent AutoDock4 result context."""


_AUTODOCK4_BINDING_FREE_ENERGY_TERM = DockingScoreTerm(
    name="autodock4_estimated_free_energy_of_binding",
    unit="kcal/mol",
    direction=ScoreDirection.LOWER_IS_BETTER,
)
_AUTODOCK4_FINAL_INTERMOLECULAR_TERM = DockingScoreTerm(
    name="autodock4_final_intermolecular_energy",
    unit="kcal/mol",
)
_AUTODOCK4_UNBOUND_SYSTEM_TERM = DockingScoreTerm(
    name="autodock4_unbound_system_energy",
    unit="kcal/mol",
)
_AUTODOCK4_CLUSTER_RMSD_TERM = PoseMetricTerm(
    name="autodock4_cluster_rmsd_from_cluster_representative",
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
class AutoDock4CompoundAtomReference:
    """Explicit mapping from one AutoDock4 DLG atom to a compound pose atom."""

    dlg_serial: int
    local_atom_index: int
    atomic_number: int

    def __post_init__(self) -> None:
        """Validate one physical compound-atom mapping."""
        _positive_integer("dlg_serial", self.dlg_serial)
        _positive_integer("local_atom_index", self.local_atom_index)
        atomic_number = _positive_integer("atomic_number", self.atomic_number)
        if atomic_number > 118:
            raise ValueError("atomic_number must be between 1 and 118.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4AuxiliaryAtomReference:
    """Mark one AutoDock4 DLG atom as non-compound auxiliary geometry."""

    dlg_serial: int

    def __post_init__(self) -> None:
        """Validate one explicitly auxiliary DLG atom serial."""
        _positive_integer("dlg_serial", self.dlg_serial)


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4LigandAtomMap:
    """Complete explicit mapping for ligand-side atoms written in the DLG."""

    references: tuple[AutoDock4LigandAtomReference, ...]

    def __post_init__(self) -> None:
        """Validate immutable atom-mapping metadata."""
        if not has_runtime_type(self.references, tuple):
            raise ValueError("references must be a tuple.")
        if not self.references:
            raise ValueError("references must not be empty.")
        if not all(
            map(
                lambda reference: has_runtime_type(
                    reference,
                    (
                        AutoDock4CompoundAtomReference,
                        AutoDock4AuxiliaryAtomReference,
                    ),
                ),
                self.references,
            )
        ):
            raise ValueError(
                "Every references item must be an AutoDock4 compound or "
                "auxiliary atom reference."
            )

        dlg_serials = tuple(
            map(lambda reference: reference.dlg_serial, self.references)
        )
        if len(set(dlg_serials)) != len(dlg_serials):
            raise ValueError("references must not repeat a DLG atom serial.")

        compound_references = tuple(
            filter(
                lambda reference: isinstance(
                    reference,
                    AutoDock4CompoundAtomReference,
                ),
                self.references,
            )
        )
        if not compound_references:
            raise ValueError("references must contain at least one compound atom.")

        local_indices = tuple(
            reference.local_atom_index
            for reference in compound_references
            if isinstance(reference, AutoDock4CompoundAtomReference)
        )
        if len(set(local_indices)) != len(local_indices):
            raise ValueError(
                "compound atom references must not repeat local_atom_index."
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4PoseIdAssignment:
    """Bind one source-native AutoDock4 run number to one PyEDEL pose ID."""

    run_number: int
    pose_id: str

    def __post_init__(self) -> None:
        """Validate one run-to-pose identity assignment."""
        _positive_integer("run_number", self.run_number)
        _clean_text("pose_id", self.pose_id)


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4ResultAssemblyContext:
    """Explicit non-engine facts required to construct a PyEDEL result."""

    result_id: str
    pose_assignments: tuple[AutoDock4PoseIdAssignment, ...]
    coordinate_frame: CoordinateFrameIdentity
    ligand_atom_map: AutoDock4LigandAtomMap

    def __post_init__(self) -> None:
        """Validate context shape without allocating or rewriting identities."""
        _clean_text("result_id", self.result_id)
        if not has_runtime_type(self.pose_assignments, tuple):
            raise ValueError("pose_assignments must be a tuple.")
        if not self.pose_assignments:
            raise ValueError("pose_assignments must not be empty.")
        if not all(
            map(
                lambda assignment: has_runtime_type(
                    assignment,
                    AutoDock4PoseIdAssignment,
                ),
                self.pose_assignments,
            )
        ):
            raise ValueError(
                "pose_assignments must contain only AutoDock4PoseIdAssignment values."
            )

        run_numbers = tuple(
            map(lambda assignment: assignment.run_number, self.pose_assignments)
        )
        if len(set(run_numbers)) != len(run_numbers):
            raise ValueError("pose_assignments must not repeat run_number.")

        pose_ids = tuple(
            map(lambda assignment: assignment.pose_id, self.pose_assignments)
        )
        if len(set(pose_ids)) != len(pose_ids):
            raise ValueError("pose_assignments must not repeat pose_id.")

        if not has_runtime_type(self.coordinate_frame, CoordinateFrameIdentity):
            raise ValueError("coordinate_frame must be a CoordinateFrameIdentity.")
        if not has_runtime_type(self.ligand_atom_map, AutoDock4LigandAtomMap):
            raise ValueError("ligand_atom_map must be an AutoDock4LigandAtomMap.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoDock4ResultContextResolution:
    """Resolved AutoDock4 context plus supporting provenance artifacts."""

    context: AutoDock4ResultAssemblyContext
    associated_artifacts: tuple[AssociatedArtifactDigest, ...]

    def __post_init__(self) -> None:
        """Validate context and associated-artifact provenance transport."""
        if not has_runtime_type(self.context, AutoDock4ResultAssemblyContext):
            raise ValueError("context must be an AutoDock4ResultAssemblyContext.")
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


class AutoDock4ResultContextResolver(Protocol):
    """Resolve atom identity, frame, and internal IDs outside the DLG parser."""

    def __call__(
        self,
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parsed_output: AutoDock4DlgOutput,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> AutoDock4ResultAssemblyContext | AutoDock4ResultContextResolution:
        """Return explicit assembly context and provenance for one parsed DLG."""
        ...


def _reference_index(
    atom_map: AutoDock4LigandAtomMap,
) -> dict[int, AutoDock4LigandAtomReference]:
    """Index one validated atom map by source DLG atom serial."""
    return {reference.dlg_serial: reference for reference in atom_map.references}


def _pose_assignment_index(
    context: AutoDock4ResultAssemblyContext,
) -> dict[int, str]:
    """Index explicit pose IDs by source-native AutoDock4 run number."""
    return {
        assignment.run_number: assignment.pose_id
        for assignment in context.pose_assignments
    }


def _pose_geometry(
    *,
    conformation: AutoDock4DlgConformation | AutoDock4DlgRun,
    context: AutoDock4ResultAssemblyContext,
) -> PoseGeometry:
    """Project explicitly mapped ligand atoms into standardized geometry."""
    if not conformation.atoms:
        raise ValueError(
            "AutoDock4 analyzed conformation has no coordinate records and "
            "cannot be assembled into PoseGeometry."
        )

    references = _reference_index(context.ligand_atom_map)
    require_exact_atom_mapping_coverage(
        source_serials=tuple(map(lambda atom: atom.serial, conformation.atoms)),
        mapped_serials=tuple(references),
        mapping_name="AutoDock4 ligand atom mapping",
        source_name="every analyzed DLG atom serial",
    )

    coordinates: list[PoseAtomCoordinate] = []
    for atom in conformation.atoms:
        reference = references[atom.serial]
        if isinstance(reference, AutoDock4AuxiliaryAtomReference):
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
            "AutoDock4 ligand atom mapping must retain at least one compound atom."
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


def _has_flexible_receptor_energy_terms(
    energies: AutoDock4DlgEnergyBreakdown,
) -> bool:
    """Return whether the DLG reports source-native flexible-receptor terms."""
    return any(
        value is not None
        for value in (
            energies.moving_ligand_fixed_receptor,
            energies.moving_ligand_fixed_vdw_hbond_desolv,
            energies.moving_ligand_fixed_electrostatic,
            energies.moving_ligand_moving_receptor,
            energies.moving_ligand_moving_vdw_hbond_desolv,
            energies.moving_ligand_moving_electrostatic,
            energies.internal_energy_ligand,
            energies.internal_moving_fixed_receptor,
            energies.internal_moving_moving_receptor,
        )
    )


def _docking_scores(
    energies: AutoDock4DlgEnergyBreakdown,
) -> tuple[DockingScore, ...]:
    """Project source-reported AutoDock4 energy terms without reinterpretation."""
    candidates: tuple[tuple[DockingScoreTerm, float | None], ...] = (
        (
            _AUTODOCK4_BINDING_FREE_ENERGY_TERM,
            energies.estimated_free_energy_of_binding,
        ),
        (
            _AUTODOCK4_FINAL_INTERMOLECULAR_TERM,
            energies.final_intermolecular_energy,
        ),
        (
            AUTODOCK4_VDW_HBOND_DESOLV_TERM,
            energies.vdw_hbond_desolv_energy,
        ),
        (
            AUTODOCK4_ELECTROSTATIC_TERM,
            energies.electrostatic_energy,
        ),
        (
            AUTODOCK4_FINAL_INTERNAL_TERM,
            energies.final_total_internal_energy,
        ),
        (
            AUTODOCK4_TORSIONAL_FREE_ENERGY_TERM,
            energies.torsional_free_energy,
        ),
        (
            _AUTODOCK4_UNBOUND_SYSTEM_TERM,
            energies.unbound_system_energy,
        ),
    )
    return tuple(
        DockingScore(term=term, value=value)
        for term, value in candidates
        if value is not None
    )


def _rmsd_index(
    parsed_output: AutoDock4DlgOutput,
) -> dict[int, AutoDock4DlgRmsdEntry]:
    """Index source RMSD rows by AutoDock4 run number."""
    return {row.run_number: row for row in parsed_output.rmsd_entries}


def _representative_rmsd_entry(
    *,
    conformation: AutoDock4DlgConformation,
    rmsd_index: dict[int, AutoDock4DlgRmsdEntry],
) -> AutoDock4DlgRmsdEntry:
    """Require one cluster-representative RMSD row for the conformation."""
    try:
        entry = rmsd_index[conformation.run_number]
    except KeyError as exc:
        raise ValueError(
            "AutoDock4 result assembly requires one RMSD-table row for every "
            f"analyzed conformation; missing run={conformation.run_number}."
        ) from exc

    if entry.cluster_rank != conformation.cluster_rank:
        raise ValueError(
            "AutoDock4 conformation cluster rank disagrees with its RMSD row."
        )
    if entry.sub_rank != 1:
        raise ValueError(
            "AutoDock4 normalized result assembly currently supports only "
            "the representative conformation from each cluster (sub_rank=1)."
        )
    return entry


def _pose_result(
    *,
    pose_id: str,
    conformation: AutoDock4DlgConformation,
    rmsd_entry: AutoDock4DlgRmsdEntry,
    request: DockingExecutionRequest,
    context: AutoDock4ResultAssemblyContext,
) -> DockingPoseResult:
    """Construct one engine-independent result for a cluster representative."""
    if _has_flexible_receptor_energy_terms(conformation.energies):
        raise ValueError(
            "AutoDock4 normalized result assembly currently supports only "
            "rigid-receptor DLG results; flexible-receptor energy terms were "
            "reported."
        )

    pose = PoseIdentity(
        pose_id=pose_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        geometry=_pose_geometry(
            conformation=conformation,
            context=context,
        ),
    )
    return DockingPoseResult(
        pose=pose,
        scores=_docking_scores(conformation.energies),
        metrics=(
            PoseMetric(
                term=_AUTODOCK4_CLUSTER_RMSD_TERM,
                value=rmsd_entry.cluster_rmsd,
            ),
        ),
        rank=conformation.cluster_rank,
    )


def assemble_autodock4_result(
    *,
    parsed_output: AutoDock4DlgOutput,
    request: DockingExecutionRequest,
    context: AutoDock4ResultAssemblyContext,
) -> DockingResultIdentity:
    """Purely assemble one parsed rigid-receptor DLG into PyEDEL contracts."""
    if not has_runtime_type(parsed_output, AutoDock4DlgOutput):
        raise ValueError("parsed_output must be an AutoDock4DlgOutput.")
    if not has_runtime_type(request, DockingExecutionRequest):
        raise ValueError("request must be a DockingExecutionRequest.")
    if not has_runtime_type(context, AutoDock4ResultAssemblyContext):
        raise ValueError("context must be an AutoDock4ResultAssemblyContext.")
    if not parsed_output.conformations:
        raise ValueError(
            "AutoDock4 result assembly requires at least one analyzed conformation."
        )
    if not parsed_output.rmsd_entries:
        raise ValueError(
            "AutoDock4 result assembly requires the source RMSD table so "
            "cluster-representative semantics can be verified."
        )

    assignments = _pose_assignment_index(context)
    conformation_runs = tuple(
        map(lambda item: item.run_number, parsed_output.conformations)
    )
    missing_assignments = tuple(sorted(set(conformation_runs) - set(assignments)))
    extra_assignments = tuple(sorted(set(assignments) - set(conformation_runs)))
    if missing_assignments or extra_assignments:
        raise ValueError(
            "AutoDock4 pose assignments must exactly cover analyzed run "
            f"numbers; missing={missing_assignments}, extra={extra_assignments}."
        )

    rmsd_entries = _rmsd_index(parsed_output)
    pose_results = tuple(
        _pose_result(
            pose_id=assignments[conformation.run_number],
            conformation=conformation,
            rmsd_entry=_representative_rmsd_entry(
                conformation=conformation,
                rmsd_index=rmsd_entries,
            ),
            request=request,
            context=context,
        )
        for conformation in parsed_output.conformations
    )
    return DockingResultIdentity(
        result_id=context.result_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        pose_results=pose_results,
    )


def assemble_autodock4_all_run_result(
    *,
    dlg_text: str,
    ligand_pdbqt: str,
    expected_run_count: int,
    request: DockingExecutionRequest,
    context: AutoDock4ResultAssemblyContext,
) -> DockingResultIdentity:
    """Opt-in full rigid-receptor result, retaining source run identity.

    Context must cover every run and must be bound to the verified ligand and
    receptor coordinate frame by the caller. Rank is global score competition
    rank (equal printed energies share a rank), not cluster rank. The separate
    native parser exposes the source cluster and sub-rank for every run.
    """
    runs = parse_autodock4_all_runs(
        dlg_text, ligand_pdbqt=ligand_pdbqt, expected_run_count=expected_run_count
    )
    assignments = _pose_assignment_index(context)
    if set(assignments) != {run.run_number for run in runs}:
        raise ValueError("All-run pose assignments must exactly cover every run.")
    if any(_has_flexible_receptor_energy_terms(run.energies) for run in runs):
        raise ValueError("All-run assembly supports only rigid-receptor DLGs.")
    ordered = sorted(runs, key=lambda run: (run.ranking.binding_energy, run.run_number))
    rank = 0
    previous: float | None = None
    results: list[DockingPoseResult] = []
    for position, run in enumerate(ordered, start=1):
        score = run.ranking.binding_energy
        if previous != score:
            rank = position
        previous = score
        results.append(
            DockingPoseResult(
                pose=PoseIdentity(
                    pose_id=assignments[run.run_number],
                    compound=request.compound,
                    receptor_state=request.receptor_state,
                    geometry=_pose_geometry(conformation=run, context=context),
                ),
                scores=_docking_scores(run.energies),
                metrics=(
                    PoseMetric(
                        term=_AUTODOCK4_CLUSTER_RMSD_TERM,
                        value=run.ranking.cluster_rmsd,
                    ),
                ),
                rank=rank,
            )
        )
    return DockingResultIdentity(
        result_id=context.result_id,
        compound=request.compound,
        receptor_state=request.receptor_state,
        pose_results=tuple(results),
    )


class AutoDock4DlgResultLoader:
    """Effect boundary reading a DLG before pure AutoDock4 result assembly."""

    __slots__ = ("_context_resolver",)

    def __init__(
        self,
        *,
        context_resolver: AutoDock4ResultContextResolver,
    ) -> None:
        """Configure a resolver for non-engine result identity facts."""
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
    ) -> DockingLoadedResult:
        """Read, parse, resolve context, and assemble one AutoDock4 DLG."""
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
        parsed_output = parse_autodock4_dlg(text)
        try:
            resolution = self._context_resolver(
                execution_id=execution_id,
                request=request,
                parsed_output=parsed_output,
                input_artifacts=input_artifacts,
            )
            if isinstance(resolution, AutoDock4ResultAssemblyContext):
                context = resolution
                associated_artifacts: tuple[AssociatedArtifactDigest, ...] = ()
            elif has_runtime_type(resolution, AutoDock4ResultContextResolution):
                context = resolution.context
                associated_artifacts = resolution.associated_artifacts
            else:
                raise AutoDock4ResultContextError(
                    "context_resolver must return an "
                    "AutoDock4ResultAssemblyContext or "
                    "AutoDock4ResultContextResolution."
                )

            return DockingLoadedResult(
                result=assemble_autodock4_result(
                    parsed_output=parsed_output,
                    request=request,
                    context=context,
                ),
                associated_artifacts=associated_artifacts,
            )
        except AutoDock4ResultContextError:
            raise
        except (OSError, ValueError) as exc:
            raise AutoDock4ResultContextError(
                f"AutoDock4 result context could not be applied: {exc}"
            ) from exc
