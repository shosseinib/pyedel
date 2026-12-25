"""Assembly of the owner-signed-off 48-feature structural matrix.

The matrix is a deterministic projection of the frozen production executions:
120 compounds by 8 receptor blocks of 6 approved values. Assembly validates the
whole population before it emits a value, keeps the missingness ledger explicit,
and never imputes, rounds or reorders evidence.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, fields
from typing import TypedDict

from pyedel.data.compounds import CompoundIdentity
from pyedel.docking.executions import (
    DockingExecutionFailure,
    DockingExecutionSuccess,
    DockingExecutionOutcome,
    ExecutionParameter,
    ExecutionParameterValue,
)
from pyedel.features._validation import is_of_type
from pyedel.features.atp_site_geometry import ReceptorSiteGeometry
from pyedel.features.atp_site_projection import (
    ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2,
    AtpSiteFeatureRecord,
    SeedSiteObservation,
    project_atp_site_features,
)
from pyedel.features.representations import FeatureSchema
from pyedel.features.seed_aggregation import StructuralMeasurementStatus
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "AtpSiteFeatureMatrix",
    "CoverageLedger",
    "ReceptorBlockPlan",
    "extract_atp_site_matrix",
    "group_executions_by_receptor",
]


class CoverageLedger(TypedDict):
    """Statically typed completeness counters, independent of CSV export."""

    blocks_total: int
    blocks_available: int
    blocks_unavailable: int
    values_expected: int
    values_available: int
    status_counts: dict[str, int]
    available_blocks_by_receptor: dict[str, int]
    compounds_complete: int
    compounds_total: int


VINA_AFFINITY_PARAMETER = ExecutionParameter(name="scoring", value="vina")


@dataclass(frozen=True, slots=True, kw_only=True)
class ReceptorBlockPlan:
    """Declared population for one receptor block."""

    receptor_id: str
    geometry: ReceptorSiteGeometry
    executions: tuple[DockingExecutionOutcome, ...]

    def __post_init__(self) -> None:
        if not is_of_type(self.receptor_id, str) or not self.receptor_id:
            raise ValueError("receptor_id must be a non-empty string.")
        if not is_of_type(self.geometry, ReceptorSiteGeometry):
            raise ValueError("geometry must be a ReceptorSiteGeometry.")
        if self.geometry.receptor_id != self.receptor_id:
            raise ValueError("geometry receptor_id must match the block receptor_id.")
        if not is_of_type(self.executions, tuple) or not self.executions:
            raise ValueError("executions must be a non-empty tuple.")
        if not all(
            is_of_type(item, (DockingExecutionSuccess, DockingExecutionFailure))
            for item in self.executions
        ):
            raise ValueError("executions must be docking execution outcomes.")


@dataclass(frozen=True, slots=True, kw_only=True)
class AtpSiteFeatureMatrix:
    """Compound-major structural matrix plus its explicit coverage evidence."""

    schema: FeatureSchema
    receptor_ids: tuple[str, ...]
    compounds: tuple[CompoundIdentity, ...]
    records: tuple[AtpSiteFeatureRecord, ...]

    def __post_init__(self) -> None:
        if self.schema != ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2:
            raise ValueError("matrix schema must be the approved v2 schema.")
        if not is_of_type(self.receptor_ids, tuple) or not self.receptor_ids:
            raise ValueError("receptor_ids must be a non-empty tuple.")
        if len(set(self.receptor_ids)) != len(self.receptor_ids):
            raise ValueError("receptor_ids must be unique.")
        if self.receptor_ids != tuple(sorted(self.receptor_ids)):
            raise ValueError("receptor_ids must be sorted for determinism.")
        if not is_of_type(self.compounds, tuple) or not self.compounds:
            raise ValueError("compounds must be a non-empty tuple.")
        if not all(
            is_of_type(compound, CompoundIdentity) for compound in self.compounds
        ):
            raise ValueError("compounds must contain CompoundIdentity values.")
        compound_ids = tuple(compound.compound_id for compound in self.compounds)
        if compound_ids != tuple(sorted(set(compound_ids))):
            raise ValueError("compound IDs must be unique and sorted.")
        if len(self.records) != len(self.compounds) * len(self.receptor_ids):
            raise ValueError("records must cover every compound-receptor block.")
        if not is_of_type(self.records, tuple) or not all(
            is_of_type(record, AtpSiteFeatureRecord) for record in self.records
        ):
            raise ValueError("records must contain AtpSiteFeatureRecord values.")
        expected_grid = tuple(
            (compound_id, receptor_id)
            for compound_id in compound_ids
            for receptor_id in self.receptor_ids
        )
        actual_grid = tuple(
            (record.compound.compound_id, record.receptor_id) for record in self.records
        )
        if actual_grid != expected_grid:
            raise ValueError("records must have exact compound-major grid coverage.")
        by_id = {compound.compound_id: compound for compound in self.compounds}
        if any(
            not _same_compound_identity(
                record.compound, by_id[record.compound.compound_id]
            )
            or record.schema != self.schema
            for record in self.records
        ):
            raise ValueError("record identities or schemas contradict matrix identity.")

    @property
    def feature_count(self) -> int:
        """Return the declared structural dimensionality."""
        return len(self.receptor_ids) * len(self.schema.terms)

    def record(self, compound_id: str, receptor_id: str) -> AtpSiteFeatureRecord:
        """Return one compound-receptor record without silent fallback."""
        matches = tuple(
            record
            for record in self.records
            if record.compound.compound_id == compound_id
            and record.receptor_id == receptor_id
        )
        if len(matches) != 1:
            raise ValueError(
                f"expected one record for {compound_id}/{receptor_id}, "
                f"found {len(matches)}."
            )
        return matches[0]

    def rows(self) -> tuple[tuple[float | None, ...], ...]:
        """Return compound-major rows; an unavailable block is all ``None``."""
        values: list[tuple[float | None, ...]] = []
        for compound in self.compounds:
            row: list[float | None] = []
            for receptor_id in self.receptor_ids:
                record = self.record(compound.compound_id, receptor_id)
                if record.status is StructuralMeasurementStatus.AVAILABLE:
                    row.extend(record.values)
                else:
                    row.extend([None] * len(self.schema.terms))
            values.append(tuple(row))
        return tuple(values)

    def column_labels(self) -> tuple[str, ...]:
        """Return deterministic ``receptor::feature`` column labels."""
        return tuple(
            f"{receptor_id}::{term.feature_id}"
            for receptor_id in self.receptor_ids
            for term in self.schema.terms
        )

    def coverage(self) -> CoverageLedger:
        """Return the block-level completeness ledger."""
        per_status: dict[str, int] = {}
        per_receptor_available: dict[str, int] = {}
        for record in self.records:
            key = record.status.value
            per_status[key] = per_status.get(key, 0) + 1
            if record.status is StructuralMeasurementStatus.AVAILABLE:
                per_receptor_available[record.receptor_id] = (
                    per_receptor_available.get(record.receptor_id, 0) + 1
                )
        total = len(self.records)
        available = per_status.get(StructuralMeasurementStatus.AVAILABLE.value, 0)
        complete_compounds = sum(
            1
            for compound in self.compounds
            if all(
                self.record(compound.compound_id, receptor_id).status
                is StructuralMeasurementStatus.AVAILABLE
                for receptor_id in self.receptor_ids
            )
        )
        return {
            "blocks_total": total,
            "blocks_available": available,
            "blocks_unavailable": total - available,
            "values_expected": total * len(self.schema.terms),
            "values_available": available * len(self.schema.terms),
            "status_counts": dict(sorted(per_status.items())),
            "available_blocks_by_receptor": dict(
                sorted(per_receptor_available.items())
            ),
            "compounds_complete": complete_compounds,
            "compounds_total": len(self.compounds),
        }


def _seed_of(execution: DockingExecutionOutcome) -> int:
    matches = tuple(
        parameter.value
        for parameter in execution.provenance.parameters
        if parameter.name.casefold() == "seed"
    )
    if len(matches) != 1:
        raise ValueError(
            "execution provenance must contain exactly one seed parameter."
        )
    seed = matches[0]
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("execution seed must be an integer.")
    return seed


def _same_compound_identity(left: CompoundIdentity, right: CompoundIdentity) -> bool:
    """Check all recorded identity fields, including compare=False metadata."""
    return all(
        getattr(left, field.name) == getattr(right, field.name)
        for field in fields(CompoundIdentity)
    )


def _require_execution_parameters(
    execution: DockingExecutionOutcome,
    required: tuple[ExecutionParameter, ...],
) -> None:
    """Validate declared study conditions without embedding a study setting."""
    parameters: dict[str, ExecutionParameterValue] = {}
    for parameter in execution.provenance.parameters:
        key = parameter.name.casefold()
        if key in parameters:
            raise ValueError(f"duplicate execution parameter {key!r}.")
        parameters[key] = parameter.value
    for requirement in required:
        if parameters.get(requirement.name.casefold()) != requirement.value:
            raise ValueError(
                f"every execution must declare {requirement.name}={requirement.value!r}."
            )


def extract_atp_site_matrix(
    *,
    blocks: tuple[ReceptorBlockPlan, ...],
    expected_seeds: tuple[int, ...],
    expected_compound_ids: tuple[str, ...] | None = None,
    expected_receptor_ids: tuple[str, ...] | None = None,
    required_parameters: tuple[ExecutionParameter, ...] = (VINA_AFFINITY_PARAMETER,),
    progress: Callable[[str], None] | None = None,
) -> AtpSiteFeatureMatrix:
    """Build receptor-resolved features from a declared experimental universe.

    Every compound-receptor pair must supply the declared expected seeds.
    A pair with a failed or absent execution keeps an explicit missingness
    status; no value is imputed and no pose is discarded from the source
    evidence.
    """
    if not is_of_type(blocks, tuple) or not blocks:
        raise ValueError("blocks must be a non-empty tuple.")
    if not all(is_of_type(block, ReceptorBlockPlan) for block in blocks):
        raise ValueError("blocks must be ReceptorBlockPlan values.")
    receptor_ids = tuple(sorted(block.receptor_id for block in blocks))
    if len(set(receptor_ids)) != len(receptor_ids):
        raise ValueError("blocks must not repeat a receptor_id.")
    if (
        not is_of_type(expected_seeds, tuple)
        or len(expected_seeds) < 2
        or len(set(expected_seeds)) != len(expected_seeds)
        or any(
            isinstance(seed, bool) or not is_of_type(seed, int) or seed < 0
            for seed in expected_seeds
        )
    ):
        raise ValueError(
            "expected_seeds must contain distinct non-negative seeds (at least two)."
        )
    if not is_of_type(required_parameters, tuple) or not all(
        is_of_type(item, ExecutionParameter) for item in required_parameters
    ):
        raise ValueError("required_parameters must be typed ExecutionParameter values.")
    if len({item.name.casefold() for item in required_parameters}) != len(
        required_parameters
    ):
        raise ValueError("required_parameters must have unique names.")
    for name, values in (
        ("expected_compound_ids", expected_compound_ids),
        ("expected_receptor_ids", expected_receptor_ids),
    ):
        if values is not None and (
            not is_of_type(values, tuple)
            or not values
            or not all(is_of_type(value, str) and value for value in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"{name} must contain unique non-empty identities.")
    if expected_receptor_ids is not None and set(receptor_ids) != set(
        expected_receptor_ids
    ):
        raise ValueError("receptor blocks differ from the declared receptor universe.")

    plan_by_receptor = {block.receptor_id: block for block in blocks}
    state_by_compound_receptor: dict[tuple[str, str], ReceptorStateIdentity] = {}
    outcomes_by_key: dict[tuple[tuple[str, str], int], DockingExecutionOutcome] = {}
    compounds: dict[str, CompoundIdentity] = {}
    receptor_states: dict[str, ReceptorStateIdentity] = {}
    execution_ids: set[str] = set()

    for receptor_id in receptor_ids:
        block = plan_by_receptor[receptor_id]
        for execution in block.executions:
            if not is_of_type(
                execution, (DockingExecutionSuccess, DockingExecutionFailure)
            ):
                raise ValueError("unsupported execution outcome.")
            _require_execution_parameters(execution, required_parameters)
            if execution.execution_id in execution_ids:
                raise ValueError("duplicate execution_id across receptor blocks.")
            execution_ids.add(execution.execution_id)
            if (
                receptor_id in receptor_states
                and receptor_states[receptor_id] != execution.receptor_state
            ):
                raise ValueError(
                    "one receptor_id cannot map to different receptor states."
                )
            receptor_states[receptor_id] = execution.receptor_state
            declared_chains = {
                chain_id
                for chain in execution.receptor_state.structure_reference.chains
                for chain_id in (chain.auth_asym_id, chain.label_asym_id)
            }
            if not set(block.geometry.chain_ids).issubset(declared_chains):
                raise ValueError("receptor geometry chain contradicts receptor state.")
            key = (execution.compound.compound_id, receptor_id)
            if key in state_by_compound_receptor and (
                state_by_compound_receptor[key] != execution.receptor_state
            ):
                raise ValueError(
                    "one receptor block must map to exactly one receptor state."
                )
            state_by_compound_receptor[key] = execution.receptor_state
            previous_compound = compounds.setdefault(
                execution.compound.compound_id, execution.compound
            )
            if not _same_compound_identity(previous_compound, execution.compound):
                raise ValueError(
                    "conflicting CompoundIdentity for the same compound_id."
                )
            seed = _seed_of(execution)
            if seed not in expected_seeds:
                raise ValueError("execution seed is not in expected_seeds.")
            slot = (key, seed)
            if slot in outcomes_by_key:
                raise ValueError(
                    "duplicate execution for the same compound, receptor and seed."
                )
            outcomes_by_key[slot] = execution

    compound_ids = tuple(sorted(compounds))
    if expected_compound_ids is not None and set(compound_ids) != set(
        expected_compound_ids
    ):
        raise ValueError("observed compounds differ from declared compound universe.")
    records: list[AtpSiteFeatureRecord] = []
    _total = len(compound_ids) * len(receptor_ids)
    for position, compound_id in enumerate(compound_ids, start=1):
        compound = compounds[compound_id]
        for receptor_id in receptor_ids:
            key = (compound_id, receptor_id)
            receptor_state = state_by_compound_receptor.get(key)
            if receptor_state is None:
                raise ValueError(
                    f"no execution outcome declared for {compound_id}/{receptor_id}."
                )
            observations: list[SeedSiteObservation] = []
            for seed in expected_seeds:
                outcome = outcomes_by_key.get((key, seed))
                if outcome is None:
                    observations.append(SeedSiteObservation.not_executed(seed=seed))
                elif isinstance(outcome, DockingExecutionFailure):
                    observations.append(
                        SeedSiteObservation.from_failure(seed=seed, failure=outcome)
                    )
                else:
                    observations.append(
                        SeedSiteObservation.from_execution(
                            seed=seed,
                            execution=outcome,
                            receptor=plan_by_receptor[receptor_id].geometry,
                        )
                    )
            records.append(
                project_atp_site_features(
                    compound=compound,
                    receptor_state=receptor_state,
                    receptor=plan_by_receptor[receptor_id].geometry,
                    observations=tuple(observations),
                    expected_seeds=expected_seeds,
                )
            )
        if progress is not None:
            progress(f"compound {position}/{len(compound_ids)} projected")

    return AtpSiteFeatureMatrix(
        schema=ATP_SITE_LOCALIZATION_CONTACT_DESCRIPTOR_V2,
        receptor_ids=receptor_ids,
        compounds=tuple(compounds[compound_id] for compound_id in compound_ids),
        records=tuple(records),
    )


def group_executions_by_receptor(
    *,
    executions: tuple[DockingExecutionOutcome, ...],
    receptor_by_execution_id: Mapping[str, str],
    geometries: Mapping[str, ReceptorSiteGeometry],
    expected_receptor_ids: tuple[str, ...] | None = None,
) -> tuple[ReceptorBlockPlan, ...]:
    """Group typed executions into declared receptor blocks."""
    if not is_of_type(executions, tuple) or not executions:
        raise ValueError("executions must be a non-empty tuple.")
    grouped: dict[str, list[DockingExecutionOutcome]] = {}
    for execution in executions:
        if execution.execution_id not in receptor_by_execution_id:
            raise ValueError(
                f"execution {execution.execution_id} has no declared receptor."
            )
        receptor_id = receptor_by_execution_id[execution.execution_id]
        if receptor_id not in geometries:
            raise ValueError(f"receptor {receptor_id} has no declared geometry.")
        grouped.setdefault(receptor_id, []).append(execution)
    if expected_receptor_ids is not None and set(grouped) != set(expected_receptor_ids):
        raise ValueError("observed receptors differ from declared receptor universe.")
    return tuple(
        ReceptorBlockPlan(
            receptor_id=receptor_id,
            geometry=geometries[receptor_id],
            executions=tuple(grouped[receptor_id]),
        )
        for receptor_id in sorted(grouped)
    )
