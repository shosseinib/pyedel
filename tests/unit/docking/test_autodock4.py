"""Unit tests for pure AutoDock4 configuration and execution planning."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from pyedel.config import ExecutionPolicy, ResourceBudget, RuntimeConfig, RuntimePaths
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.autodock4 import AutoDock4Parameters, AutoDock4Planner
from pyedel.docking.base import DockingExecutionRequest, DockingInputArtifact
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
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=construct,
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(namespace="PDB", value="1HCK"),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _runtime(tmp_path: Path) -> RuntimeConfig:
    return RuntimeConfig(
        paths=RuntimePaths(
            work_root=tmp_path / "work",
            output_root=tmp_path / "output",
        ),
        resources=ResourceBudget(max_workers=1),
        execution=ExecutionPolicy(timeout_seconds=30.0),
    )


def _parameters(**overrides: object) -> AutoDock4Parameters:
    values: dict[str, object] = {
        "ligand_types": ("C", "OA"),
        "about": (15.19, 53.903, 16.917),
        "seeds": (12345, 67890),
    }
    values.update(overrides)
    return AutoDock4Parameters(**values)  # type: ignore[arg-type]


def _request(
    tmp_path: Path,
    *,
    reverse_maps: bool = False,
    include_receptor: bool = False,
    omit_oa_map: bool = False,
) -> DockingExecutionRequest:
    maps = [
        DockingInputArtifact(role="affinity_map:C", path=tmp_path / "receptor.C.map"),
    ]
    if not omit_oa_map:
        maps.append(
            DockingInputArtifact(
                role="affinity_map:OA",
                path=tmp_path / "receptor.OA.map",
            )
        )
    if reverse_maps:
        maps.reverse()

    inputs = [
        DockingInputArtifact(role="ligand", path=tmp_path / "ligand.pdbqt"),
        DockingInputArtifact(role="grid_field", path=tmp_path / "receptor.maps.fld"),
        *maps,
        DockingInputArtifact(
            role="electrostatic_map", path=tmp_path / "receptor.e.map"
        ),
        DockingInputArtifact(role="desolvation_map", path=tmp_path / "receptor.d.map"),
    ]
    if include_receptor:
        inputs.append(
            DockingInputArtifact(role="receptor", path=tmp_path / "receptor.pdbqt")
        )

    return DockingExecutionRequest(
        compound=_compound(),
        receptor_state=_receptor_state(),
        inputs=tuple(inputs),
    )


def _planner(tmp_path: Path) -> AutoDock4Planner:
    return AutoDock4Planner(
        executable=tmp_path / "autodock4",
        version="4.2.6",
    )


def _parameter(plan: object, name: str) -> object:
    planned = getattr(plan, "planned_parameters")
    return next(item.value for item in planned if item.name == name)


def test_parameters_are_immutable() -> None:
    parameters = _parameters()

    with pytest.raises(FrozenInstanceError):
        parameters.runs = 10  # type: ignore[misc]


def test_parameters_use_explicit_documented_lga_profile() -> None:
    parameters = _parameters()

    assert parameters.ga_population_size == 150
    assert parameters.ga_num_evaluations == 2_500_000
    assert parameters.ga_num_generations == 27_000
    assert parameters.ga_mutation_rate == 0.02
    assert parameters.ga_crossover_rate == 0.8
    assert parameters.local_search_frequency == 0.06
    assert parameters.runs == 50


@pytest.mark.parametrize("seed", [-1, 0, 1])
def test_parameters_reject_non_reproducible_numeric_seed_values(seed: int) -> None:
    with pytest.raises(ValueError, match="greater than 1"):
        _parameters(seeds=(seed, 67890))


def test_parameters_reject_duplicate_ligand_types() -> None:
    with pytest.raises(ValueError, match="duplicates"):
        _parameters(ligand_types=("C", "c"))


def test_parameters_reject_atom_types_wider_than_two_characters() -> None:
    with pytest.raises(ValueError, match="one or two characters"):
        _parameters(ligand_types=("C", "Clx"))


def test_parameters_allow_explicit_reproduction_overrides() -> None:
    parameters = _parameters(
        ga_num_evaluations=500_000,
        ga_num_generations=12_000,
        runs=30,
        cluster_rms_tolerance=1.5,
    )

    assert parameters.ga_num_evaluations == 500_000
    assert parameters.ga_num_generations == 12_000
    assert parameters.runs == 30
    assert parameters.cluster_rms_tolerance == 1.5


def test_plan_builds_explicit_dpf_and_cli_without_filesystem_io(tmp_path: Path) -> None:
    planner = _planner(tmp_path)
    runtime = _runtime(tmp_path)

    plan = planner.plan(
        execution_id="DEXEC_000001",
        request=_request(tmp_path),
        parameters=_parameters(),
        runtime=runtime,
    )

    assert plan.argv == (
        str(tmp_path / "autodock4"),
        "-p",
        str(tmp_path / "work" / "DEXEC_000001_autodock4.dpf"),
        "-l",
        str(tmp_path / "output" / "DEXEC_000001_autodock4.dlg"),
    )
    assert not runtime.paths.work_root.exists()
    assert not runtime.paths.output_root.exists()
    assert not plan.dpf_path.exists()
    assert not plan.dlg_path.exists()


def test_plan_orders_affinity_maps_from_ligand_types_and_preserves_dependencies(
    tmp_path: Path,
) -> None:
    plan = _planner(tmp_path).plan(
        execution_id="DEXEC_000001",
        request=_request(tmp_path, reverse_maps=True),
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    lines = plan.dpf_text.splitlines()
    assert lines.index(f"map {tmp_path / 'receptor.C.map'}") < lines.index(
        f"map {tmp_path / 'receptor.OA.map'}"
    )
    assert lines.index("set_ga") < lines.index("set_psw1")
    assert lines.index("set_psw1") < lines.index("ga_run 50")
    assert lines.index("ga_run 50") < lines.index("rmstol 2")
    assert lines.index("rmstol 2") < lines.index("analysis")


def test_plan_projects_reproducible_scientific_parameters(tmp_path: Path) -> None:
    plan = _planner(tmp_path).plan(
        execution_id="DEXEC_000001",
        request=_request(tmp_path),
        parameters=_parameters(),
        runtime=_runtime(tmp_path),
    )

    assert _parameter(plan, "search_method") == "lamarckian_genetic_algorithm"
    assert _parameter(plan, "seeds") == (12345, 67890)
    assert _parameter(plan, "runs") == 50
    assert _parameter(plan, "ga_population_size") == 150
    assert _parameter(plan, "unbound_model") == "bound"
    assert _parameter(plan, "cluster_analysis") is True


def test_plan_rejects_missing_affinity_map(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="affinity_map:OA"):
        _planner(tmp_path).plan(
            execution_id="DEXEC_000001",
            request=_request(tmp_path, omit_oa_map=True),
            parameters=_parameters(),
            runtime=_runtime(tmp_path),
        )


def test_plan_rejects_rigid_receptor_as_direct_engine_input(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not a direct AutoDock4 docking input"):
        _planner(tmp_path).plan(
            execution_id="DEXEC_000001",
            request=_request(tmp_path, include_receptor=True),
            parameters=_parameters(),
            runtime=_runtime(tmp_path),
        )


def test_plan_rejects_whitespace_in_dpf_reference_path(tmp_path: Path) -> None:
    request = _request(tmp_path)
    bad_inputs = tuple(
        DockingInputArtifact(
            role=artifact.role,
            path=(
                tmp_path / "ligand with space.pdbqt"
                if artifact.role == "ligand"
                else artifact.path
            ),
        )
        for artifact in request.inputs
    )

    with pytest.raises(ValueError, match="must not contain whitespace"):
        _planner(tmp_path).plan(
            execution_id="DEXEC_000001",
            request=DockingExecutionRequest(
                compound=request.compound,
                receptor_state=request.receptor_state,
                inputs=bad_inputs,
            ),
            parameters=_parameters(),
            runtime=_runtime(tmp_path),
        )


def test_plan_rejects_invalid_execution_id_before_path_derivation(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="DEXEC_<six_digit_serial>"):
        _planner(tmp_path).plan(
            execution_id="bad-id",
            request=_request(tmp_path),
            parameters=_parameters(),
            runtime=_runtime(tmp_path),
        )
