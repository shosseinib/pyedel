"""Unit tests for AutoDock4 normalized result assembly and loading."""

from dataclasses import FrozenInstanceError, replace
from pathlib import Path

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
from pyedel.docking.autodock4_dlg import (
    AutoDock4DlgOutput,
    AutoDock4DlgParseError,
    parse_autodock4_all_runs,
    parse_autodock4_dlg,
)
from pyedel.docking.autodock4_execution import AutoDock4ResultLoader
from pyedel.docking.autodock4_results import (
    AutoDock4AuxiliaryAtomReference,
    AutoDock4CompoundAtomReference,
    AutoDock4DlgResultLoader,
    AutoDock4LigandAtomMap,
    AutoDock4PoseIdAssignment,
    AutoDock4ResultAssemblyContext,
    AutoDock4ResultContextError,
    AutoDock4ResultContextResolution,
    AutoDock4ResultContextResolver,
    assemble_autodock4_all_run_result,
    assemble_autodock4_result,
)
from pyedel.docking.base import (
    DockingExecutionRequest,
    DockingInputArtifact,
)
from pyedel.docking.executions import (
    AssociatedArtifactDigest,
    DockingLoadedResult,
    InputArtifactDigest,
)
from pyedel.docking.poses import CoordinateFrameIdentity
from pyedel.docking.results import ScoreDirection
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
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


def _compound() -> CompoundIdentity:
    return CompoundIdentity(
        compound_id="CMPD_000001",
        preferred_name="example ligand",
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
                role="ligand",
                path=tmp_path / "ligand.pdbqt",
            ),
            DockingInputArtifact(
                role="grid_field",
                path=tmp_path / "receptor.maps.fld",
            ),
        ),
    )


def _input_artifacts() -> tuple[InputArtifactDigest, ...]:
    return (
        InputArtifactDigest(role="ligand", sha256="a" * 64),
        InputArtifactDigest(role="grid_field", sha256="b" * 64),
    )


def _energy_block(binding: float) -> tuple[str, ...]:
    return (
        f"USER    Estimated Free Energy of Binding    =   {binding:+.2f} kcal/mol  [=(1)+(2)+(3)-(4)]",
        "USER    Estimated Inhibition Constant, Ki   =  158.19 nM (nanomolar)  [Temperature = 298.15 K]",
        "USER    (1) Final Intermolecular Energy     =  -10.50 kcal/mol",
        "USER        vdW + Hbond + desolv Energy     =   -9.75 kcal/mol",
        "USER        Electrostatic Energy            =   -0.75 kcal/mol",
        "USER    (2) Final Total Internal Energy     =   -1.20 kcal/mol",
        "USER    (3) Torsional Free Energy           =   +2.42 kcal/mol",
        "USER    (4) Unbound System's Energy  [=(2)] =   -1.20 kcal/mol",
    )


def _model(
    *,
    model: int,
    run: int,
    cluster: int,
    cluster_size: int,
    reference_rmsd: float,
    binding: float,
    offset: float,
) -> str:
    return "\n".join(
        (
            f"MODEL        {model}",
            f"USER    Run = {run}",
            f"USER    Cluster Rank = {cluster}",
            (f"USER    Number of conformations in this cluster = {cluster_size}"),
            f"USER    RMSD from reference structure       = {reference_rmsd:.3f} A",
            *_energy_block(binding),
            (
                "ATOM      1  C1  LIG A   1       "
                f"{1.000 + offset:5.3f}   2.000   3.000 "
                f"-0.25 +0.05    -0.120     {reference_rmsd:0.3f}"
            ),
            (
                "ATOM      2  O1  LIG A   1       "
                f"{2.000 + offset:5.3f}   3.000   4.000 "
                f"-0.40 -0.10    -0.300     {reference_rmsd:0.3f}"
            ),
            (
                "HETATM    3  X1  LIG A   1       "
                f"{3.000 + offset:5.3f}   4.000   5.000 "
                f"+0.00 +0.00    +0.000     {reference_rmsd:0.3f}"
            ),
            "TER",
            "ENDMDL",
        )
    )


def _dlg() -> str:
    return "\n".join(
        (
            " AutoDock 4.2 Release 4.2.6",
            "Number of distinct conformational clusters found = 2, out of 3 runs,",
            "Using an rmsd-tolerance of 2.0 A",
            "\tCLUSTERING HISTOGRAM",
            "   1 |     -9.28 |   3 |     -9.10 |   2 |##",
            "   2 |     -8.50 |   1 |     -8.50 |   1 |#",
            "\tRMSD TABLE",
            "   1    1    3      -9.28     0.00     2.22 RANKING",
            "   1    2    2      -8.92     1.10     2.02 RANKING",
            "   2    1    1      -8.50     0.00     3.40 RANKING",
            _model(
                model=3,
                run=3,
                cluster=1,
                cluster_size=2,
                reference_rmsd=2.224,
                binding=-9.28,
                offset=0.0,
            ),
            _model(
                model=1,
                run=1,
                cluster=2,
                cluster_size=1,
                reference_rmsd=3.400,
                binding=-8.50,
                offset=10.0,
            ),
        )
    )


def _atom_map() -> AutoDock4LigandAtomMap:
    return AutoDock4LigandAtomMap(
        references=(
            AutoDock4CompoundAtomReference(
                dlg_serial=1,
                local_atom_index=2,
                atomic_number=6,
            ),
            AutoDock4CompoundAtomReference(
                dlg_serial=2,
                local_atom_index=1,
                atomic_number=8,
            ),
            AutoDock4AuxiliaryAtomReference(dlg_serial=3),
        )
    )


def _context() -> AutoDock4ResultAssemblyContext:
    return AutoDock4ResultAssemblyContext(
        result_id="DRESULT_000101",
        pose_assignments=(
            AutoDock4PoseIdAssignment(
                run_number=1,
                pose_id="POSE_000202",
            ),
            AutoDock4PoseIdAssignment(
                run_number=3,
                pose_id="POSE_000201",
            ),
        ),
        coordinate_frame=CoordinateFrameIdentity(
            frame_id="CFRAME_000301",
            description="AutoDock4 receptor-grid Cartesian frame",
        ),
        ligand_atom_map=_atom_map(),
    )


def _accepts_result_loader(loader: AutoDock4ResultLoader) -> AutoDock4ResultLoader:
    return loader


def _accepts_context_resolver(
    resolver: AutoDock4ResultContextResolver,
) -> AutoDock4ResultContextResolver:
    return resolver


def test_atom_map_is_immutable() -> None:
    atom_map = _atom_map()

    with pytest.raises(FrozenInstanceError):
        atom_map.references = ()  # type: ignore[misc]


def test_atom_map_rejects_duplicate_dlg_serials() -> None:
    with pytest.raises(ValueError, match="repeat a DLG atom serial"):
        AutoDock4LigandAtomMap(
            references=(
                AutoDock4CompoundAtomReference(
                    dlg_serial=1,
                    local_atom_index=1,
                    atomic_number=6,
                ),
                AutoDock4AuxiliaryAtomReference(dlg_serial=1),
            )
        )


def test_assemble_maps_coordinates_and_pose_ids_by_explicit_identity(
    tmp_path: Path,
) -> None:
    result = assemble_autodock4_result(
        parsed_output=parse_autodock4_dlg(_dlg()),
        request=_request(tmp_path),
        context=_context(),
    )

    first = result.pose_results[0]
    assert first.pose.pose_id == "POSE_000201"
    assert first.rank == 1
    assert tuple(atom.local_atom_index for atom in first.pose.geometry.atoms) == (1, 2)
    assert tuple(atom.atomic_number for atom in first.pose.geometry.atoms) == (8, 6)
    assert (first.pose.geometry.atoms[0].x, first.pose.geometry.atoms[1].x) == (
        2.0,
        1.0,
    )
    assert result.pose_results[1].pose.pose_id == "POSE_000202"
    assert result.pose_results[1].rank == 2


def test_assemble_excludes_only_explicit_auxiliary_atoms(tmp_path: Path) -> None:
    result = assemble_autodock4_result(
        parsed_output=parse_autodock4_dlg(_dlg()),
        request=_request(tmp_path),
        context=_context(),
    )

    assert len(result.pose_results[0].pose.geometry.atoms) == 2


def test_assemble_preserves_autodock4_score_semantics(tmp_path: Path) -> None:
    result = assemble_autodock4_result(
        parsed_output=parse_autodock4_dlg(_dlg()),
        request=_request(tmp_path),
        context=_context(),
    )
    pose_result = result.pose_results[0]
    scores = {score.term.name: score for score in pose_result.scores}

    assert scores["autodock4_estimated_free_energy_of_binding"].value == -9.28
    assert (
        scores["autodock4_estimated_free_energy_of_binding"].term.direction
        is ScoreDirection.LOWER_IS_BETTER
    )
    assert scores["autodock4_final_intermolecular_energy"].term.direction is (
        ScoreDirection.UNKNOWN
    )
    assert all(score.term.unit == "kcal/mol" for score in pose_result.scores)
    assert all("inhibition" not in score.term.name for score in pose_result.scores)
    assert all("dissociation" not in score.term.name for score in pose_result.scores)


def test_assemble_keeps_only_cluster_rmsd_as_normalized_pose_metric(
    tmp_path: Path,
) -> None:
    result = assemble_autodock4_result(
        parsed_output=parse_autodock4_dlg(_dlg()),
        request=_request(tmp_path),
        context=_context(),
    )
    metrics = result.pose_results[0].metrics

    assert len(metrics) == 1
    assert metrics[0].term.name == (
        "autodock4_cluster_rmsd_from_cluster_representative"
    )
    assert metrics[0].value == 0.0
    assert "reference" not in metrics[0].term.name


def test_assemble_requires_exact_pose_assignment_coverage(tmp_path: Path) -> None:
    context = replace(
        _context(),
        pose_assignments=(
            AutoDock4PoseIdAssignment(
                run_number=3,
                pose_id="POSE_000201",
            ),
        ),
    )

    with pytest.raises(ValueError, match="exactly cover analyzed run numbers"):
        assemble_autodock4_result(
            parsed_output=parse_autodock4_dlg(_dlg()),
            request=_request(tmp_path),
            context=context,
        )


def test_assemble_requires_exact_atom_mapping_coverage(tmp_path: Path) -> None:
    context = replace(
        _context(),
        ligand_atom_map=AutoDock4LigandAtomMap(
            references=(
                AutoDock4CompoundAtomReference(
                    dlg_serial=1,
                    local_atom_index=1,
                    atomic_number=6,
                ),
                AutoDock4CompoundAtomReference(
                    dlg_serial=2,
                    local_atom_index=2,
                    atomic_number=8,
                ),
            )
        ),
    )

    with pytest.raises(ValueError, match="exactly cover every analyzed DLG atom"):
        assemble_autodock4_result(
            parsed_output=parse_autodock4_dlg(_dlg()),
            request=_request(tmp_path),
            context=context,
        )


def test_assemble_rejects_conformation_without_coordinates(tmp_path: Path) -> None:
    parsed = parse_autodock4_dlg(_dlg())
    parsed = replace(
        parsed,
        conformations=(
            replace(parsed.conformations[0], atoms=()),
            parsed.conformations[1],
        ),
    )

    with pytest.raises(ValueError, match="no coordinate records"):
        assemble_autodock4_result(
            parsed_output=parsed,
            request=_request(tmp_path),
            context=_context(),
        )


def test_assemble_rejects_nonrepresentative_write_all_member(tmp_path: Path) -> None:
    parsed = parse_autodock4_dlg(_dlg())
    nonrepresentative = replace(
        parsed.conformations[0],
        run_number=2,
    )
    parsed = replace(
        parsed,
        conformations=(nonrepresentative, parsed.conformations[1]),
    )
    context = replace(
        _context(),
        pose_assignments=(
            AutoDock4PoseIdAssignment(
                run_number=2,
                pose_id="POSE_000201",
            ),
            AutoDock4PoseIdAssignment(
                run_number=1,
                pose_id="POSE_000202",
            ),
        ),
    )

    with pytest.raises(ValueError, match="representative conformation"):
        assemble_autodock4_result(
            parsed_output=parsed,
            request=_request(tmp_path),
            context=context,
        )


def test_assemble_rejects_flexible_receptor_normalization(tmp_path: Path) -> None:
    parsed = parse_autodock4_dlg(_dlg())
    energies = replace(
        parsed.conformations[0].energies,
        moving_ligand_fixed_receptor=-8.1,
        internal_energy_ligand=-1.1,
    )
    parsed = replace(
        parsed,
        conformations=(
            replace(parsed.conformations[0], energies=energies),
            parsed.conformations[1],
        ),
    )

    with pytest.raises(ValueError, match="rigid-receptor"):
        assemble_autodock4_result(
            parsed_output=parsed,
            request=_request(tmp_path),
            context=_context(),
        )


def test_loader_satisfies_execution_result_loader_protocol(tmp_path: Path) -> None:
    request = _request(tmp_path)

    def resolver(
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parsed_output: AutoDock4DlgOutput,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> AutoDock4ResultAssemblyContext:
        assert execution_id == "DEXEC_000001"
        assert request.compound.compound_id == "CMPD_000001"
        assert len(parsed_output.conformations) == 2
        assert input_artifacts == _input_artifacts()
        return _context()

    typed_resolver = _accepts_context_resolver(resolver)
    loader = _accepts_result_loader(
        AutoDock4DlgResultLoader(context_resolver=typed_resolver)
    )
    path = tmp_path / "result.dlg"
    path.write_text(_dlg(), encoding="utf-8")

    loaded = loader(
        execution_id="DEXEC_000001",
        output_path=path,
        request=request,
        input_artifacts=_input_artifacts(),
    )

    assert isinstance(loaded, DockingLoadedResult)
    assert loaded.result.result_id == "DRESULT_000101"
    assert len(loaded.result.pose_results) == 2
    assert loaded.associated_artifacts == ()


def test_loader_transports_resolver_associated_artifacts(tmp_path: Path) -> None:
    artifact = AssociatedArtifactDigest(
        role="autodock4_result_context",
        sha256="c" * 64,
    )

    def resolver(**_: object) -> AutoDock4ResultContextResolution:
        return AutoDock4ResultContextResolution(
            context=_context(),
            associated_artifacts=(artifact,),
        )

    path = tmp_path / "result.dlg"
    path.write_text(_dlg(), encoding="utf-8")
    loaded = AutoDock4DlgResultLoader(context_resolver=resolver)(
        execution_id="DEXEC_000001",
        output_path=path,
        request=_request(tmp_path),
        input_artifacts=_input_artifacts(),
    )

    assert loaded.associated_artifacts == (artifact,)


def test_loader_keeps_dlg_parse_failure_distinct_from_context_failure(
    tmp_path: Path,
) -> None:
    path = tmp_path / "bad.dlg"
    path.write_text("not a supported DLG\n", encoding="utf-8")

    def resolve_context(**_: object) -> AutoDock4ResultAssemblyContext:
        return _context()

    with pytest.raises(AutoDock4DlgParseError):
        AutoDock4DlgResultLoader(context_resolver=resolve_context)(
            execution_id="DEXEC_000001",
            output_path=path,
            request=_request(tmp_path),
            input_artifacts=_input_artifacts(),
        )


def test_loader_wraps_assembly_failure_as_context_error(tmp_path: Path) -> None:
    bad_context = replace(
        _context(),
        pose_assignments=(
            AutoDock4PoseIdAssignment(
                run_number=3,
                pose_id="POSE_000201",
            ),
        ),
    )
    path = tmp_path / "result.dlg"
    path.write_text(_dlg(), encoding="utf-8")

    def resolve_context(**_: object) -> AutoDock4ResultAssemblyContext:
        return bad_context

    with pytest.raises(AutoDock4ResultContextError, match="could not be applied"):
        AutoDock4DlgResultLoader(context_resolver=resolve_context)(
            execution_id="DEXEC_000001",
            output_path=path,
            request=_request(tmp_path),
            input_artifacts=_input_artifacts(),
        )


def _full_run_dlg() -> tuple[str, str]:
    """Construct DOCKED PDBQT records, separately from the analysis records."""

    def raw_atom(line: str) -> str:
        atom_type = {"C1": "C", "O1": "OA", "X1": "HD"}[line[12:16].strip()]
        x, y, z, vdw, elec, charge, _ = line.split()[-7:]
        return (
            f"{line[:30]}{float(x):8.3f}{float(y):8.3f}{float(z):8.3f}"
            f"{vdw:>6}{elec:>6}    {charge:>6} {atom_type}"
        )

    records: list[str] = []
    for run, binding, offset in ((1, -8.50, 10.0), (2, -8.92, 0.5), (3, -9.28, 0.0)):
        model = _model(
            model=run,
            run=run,
            cluster=2 if run == 1 else 1,
            cluster_size=1 if run == 1 else 2,
            reference_rmsd=3.4 if run == 1 else 2.224,
            binding=binding,
            offset=offset,
        )
        for line in model.splitlines():
            if line.startswith(
                ("USER    Cluster Rank", "USER    Number of", "USER    RMSD")
            ):
                continue
            if line.startswith(("ATOM", "HETATM")):
                line = raw_atom(line)
            records.append(f"DOCKED: {line}")
    ligand = "\n".join(
        raw_atom(line)
        for line in _model(
            model=3,
            run=3,
            cluster=1,
            cluster_size=2,
            reference_rmsd=2.224,
            binding=-9.28,
            offset=0.0,
        ).splitlines()
        if line.startswith(("ATOM", "HETATM"))
    )
    echo = "\n".join(f"INPUT-LIGAND-PDBQT: {line}" for line in ligand.splitlines())
    return "\n".join((echo, *records, _dlg())), ligand


def test_all_runs_include_nonrepresentatives_and_preserve_legacy(
    tmp_path: Path,
) -> None:
    text, ligand = _full_run_dlg()
    runs = parse_autodock4_all_runs(text, ligand_pdbqt=ligand, expected_run_count=3)
    assert tuple(run.run_number for run in runs) == (1, 2, 3)
    assert runs[1].ranking.sub_rank == 2
    assert runs[1].atoms[0].x == 1.5
    assert parse_autodock4_dlg(text) == parse_autodock4_dlg(_dlg())
    context = _context()
    context = replace(
        context,
        pose_assignments=(
            *context.pose_assignments,
            AutoDock4PoseIdAssignment(
                run_number=2,
                pose_id="POSE_000203",
            ),
        ),
    )
    result = assemble_autodock4_all_run_result(
        dlg_text=text,
        ligand_pdbqt=ligand,
        expected_run_count=3,
        request=_request(tmp_path),
        context=context,
    )
    assert tuple(pose.rank for pose in result.pose_results) == (1, 2, 3)
    assert result.pose_results[1].pose.pose_id == "POSE_000203"
    assert result.pose_results[1].pose.geometry.atoms[1].x == 1.5


@pytest.mark.parametrize(
    ("old", "new"),
    (
        ("DOCKED: USER    Run = 2", "DOCKED: USER    Run = 1"),
        ("DOCKED: MODEL        2", "DOCKED: MODEL        1"),
        ("DOCKED: ENDMDL", "DOCKED: LOST"),
        (
            "DOCKED: USER    Estimated Free Energy of Binding    =   -8.92",
            "DOCKED: USER    Estimated Free Energy of Binding    =   -9.92",
        ),
        ("DOCKED: ATOM      1  C1", "DOCKED: ATOM      1  N1"),
    ),
)
def test_all_runs_reject_corruption(old: str, new: str) -> None:
    text, ligand = _full_run_dlg()
    assert old in text
    with pytest.raises(AutoDock4DlgParseError):
        parse_autodock4_all_runs(
            text.replace(old, new, 1), ligand_pdbqt=ligand, expected_run_count=3
        )


def test_all_runs_require_matching_input_and_expected_count() -> None:
    text, ligand = _full_run_dlg()
    with pytest.raises(AutoDock4DlgParseError, match="ligand echo"):
        parse_autodock4_all_runs(
            text, ligand_pdbqt=ligand + "\nREMARK changed", expected_run_count=3
        )
    with pytest.raises(AutoDock4DlgParseError, match="run count"):
        parse_autodock4_all_runs(text, ligand_pdbqt=ligand, expected_run_count=4)


@pytest.mark.parametrize("corruption", ("nonfinite", "type", "cluster", "missing_run"))
def test_all_runs_reject_additional_corruption(corruption: str) -> None:
    text, ligand = _full_run_dlg()
    if corruption == "cluster":
        text = text.replace("   1    2    2      -8.92", "   1    3    2      -8.92")
    elif corruption == "missing_run":
        start = text.index("DOCKED: MODEL        2")
        end = text.index("DOCKED: MODEL        3")
        text = text[:start] + text[end:]
    else:
        record = next(
            line for line in text.splitlines() if line.startswith("DOCKED: ATOM")
        )
        prefix, _, atom = record.partition(": ")
        replacement = (
            atom[:30] + "     nan" + atom[38:]
            if corruption == "nonfinite"
            else atom[:77] + "OA"
        )
        text = text.replace(record, f"{prefix}: {replacement}", 1)
    with pytest.raises(AutoDock4DlgParseError):
        parse_autodock4_all_runs(text, ligand_pdbqt=ligand, expected_run_count=3)


def test_all_run_competition_rank_and_assignment_coverage(tmp_path: Path) -> None:
    text, ligand = _full_run_dlg()
    text = text.replace("-8.92", "-9.28")
    context = _context()
    request = _request(tmp_path)
    with pytest.raises(ValueError, match="exactly cover every run"):
        assemble_autodock4_all_run_result(
            dlg_text=text,
            ligand_pdbqt=ligand,
            expected_run_count=3,
            request=request,
            context=context,
        )
    context = replace(
        context,
        pose_assignments=(
            *context.pose_assignments,
            AutoDock4PoseIdAssignment(run_number=2, pose_id="POSE_000203"),
        ),
    )
    result = assemble_autodock4_all_run_result(
        dlg_text=text,
        ligand_pdbqt=ligand,
        expected_run_count=3,
        request=request,
        context=context,
    )
    assert tuple(pose.rank for pose in result.pose_results) == (1, 1, 3)
    assert result.pose_results[0].pose.pose_id == "POSE_000203"
