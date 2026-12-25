"""Unit tests for AutoDock Vina result assembly and loading."""

from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import cast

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
from pyedel.docking.base import (
    DockingExecutionRequest,
    DockingInputArtifact,
)
from pyedel.docking.executions import DockingLoadedResult, InputArtifactDigest
from pyedel.docking.poses import CoordinateFrameIdentity
from pyedel.docking.results import ScoreDirection
from pyedel.docking.vina import VinaResultLoader
from pyedel.docking.vina_context import (
    VinaJsonResultContextResolver,
    VinaLigandMappingProvenance,
    VinaResultContextManifest,
    render_vina_result_context_manifest,
    resolve_vina_result_context,
)
from pyedel.docking.vina_pdbqt import VinaPdbqtOutput, parse_vina_pdbqt
from pyedel.docking.vina_results import (
    VinaAuxiliaryAtomReference,
    VinaCompoundAtomReference,
    VinaLigandAtomMap,
    VinaPdbqtResultLoader,
    VinaResultAssemblyContext,
    VinaResultContextError,
    VinaResultContextResolution,
    VinaResultContextResolver,
    assemble_vina_result,
)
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
                role="receptor",
                path=tmp_path / "receptor.pdbqt",
            ),
            DockingInputArtifact(
                role="ligand",
                path=tmp_path / "ligand.pdbqt",
            ),
        ),
    )


def _input_artifacts() -> tuple[InputArtifactDigest, ...]:
    return (
        InputArtifactDigest(role="receptor", sha256="a" * 64),
        InputArtifactDigest(role="ligand", sha256="b" * 64),
    )


def _put(chars: list[str], start: int, value: str) -> None:
    chars[start : start + len(value)] = value


def _atom_line(
    *,
    serial: int,
    atom_name: str,
    x: float,
    y: float,
    z: float,
    charge: float,
    atom_type: str,
) -> str:
    chars = [" "] * max(80, 77 + len(atom_type))
    _put(chars, 0, "ATOM  ")
    _put(chars, 6, f"{serial:5d}")
    _put(chars, 12, f"{atom_name:<4}"[:4])
    _put(chars, 17, "LIG")
    _put(chars, 21, "L")
    _put(chars, 22, f"{1:4d}")
    _put(chars, 30, f"{x:8.3f}")
    _put(chars, 38, f"{y:8.3f}")
    _put(chars, 46, f"{z:8.3f}")
    _put(chars, 68, f"{charge:8.3f}")
    _put(chars, 77, atom_type)
    return "".join(chars).rstrip()


def _model(
    number: int,
    *,
    affinity: float,
    rmsd_lower_bound: float = 0.0,
    rmsd_upper_bound: float = 0.0,
) -> str:
    return "\n".join(
        (
            f"MODEL {number}",
            (f"REMARK VINA RESULT: {affinity} {rmsd_lower_bound} {rmsd_upper_bound}"),
            f"REMARK INTER + INTRA: {affinity - 0.5}",
            f"REMARK INTER: {affinity - 0.4}",
            "REMARK INTRA: -0.100",
            "REMARK UNBOUND: -0.050",
            "ROOT",
            _atom_line(
                serial=10,
                atom_name="O1",
                x=4.0 + number,
                y=5.0,
                z=6.0,
                charge=-0.3,
                atom_type="OA",
            ),
            _atom_line(
                serial=20,
                atom_name="C1",
                x=1.0 + number,
                y=2.0,
                z=3.0,
                charge=0.1,
                atom_type="C",
            ),
            _atom_line(
                serial=30,
                atom_name="WAT",
                x=7.0,
                y=8.0,
                z=9.0,
                charge=0.0,
                atom_type="W",
            ),
            "ENDROOT",
            "TORSDOF 0",
            "ENDMDL",
        )
    )


def _output_text() -> str:
    return "\n".join(
        (
            _model(1, affinity=-8.2),
            _model(
                2,
                affinity=-7.7,
                rmsd_lower_bound=1.2,
                rmsd_upper_bound=1.4,
            ),
        )
    )


def _atom_map() -> VinaLigandAtomMap:
    return VinaLigandAtomMap(
        references=(
            VinaCompoundAtomReference(
                pdbqt_serial=10,
                local_atom_index=2,
                atomic_number=8,
            ),
            VinaCompoundAtomReference(
                pdbqt_serial=20,
                local_atom_index=1,
                atomic_number=6,
            ),
            VinaAuxiliaryAtomReference(
                pdbqt_serial=30,
            ),
        )
    )


def _context() -> VinaResultAssemblyContext:
    return VinaResultAssemblyContext(
        result_id="DRESULT_000101",
        pose_ids=("POSE_000201", "POSE_000202"),
        coordinate_frame=CoordinateFrameIdentity(
            frame_id="CFRAME_000301",
            description="receptor input Cartesian frame",
        ),
        ligand_atom_map=_atom_map(),
    )


def _accepts_result_loader(loader: VinaResultLoader) -> VinaResultLoader:
    return loader


def _accepts_context_resolver(
    resolver: VinaResultContextResolver,
) -> VinaResultContextResolver:
    return resolver


def test_atom_map_is_immutable() -> None:
    atom_map = _atom_map()

    with pytest.raises(FrozenInstanceError):
        atom_map.references = ()  # type: ignore[misc]


def test_atom_map_rejects_duplicate_pdbqt_serials() -> None:
    with pytest.raises(ValueError, match="repeat a PDBQT atom serial"):
        VinaLigandAtomMap(
            references=(
                VinaCompoundAtomReference(
                    pdbqt_serial=1,
                    local_atom_index=1,
                    atomic_number=6,
                ),
                VinaAuxiliaryAtomReference(pdbqt_serial=1),
            )
        )


def test_atom_map_rejects_duplicate_local_atom_indices() -> None:
    with pytest.raises(ValueError, match="local_atom_index"):
        VinaLigandAtomMap(
            references=(
                VinaCompoundAtomReference(
                    pdbqt_serial=1,
                    local_atom_index=1,
                    atomic_number=6,
                ),
                VinaCompoundAtomReference(
                    pdbqt_serial=2,
                    local_atom_index=1,
                    atomic_number=8,
                ),
            )
        )


def test_assemble_maps_coordinates_by_explicit_atom_identity(
    tmp_path: Path,
) -> None:
    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(_output_text()),
        request=_request(tmp_path),
        context=_context(),
    )

    atoms = result.pose_results[0].pose.geometry.atoms
    assert tuple(atom.local_atom_index for atom in atoms) == (1, 2)
    assert tuple(atom.atomic_number for atom in atoms) == (6, 8)
    assert (atoms[0].x, atoms[0].y, atoms[0].z) == (2.0, 2.0, 3.0)
    assert (atoms[1].x, atoms[1].y, atoms[1].z) == (5.0, 5.0, 6.0)


def test_assemble_excludes_explicit_auxiliary_atoms_from_pose_geometry(
    tmp_path: Path,
) -> None:
    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(_output_text()),
        request=_request(tmp_path),
        context=_context(),
    )

    assert len(result.pose_results[0].pose.geometry.atoms) == 2
    assert all(
        atom.atomic_number in {6, 8}
        for atom in result.pose_results[0].pose.geometry.atoms
    )


def test_assemble_preserves_result_context_and_explicit_ids(tmp_path: Path) -> None:
    request = _request(tmp_path)
    context = _context()
    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(_output_text()),
        request=request,
        context=context,
    )

    assert result.result_id == "DRESULT_000101"
    assert result.compound == request.compound
    assert result.receptor_state == request.receptor_state
    assert tuple(item.pose.pose_id for item in result.pose_results) == (
        "POSE_000201",
        "POSE_000202",
    )
    assert all(
        item.pose.geometry.coordinate_frame == context.coordinate_frame
        for item in result.pose_results
    )


def test_assemble_uses_vina_model_number_as_reported_rank(tmp_path: Path) -> None:
    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(_output_text()),
        request=_request(tmp_path),
        context=_context(),
    )

    assert tuple(item.rank for item in result.pose_results) == (1, 2)


def test_assemble_projects_energy_terms_and_preserves_rmsd_as_pose_metrics(
    tmp_path: Path,
) -> None:
    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(_output_text()),
        request=_request(tmp_path),
        context=_context(),
    )

    first_pose = result.pose_results[0]
    scores = first_pose.scores
    score_names = tuple(score.term.name for score in scores)
    score_values = {score.term.name: score.value for score in scores}

    assert score_names == (
        "vina_affinity",
        "vina_inter_plus_intra",
        "vina_inter",
        "vina_intra",
        "vina_unbound",
    )
    assert score_values["vina_affinity"] == -8.2
    assert scores[0].term.unit == "kcal/mol"
    assert scores[0].term.direction is ScoreDirection.LOWER_IS_BETTER
    assert all("rmsd" not in name for name in score_names)

    metrics = first_pose.metrics
    metric_names = tuple(metric.term.name for metric in metrics)
    metric_values = {metric.term.name: metric.value for metric in metrics}

    assert metric_names == (
        "vina_rmsd_lower_bound_from_best_mode",
        "vina_rmsd_upper_bound_from_best_mode",
    )
    assert metric_values["vina_rmsd_lower_bound_from_best_mode"] == 0.0
    assert metric_values["vina_rmsd_upper_bound_from_best_mode"] == 0.0
    assert all(metric.term.unit == "angstrom" for metric in metrics)


def test_assemble_projects_vinardo_terms_without_relabeling_pose_metrics(
    tmp_path: Path,
) -> None:
    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(_output_text()),
        request=_request(tmp_path),
        context=_context(),
        scoring="vinardo",
    )

    first_pose = result.pose_results[0]
    assert tuple(score.term.name for score in first_pose.scores) == (
        "vinardo_affinity",
        "vinardo_inter_plus_intra",
        "vinardo_inter",
        "vinardo_intra",
        "vinardo_unbound",
    )
    assert tuple(metric.term.name for metric in first_pose.metrics) == (
        "vina_rmsd_lower_bound_from_best_mode",
        "vina_rmsd_upper_bound_from_best_mode",
    )


def test_assemble_preserves_nonzero_rmsd_bounds_for_later_pose_analysis(
    tmp_path: Path,
) -> None:
    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(_output_text()),
        request=_request(tmp_path),
        context=_context(),
    )

    metrics = {
        metric.term.name: metric.value for metric in result.pose_results[1].metrics
    }

    assert metrics == {
        "vina_rmsd_lower_bound_from_best_mode": 1.2,
        "vina_rmsd_upper_bound_from_best_mode": 1.4,
    }


def test_assemble_rejects_incomplete_atom_mapping(tmp_path: Path) -> None:
    context = VinaResultAssemblyContext(
        result_id="DRESULT_000101",
        pose_ids=("POSE_000201", "POSE_000202"),
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000301"),
        ligand_atom_map=VinaLigandAtomMap(
            references=(
                VinaCompoundAtomReference(
                    pdbqt_serial=10,
                    local_atom_index=1,
                    atomic_number=8,
                ),
            )
        ),
    )

    with pytest.raises(ValueError, match="exactly cover"):
        assemble_vina_result(
            parsed_output=parse_vina_pdbqt(_output_text()),
            request=_request(tmp_path),
            context=context,
        )


def test_assemble_rejects_atom_map_with_extra_serial(tmp_path: Path) -> None:
    context = VinaResultAssemblyContext(
        result_id="DRESULT_000101",
        pose_ids=("POSE_000201", "POSE_000202"),
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000301"),
        ligand_atom_map=VinaLigandAtomMap(
            references=(
                VinaCompoundAtomReference(
                    pdbqt_serial=10,
                    local_atom_index=1,
                    atomic_number=8,
                ),
                VinaCompoundAtomReference(
                    pdbqt_serial=20,
                    local_atom_index=2,
                    atomic_number=6,
                ),
                VinaAuxiliaryAtomReference(pdbqt_serial=30),
                VinaAuxiliaryAtomReference(pdbqt_serial=40),
            )
        ),
    )

    with pytest.raises(ValueError, match="extra=\\(40,\\)"):
        assemble_vina_result(
            parsed_output=parse_vina_pdbqt(_output_text()),
            request=_request(tmp_path),
            context=context,
        )


def test_assemble_rejects_pose_identity_count_mismatch(tmp_path: Path) -> None:
    context = VinaResultAssemblyContext(
        result_id="DRESULT_000101",
        pose_ids=("POSE_000201",),
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000301"),
        ligand_atom_map=_atom_map(),
    )

    with pytest.raises(ValueError, match="exactly one identity"):
        assemble_vina_result(
            parsed_output=parse_vina_pdbqt(_output_text()),
            request=_request(tmp_path),
            context=context,
        )


def test_assemble_supports_unwrapped_pose_without_score_or_rank(
    tmp_path: Path,
) -> None:
    text = "\n".join(
        (
            "ROOT",
            _atom_line(
                serial=10,
                atom_name="O1",
                x=1.0,
                y=2.0,
                z=3.0,
                charge=-0.3,
                atom_type="OA",
            ),
            _atom_line(
                serial=20,
                atom_name="C1",
                x=4.0,
                y=5.0,
                z=6.0,
                charge=0.1,
                atom_type="C",
            ),
            _atom_line(
                serial=30,
                atom_name="WAT",
                x=7.0,
                y=8.0,
                z=9.0,
                charge=0.0,
                atom_type="W",
            ),
            "ENDROOT",
        )
    )
    context = VinaResultAssemblyContext(
        result_id="DRESULT_000101",
        pose_ids=("POSE_000201",),
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000301"),
        ligand_atom_map=_atom_map(),
    )

    result = assemble_vina_result(
        parsed_output=parse_vina_pdbqt(text),
        request=_request(tmp_path),
        context=context,
    )

    assert result.pose_results[0].scores == ()
    assert result.pose_results[0].metrics == ()
    assert result.pose_results[0].rank is None


def test_loader_satisfies_vina_result_loader_protocol(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    def resolver(
        *,
        execution_id: str,
        request: DockingExecutionRequest,
        parsed_output: VinaPdbqtOutput,
        input_artifacts: tuple[InputArtifactDigest, ...],
    ) -> VinaResultContextResolution:
        assert execution_id == "DEXEC_000001"
        assert request.compound.compound_id == "CMPD_000001"
        assert input_artifacts == _input_artifacts()
        return VinaResultContextResolution(context=_context(), associated_artifacts=())

    typed_resolver = _accepts_context_resolver(resolver)
    loader = _accepts_result_loader(
        VinaPdbqtResultLoader(context_resolver=typed_resolver)
    )

    output_path = tmp_path / "result.pdbqt"
    output_path.write_text(_output_text(), encoding="utf-8")
    loaded = loader(
        execution_id="DEXEC_000001",
        output_path=output_path,
        request=request,
        input_artifacts=_input_artifacts(),
    )

    assert isinstance(loaded, DockingLoadedResult)
    assert loaded.result.result_id == "DRESULT_000101"
    assert len(loaded.result.pose_results) == 2
    assert loaded.associated_artifacts == ()


def test_missing_sidecar_remains_a_context_failure(tmp_path: Path) -> None:
    resolver = VinaJsonResultContextResolver(context_root=tmp_path)

    with pytest.raises(VinaResultContextError, match="could not be resolved") as error:
        resolver(
            execution_id="DEXEC_000001",
            request=_request(tmp_path),
            parsed_output=parse_vina_pdbqt(_output_text()),
            input_artifacts=_input_artifacts(),
        )
    assert isinstance(error.value.__cause__, FileNotFoundError)


def test_loader_preserves_legacy_bare_context_runtime_support(tmp_path: Path) -> None:
    def legacy_resolver(**_: object) -> VinaResultAssemblyContext:
        return _context()

    # Bare contexts are accepted at runtime for legacy callers, but the public
    # typed protocol requires a resolution. Exercise that compatibility path
    # deliberately rather than broadening the public contract in a typing fix.
    loader = VinaPdbqtResultLoader(
        context_resolver=cast(VinaResultContextResolver, legacy_resolver)
    )
    output_path = tmp_path / "result.pdbqt"
    output_path.write_text(_output_text(), encoding="utf-8")
    loaded = loader(
        execution_id="DEXEC_000001",
        output_path=output_path,
        request=_request(tmp_path),
        input_artifacts=_input_artifacts(),
    )
    assert loaded.result.result_id == "DRESULT_000101"
    assert loaded.associated_artifacts == ()


def test_concrete_json_context_resolver_closes_loader_path(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    context_root = tmp_path / "contexts"
    context_root.mkdir()
    manifest = VinaResultContextManifest(
        schema_version=1,
        execution_id="DEXEC_000001",
        compound_id=request.compound.compound_id,
        receptor_state_id=request.receptor_state.receptor_state_id,
        input_artifacts=_input_artifacts(),
        result_id="DRESULT_000101",
        pose_id_pool=("POSE_000201", "POSE_000202"),
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000301"),
        ligand_atom_map=_atom_map(),
        mapping_provenance=VinaLigandMappingProvenance(
            producer="Meeko",
            producer_version=None,
            method="prepared-molecule atom-index mapping",
            source_sha256="c" * 64,
        ),
    )
    (context_root / "DEXEC_000001_vina_result_context.json").write_text(
        render_vina_result_context_manifest(manifest),
        encoding="utf-8",
    )
    output_path = tmp_path / "result.pdbqt"
    output_path.write_text(_output_text(), encoding="utf-8")
    loader = VinaPdbqtResultLoader(
        context_resolver=VinaJsonResultContextResolver(context_root=context_root)
    )

    loaded = loader(
        execution_id="DEXEC_000001",
        output_path=output_path,
        request=request,
        input_artifacts=_input_artifacts(),
    )

    assert loaded.result.result_id == "DRESULT_000101"
    assert tuple(
        map(
            lambda pose_result: pose_result.pose.pose_id,
            loaded.result.pose_results,
        )
    ) == ("POSE_000201", "POSE_000202")
    assert len(loaded.associated_artifacts) == 1
    assert loaded.associated_artifacts[0].role == "vina_result_context"
    assert len(loaded.associated_artifacts[0].sha256) == 64


def test_loader_rejects_invalid_resolver_return_type(tmp_path: Path) -> None:
    request = _request(tmp_path)
    output_path = tmp_path / "result.pdbqt"
    output_path.write_text(_output_text(), encoding="utf-8")

    def resolver(**_: object) -> object:
        return object()

    loader = VinaPdbqtResultLoader(
        context_resolver=resolver,  # type: ignore[arg-type]
    )

    with pytest.raises(VinaResultContextError, match="VinaResultAssemblyContext"):
        loader(
            execution_id="DEXEC_000001",
            output_path=output_path,
            request=request,
            input_artifacts=_input_artifacts(),
        )


def test_vina_context_manifest_requires_receptor_and_ligand_roles(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)

    with pytest.raises(ValueError, match="receptor and ligand roles"):
        VinaResultContextManifest(
            schema_version=1,
            execution_id="DEXEC_000001",
            compound_id=request.compound.compound_id,
            receptor_state_id=request.receptor_state.receptor_state_id,
            input_artifacts=(_input_artifacts()[0],),
            result_id="DRESULT_000101",
            pose_id_pool=("POSE_000201", "POSE_000202"),
            coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000301"),
            ligand_atom_map=_atom_map(),
            mapping_provenance=VinaLigandMappingProvenance(
                producer="Meeko",
                producer_version=None,
                method="prepared-molecule atom-index mapping",
                source_sha256="c" * 64,
            ),
        )


def test_vina_context_resolution_rejects_too_small_pose_id_pool(
    tmp_path: Path,
) -> None:
    request = _request(tmp_path)
    parsed = parse_vina_pdbqt(_output_text())
    manifest = VinaResultContextManifest(
        schema_version=1,
        execution_id="DEXEC_000001",
        compound_id=request.compound.compound_id,
        receptor_state_id=request.receptor_state.receptor_state_id,
        input_artifacts=_input_artifacts(),
        result_id="DRESULT_000101",
        pose_id_pool=("POSE_000201",),
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_000301"),
        ligand_atom_map=_atom_map(),
        mapping_provenance=VinaLigandMappingProvenance(
            producer="Meeko",
            producer_version=None,
            method="prepared-molecule atom-index mapping",
            source_sha256="c" * 64,
        ),
    )

    with pytest.raises(VinaResultContextError, match="not contain enough"):
        resolve_vina_result_context(
            manifest=manifest,
            execution_id="DEXEC_000001",
            request=request,
            parsed_output=parsed,
            input_artifacts=_input_artifacts(),
        )
