"""AutoGrid native-format contracts and a controlled subprocess boundary."""

import subprocess
from pathlib import Path
from typing import BinaryIO

import pytest

from pyedel.config import RuntimeConfig, RuntimePaths
from pyedel.data.compounds import CompoundIdentity
from pyedel.data.constructs import (
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
)
from pyedel.data.targets import ExternalIdentifier, OrganismIdentity, TargetIdentity
from pyedel.docking.autodock4 import AutoDock4Parameters, AutoDock4Planner
from pyedel.docking.base import DockingExecutionRequest
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)
from pyedel.docking.autogrid import (
    AutoGridGeometry,
    AutoGridPlan,
    pdbqt_atom_types,
    validate_autogrid_field,
    validate_autogrid_map,
)
from pyedel.docking.autogrid_execution import (
    AutoGridError,
    AutoGridFailureStage,
    AutoGridResult,
    generate_autogrid,
)
from pyedel.prep.provenance import file_sha256


# Frozen-format representative atom records, not an engine-generated grid.
_C = "ATOM      1  C   CYS A   1       3.857  -0.452  11.024  1.00  0.00    +0.273 C "
_OA = "ATOM      2  O   CYS A   1       4.175  -1.505  10.472  1.00  0.00    -0.273 OA"
_HD = "ATOM      7  HG  CYS A   1       7.471  -0.918  10.141  1.00  0.00    +0.100 HD"


def _geometry() -> AutoGridGeometry:
    return AutoGridGeometry(center=(1.0, 2.0, 3.0), npts=(2, 2, 2))


def test_pilot_box_covers_original_without_truncating() -> None:
    result = AutoGridGeometry.covering_box(
        center=(21.1875, 5.673, 1.064), size=(23.991, 19.112, 22.034)
    )
    assert result.center == (21.188, 5.673, 1.064)
    assert result.npts == (64, 52, 60)
    assert result.size == (24.0, 19.5, 22.5)
    assert result.sample_count == 210145


def test_quantization_does_not_clip_exact_width() -> None:
    result = AutoGridGeometry.covering_box(
        center=(0.0005, 0.0, 0.0), size=(0.75, 0.75, 0.75)
    )
    assert result.npts == (4, 2, 2)


@pytest.mark.parametrize("count", [0, 3, 1026, True, 2.0])
def test_invalid_interval_count(count: int) -> None:
    with pytest.raises(ValueError, match="npts"):
        AutoGridGeometry(center=(1.0, 2.0, 3.0), npts=(count, 2, 2))


def test_rejects_nonrepresentable_and_nonfinite_geometry() -> None:
    with pytest.raises(ValueError, match="0.001"):
        AutoGridGeometry(center=(1.0001, 2.0, 3.0), npts=(2, 2, 2))
    with pytest.raises(ValueError, match="finite"):
        AutoGridGeometry(center=(float("nan"), 2.0, 3.0), npts=(2, 2, 2))


def test_type_inventory_preserves_hydrogen_and_acceptor_types() -> None:
    assert pdbqt_atom_types("\n".join((_OA, _C, _HD)), rigid=True) == ("C", "HD", "OA")
    with pytest.raises(ValueError, match="rigid-receptor"):
        pdbqt_atom_types("ROOT\n" + _C, rigid=True)
    with pytest.raises(ValueError, match="atom type"):
        pdbqt_atom_types(_C[:77], rigid=False)
    with pytest.raises(ValueError, match="finite"):
        pdbqt_atom_types(_C[:70] + "   nan" + _C[76:], rigid=False)


def test_gpf_is_pure_and_ordered(tmp_path: Path) -> None:
    directory = tmp_path / "grid"
    plan = AutoGridPlan(
        directory=directory,
        geometry=_geometry(),
        receptor_types=("C", "HD", "OA"),
        ligand_types=("OA", "C"),
    )
    assert not directory.exists()
    assert plan.gpf_text.splitlines() == [
        "npts 2 2 2",
        "gridfld grid.maps.fld",
        "spacing 0.375",
        "receptor_types C HD OA",
        "ligand_types OA C",
        "receptor receptor.pdbqt",
        "gridcenter 1.000 2.000 3.000",
        "smooth 0.5",
        "map grid.OA.map",
        "map grid.C.map",
        "elecmap grid.e.map",
        "dsolvmap grid.d.map",
        "dielectric -0.1465",
    ]


def _write_native_fixture(
    directory: Path, defect: str, *, legacy: bool = False
) -> None:
    """Independent 2-interval native-format fixture, not a physical map."""
    gpf = directory / "grid.gpf"
    field = directory / "grid.maps.fld"
    receptor = directory / "receptor.pdbqt"
    xyz = directory / "grid.maps.xyz"
    maps = tuple(directory / f"grid.{kind}.map" for kind in ("C", "OA", "e", "d"))

    def ref(path: Path) -> str:
        return str(path) if legacy else path.name

    field_text = (
        "# AVS field file\n#\n"
        "#SPACING 0.375\n#NELEMENTS 2 2 2\n#CENTER 1.000 2.000 3.000\n"
        f"#MACROMOLECULE {ref(receptor)}\n#GRID_PARAMETER_FILE {ref(gpf)}\n#\n"
        "ndim=3\ndim1=3\ndim2=3\ndim3=3\nnspace=3\nveclen=4\n"
        "data=float\nfield=uniform\n"
        + "".join(
            f"coord {i} file={ref(xyz)} filetype=ascii offset={2 * (i - 1)}\n"
            for i in range(1, 4)
        )
        + "label=C-affinity\nlabel=OA-affinity\nlabel=Electrostatics\nlabel=Desolvation\n"
        + "".join(
            f"variable {i} file={ref(path)} filetype=ascii skip=6\n"
            for i, path in enumerate(maps, 1)
        )
    )
    if defect == "wrong_reference":
        field_text = field_text.replace(
            f"variable 1 file={ref(maps[0])}", f"variable 1 file={ref(maps[1])}"
        )
    if defect == "absolute_reference":
        field_text = field_text.replace(f"file={xyz.name}", f"file={xyz}")
    elif defect == "corrupt_reference":
        field_text = field_text.replace(f"file={xyz.name}", f"file={xyz.name}garbage")
    field.write_text(field_text)
    xyz.write_text(
        "0.625 1.375\n1.625 2.375\n2.625 3.375\n"
        if defect != "wrong_xyz"
        else "0 1\n1 2\n2 3\n"
    )
    header = (
        f"GRID_PARAMETER_FILE {ref(gpf)}\nGRID_DATA_FILE {ref(field)}\n"
        f"MACROMOLECULE {ref(receptor)}\n"
        "SPACING 0.375\nNELEMENTS 2 2 2\nCENTER 1.000 2.000 3.000\n"
    )
    for path in maps:
        path.write_text(header + "0.125\n" * 27)
    if defect == "bad_header_bytes":
        maps[0].write_bytes(
            (header + "0.125\n" * 27)
            .encode("ascii")
            .replace(b"grid.maps.fld", b"grid.maps.fld\xff")
        )
    elif defect == "truncated":
        maps[0].write_text(header + "0.125\n" * 26)
    elif defect == "extra":
        maps[0].write_text(header + "0.125\n" * 28)
    elif defect == "nonfinite":
        maps[0].write_text(header + "nan\n" + "0.125\n" * 26)
    elif defect == "overflow":
        maps[0].write_text(header + "1e100\n" + "0.125\n" * 26)
    elif defect == "wrong_geometry":
        maps[0].write_text(
            header.replace("CENTER 1.000", "CENTER 1.001") + "0.125\n" * 27
        )
    elif defect == "missing_map":
        maps[0].unlink()
    elif defect == "changed_input":
        receptor.write_text("changed")
    elif defect == "changed_gpf":
        gpf.write_text("changed")
    (directory / "grid.glg").write_text(
        "autogrid4: Successful Completion.\n"
        if defect != "missing_marker"
        else "not completed\n"
    )


def _mock_engine(monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    def run(
        argv: tuple[str, ...],
        *,
        cwd: Path,
        stdout: BinaryIO,
        stderr: BinaryIO,
        timeout: float,
        check: bool,
        shell: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        assert not check and not shell and timeout == 30
        if argv[1] == "--version":
            stdout.write(
                b"AutoGrid 4.2.6\n"
                if defect != "wrong_version"
                else b"AutoGrid 4.2.5\n"
            )
            return subprocess.CompletedProcess(argv, 0)
        assert argv[1:] == ("-p", "grid.gpf", "-l", "grid.glg")
        if defect == "timeout":
            stderr.write(b"partial diagnostic\n")
            raise subprocess.TimeoutExpired(argv, timeout)
        if defect == "nonzero":
            stderr.write(b"engine failure\n")
            return subprocess.CompletedProcess(argv, 2)
        _write_native_fixture(cwd, defect)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr("pyedel.docking.autogrid_execution.subprocess.run", run)


def _inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    receptor, ligand, executable = (
        tmp_path / "r.pdbqt",
        tmp_path / "l.pdbqt",
        tmp_path / "autogrid4",
    )
    receptor.write_text("\n".join((_C, _OA, _HD)) + "\n")
    ligand.write_text("ROOT\n" + "\n".join((_C, _OA)) + "\nENDROOT\nTORSDOF 0\n")
    executable.write_bytes(b"controlled executable identity")
    return receptor, ligand, executable


def _execute(tmp_path: Path, *, bad_hash: bool = False) -> AutoGridResult:
    receptor, ligand, executable = _inputs(tmp_path)
    return generate_autogrid(
        receptor=receptor,
        receptor_sha256="0" * 64 if bad_hash else file_sha256(receptor),
        ligand=ligand,
        ligand_sha256=file_sha256(ligand),
        executable=executable,
        executable_sha256=file_sha256(executable),
        directory=tmp_path / "grid",
        geometry=_geometry(),
        timeout_seconds=30,
    )


def test_success_handoff_and_tamper_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_engine(monkeypatch, "none")
    result = _execute(tmp_path)
    assert tuple(item.role for item in result.docking_inputs()) == (
        "ligand",
        "grid_field",
        "affinity_map:C",
        "affinity_map:OA",
        "electrostatic_map",
        "desolvation_map",
    )
    assert result.plan.receptor.read_bytes() == (tmp_path / "r.pdbqt").read_bytes()
    assert result.manifest.is_file()
    with pytest.raises(AutoGridError) as collision:
        _execute(tmp_path)
    assert collision.value.stage is AutoGridFailureStage.INPUT
    result.plan.maps[0][1].write_text("changed")
    with pytest.raises(AutoGridError, match="changed"):
        result.docking_inputs()


def test_bad_input_digest_does_not_create_directory(tmp_path: Path) -> None:
    with pytest.raises(AutoGridError) as caught:
        _execute(tmp_path, bad_hash=True)
    assert caught.value.stage is AutoGridFailureStage.INPUT
    assert not (tmp_path / "grid").exists()


@pytest.mark.parametrize("defect", ["wrong_version", "nonzero", "timeout"])
def test_execution_failure_retains_logs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    _mock_engine(monkeypatch, defect)
    with pytest.raises(AutoGridError) as caught:
        _execute(tmp_path)
    assert caught.value.stage is AutoGridFailureStage.EXECUTION
    assert (tmp_path / "grid" / "version.stdout.txt").is_file()
    assert not (tmp_path / "grid" / "autogrid_manifest.json").exists()


@pytest.mark.parametrize(
    "defect",
    [
        "wrong_reference",
        "absolute_reference",
        "corrupt_reference",
        "bad_header_bytes",
        "wrong_xyz",
        "truncated",
        "extra",
        "nonfinite",
        "overflow",
        "wrong_geometry",
        "missing_map",
        "changed_input",
        "changed_gpf",
        "missing_marker",
    ],
)
def test_output_failure_never_publishes_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, defect: str
) -> None:
    _mock_engine(monkeypatch, defect)
    with pytest.raises(AutoGridError) as caught:
        _execute(tmp_path)
    assert caught.value.stage is AutoGridFailureStage.OUTPUT
    assert not (tmp_path / "grid" / "autogrid_manifest.json").exists()


def test_validated_grid_consumed_by_existing_dpf_planner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _mock_engine(monkeypatch, "none")
    grid = _execute(tmp_path)
    target = TargetIdentity(
        target_id="FABP4_P15090_000001",
        canonical_name="FABP4",
        protein_name="Fatty acid-binding protein 4",
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt", value="P15090"
        ),
    )
    receptor_state = ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=ConstructIdentity(
            construct_id="CONSTRUCT_000001",
            target=target,
            extent=ConstructExtent.FULL_LENGTH,
            variant_state=ConstructVariantState.WILD_TYPE,
        ),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(namespace="PDB", value="1TOW"),
            chains=(StructureChainReference(label_asym_id="A", auth_asym_id="A"),),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )
    request = DockingExecutionRequest(
        compound=CompoundIdentity(compound_id="CMPD_000001", preferred_name="Fixture"),
        receptor_state=receptor_state,
        inputs=grid.docking_inputs(),
    )
    planner = AutoDock4Planner(executable=tmp_path / "autodock4", version="4.2.6")
    dpf = planner.plan(
        execution_id="DEXEC_000001",
        request=request,
        parameters=AutoDock4Parameters(
            ligand_types=grid.plan.ligand_types,
            about=(1.0, 2.0, 3.0),
            seeds=(12345, 67890),
        ),
        runtime=RuntimeConfig(
            paths=RuntimePaths(
                work_root=tmp_path / "work", output_root=tmp_path / "output"
            )
        ),
    )
    lines = dpf.dpf_text.splitlines()
    assert f"fld {grid.plan.field}" in lines
    assert f"move {grid.plan.ligand}" in lines
    assert [line for line in lines if line.startswith("map ")] == [
        f"map {path}" for _, path in grid.plan.maps[:-2]
    ]
    assert f"elecmap {grid.plan.maps[-2][1]}" in lines
    assert f"desolvmap {grid.plan.maps[-1][1]}" in lines
    assert not dpf.dpf_path.exists()


def test_long_parent_paths_do_not_reach_native_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = tmp_path / ("fld directory " + "a" * 100) / ("b" * 100)
    parent.mkdir(parents=True)
    _mock_engine(monkeypatch, "none")
    result = _execute(parent)
    assert len(str(result.plan.xyz)) > 220
    assert str(parent) not in result.plan.gpf_text
    assert result.plan.field.is_file()
    assert all(item.path.is_absolute() for item in result.docking_inputs())


def test_legacy_absolute_grid_replay(tmp_path: Path) -> None:
    # The old accepted path representation remains explicit and exact.
    plan = AutoGridPlan(
        directory=tmp_path,
        geometry=_geometry(),
        receptor_types=("C", "HD", "OA"),
        ligand_types=("C", "OA"),
        relative_paths=False,
    )
    _write_native_fixture(tmp_path, "none", legacy=True)
    validate_autogrid_field(plan)
    for _, path in plan.maps:
        validate_autogrid_map(path, plan)
