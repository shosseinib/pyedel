"""Test authorization and exact/reusable input exclusivity."""

from pathlib import Path

import pytest

from pyedel.docking.autogrid import AutoGridGeometry
from pyedel.docking.autogrid_execution import AutoGridError, generate_autogrid
from pyedel.docking.fabp4_dispatch import _jobs  # pyright: ignore[reportPrivateUsage]
from pyedel.prep.provenance import file_sha256


def test_dispatch_cannot_readmit_an_outer_holdout_into_inner_context(
    tmp_path: Path,
) -> None:
    manifest = tmp_path / "jobs.csv"
    matrix = tmp_path / "t8.csv"
    folds = tmp_path / "folds.csv"
    matrix.write_text(
        "origin,context,status\n"
        "3P6C:A:A,fold_01,ELIGIBLE\n"
        "3P6C:A:A,fold_01::fold_01,ELIGIBLE\n"
        "3P6C:A:A,fold_02,EXCLUDED_T8\n"
    )
    folds.write_text("working_compound_id,outer_test_fold\nCMPD_000001,fold_01\n")
    prefix = (
        "origin,parent_id,structure_id,receptor_path,ligand_path,"
        "receptor_sha256,ligand_sha256,allowed_contexts\n"
        "3P6C:A:A,CMPD_000001,s,/r.pdbqt,/l.pdbqt,a,b,"
    )
    manifest.write_text(prefix + "fold_01\n")
    assert _jobs(manifest, matrix, folds)[0].contexts == ("fold_01",)
    for unauthorized in ("fold_01::fold_01", "fold_02"):
        manifest.write_text(prefix + f"fold_01;{unauthorized}\n")
        with pytest.raises(ValueError, match="T8 authorization mismatch"):
            _jobs(manifest, matrix, folds)


def test_reusable_grid_rejects_exact_ligand_at_generation(tmp_path: Path) -> None:
    exe = tmp_path / "autogrid4"
    receptor = tmp_path / "r.pdbqt"
    exe.write_text("not executed")
    receptor.write_text("not parsed")
    with pytest.raises(AutoGridError, match="mutually exclusive"):
        generate_autogrid(
            receptor=receptor,
            receptor_sha256=file_sha256(receptor),
            ligand=tmp_path / "l.pdbqt",
            ligand_sha256="1" * 64,
            executable=exe,
            executable_sha256=file_sha256(exe),
            directory=tmp_path / "run",
            geometry=AutoGridGeometry(center=(1.0, 2.0, 3.0), npts=(2, 2, 2)),
            timeout_seconds=1,
            reusable_ligand_types=("C",),
        )
    assert not (tmp_path / "run").exists()
