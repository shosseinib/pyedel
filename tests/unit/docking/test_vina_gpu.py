"""G0 configuration and output validation without starting an engine."""

from pathlib import Path

import pytest

from pyedel.docking.autogrid import AutoGridGeometry
from pyedel.docking.vina_gpu import BoundedVinaGpu
from pyedel.prep.provenance import file_sha256

_ATOM = (
    "ATOM      1  C   CYS A   1       3.857  -0.452  11.024  1.00  0.00    +0.273 C "
)


def test_g0_readback_requires_frozen_config_and_device(tmp_path: Path) -> None:
    adapter = BoundedVinaGpu(
        executable=tmp_path / "binary",
        executable_sha256="0" * 64,
        cache=tmp_path,
        kernels=(),
    )
    box = AutoGridGeometry(center=(1.0, 2.0, 3.0), npts=(2, 4, 6))
    receptor = tmp_path / "receptor.pdbqt"
    ligand = tmp_path / "ligand.pdbqt"
    output = tmp_path / "gpu.pdbqt"
    ligand.write_text(_ATOM + "\n")
    output.write_text(
        "MODEL 1\nREMARK VINA RESULT: -7.5 0 0\nROOT\n"
        + _ATOM
        + "\nENDROOT\nTORSDOF 0\nENDMDL\n"
    )
    opts = adapter.settings(receptor, ligand, box, output)
    assert opts["thread"] == "8000" and opts["seed"] == "20261110"
    assert "search_depth" not in opts
    assert "cpu" not in opts
    config = tmp_path / "vina-gpu.conf"
    config.write_text("".join(f"{k} = {v}\n" for k, v in opts.items()))
    log = tmp_path / "native.stdout"
    log.write_text(
        "GPU Platform: NVIDIA CUDA\nGPU Device: Quadro M2000M\n"
        "Using heuristic search_depth\nUsing random seed: 20261110\n"
        "AutoDockVina-GPU3 total runtime = 1.5 s\n"
    )
    score = adapter.readback(receptor, ligand, box, output).poses[0].score
    assert score is not None and score.affinity == -7.5
    ligand.write_text(_ATOM.replace("+0.273", "+0.274") + "\n")
    with pytest.raises(ValueError, match="atom inventory"):
        adapter.readback(receptor, ligand, box, output)
    log.write_text(log.read_text().replace("NVIDIA CUDA", "PoCL"))
    with pytest.raises(ValueError, match="device"):
        adapter.readback(receptor, ligand, box, output)
    config.write_text(config.read_text() + "search_depth = 5\n")
    with pytest.raises(ValueError, match="configuration"):
        adapter.readback(receptor, ligand, box, output)


def test_g0_checks_both_cached_kernels(tmp_path: Path) -> None:
    executable = tmp_path / "binary"
    executable.write_bytes(b"executable")
    entries: list[tuple[str, str]] = []
    for name in ("Kernel1_Opt.bin", "Kernel2_Opt.bin"):
        file = tmp_path / name
        file.write_bytes(name.encode())
        entries.append((name, file_sha256(file)))
    adapter = BoundedVinaGpu(
        executable=executable,
        executable_sha256=file_sha256(executable),
        cache=tmp_path,
        kernels=tuple(entries),
    )
    adapter.verify_engine()
    (tmp_path / "Kernel2_Opt.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="cache digest"):
        adapter.verify_engine()
