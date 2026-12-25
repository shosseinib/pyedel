"""Native bounded Vina-GPU G0 search and validation."""

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from pyedel.docking.autogrid import AutoGridGeometry
from pyedel.docking.vina_pdbqt import VinaPdbqtOutput, parse_vina_pdbqt
from pyedel.prep.provenance import file_sha256


@dataclass(frozen=True, slots=True)
class BoundedVinaGpu:
    executable: Path
    executable_sha256: str
    cache: Path
    kernels: tuple[tuple[str, str], ...]

    def verify_engine(self) -> None:
        if file_sha256(self.executable) != self.executable_sha256:
            raise ValueError("G0 executable digest mismatch")
        if {name for name, _ in self.kernels} != {"Kernel1_Opt.bin", "Kernel2_Opt.bin"}:
            raise ValueError("G0 requires both verified kernel binaries")
        for name, digest in self.kernels:
            if file_sha256(self.cache / name) != digest:
                raise ValueError(f"G0 kernel cache digest mismatch: {name}")

    def settings(
        self, receptor: Path, ligand: Path, box: AutoGridGeometry, output: Path
    ) -> dict[str, str]:
        settings = {
            "receptor": str(receptor),
            "ligand": str(ligand),
            "thread": "8000",
            "opencl_binary_path": str(self.cache),
            "seed": "20261110",
            "num_modes": "9",
            "energy_range": "3",
            "rilc_bfgs": "1",
            "out": str(output),
        }
        for axis, center, size in zip("xyz", box.center, box.size, strict=True):
            settings[f"center_{axis}"] = str(center)
            settings[f"size_{axis}"] = str(size)
        return settings

    def search(
        self,
        receptor: Path,
        ligand: Path,
        box: AutoGridGeometry,
        directory: Path,
        timeout: float,
    ) -> Path:
        self.verify_engine()
        output = directory / "gpu.pdbqt"
        config = directory / "vina-gpu.conf"
        settings = self.settings(receptor, ligand, box, output)
        config.write_text("".join(f"{k} = {v}\n" for k, v in settings.items()))
        with (
            (directory / "native.stdout").open("xb") as stdout,
            (directory / "native.stderr").open("xb") as stderr,
        ):
            process = subprocess.run(
                (str(self.executable), "--config", str(config)),
                cwd=directory,
                stdout=stdout,
                stderr=stderr,
                timeout=timeout,
                check=False,
            )
        if process.returncode:
            raise ValueError(f"Vina-GPU exited {process.returncode}")
        self.verify_engine()
        return output

    def readback(
        self, receptor: Path, ligand: Path, box: AutoGridGeometry, output: Path
    ) -> VinaPdbqtOutput:
        config = output.parent / "vina-gpu.conf"
        entries = [
            tuple(piece.strip() for piece in line.split("=", 1))
            for line in config.read_text().splitlines()
        ]
        if any(len(pair) != 2 for pair in entries):
            raise ValueError("Malformed G0 configuration")
        actual = {pair[0]: pair[1] for pair in entries}
        if len(actual) != len(entries) or actual != self.settings(
            receptor, ligand, box, output
        ):
            raise ValueError("G0 configuration differs from frozen settings")
        log = (output.parent / "native.stdout").read_text()
        if not all(
            witness in log
            for witness in (
                "GPU Platform: NVIDIA CUDA",
                "GPU Device: Quadro M2000M",
                "Using heuristic search_depth",
                "Using random seed: 20261110",
            )
        ) or not re.search(r"total runtime = [0-9.]+ s", log):
            raise ValueError("G0 search completion or device evidence missing")
        parsed = parse_vina_pdbqt(output.read_text())
        if not 1 <= len(parsed.poses) <= 9:
            raise ValueError("G0 emitted invalid mode count")
        atoms = {
            int(line[6:11]): (line[77:].strip(), float(line[70:76]))
            for line in ligand.read_text().splitlines()
            if line.startswith(("ATOM  ", "HETATM"))
        }
        for pose in parsed.poses:
            observed = {
                atom.serial: (atom.autodock_type, atom.partial_charge)
                for atom in pose.ligand_atoms
            }
            if observed != atoms:
                raise ValueError("G0 pose differs from prepared atom inventory")
        return parsed
