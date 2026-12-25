"""Verify built source integrity and install the wheel in a clean Poetry env."""

from __future__ import annotations

import os
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path


def check_package(root: Path) -> None:
    wheels = tuple((root / "dist").glob("*.whl"))
    sources = tuple((root / "dist").glob("*.tar.gz"))
    if len(wheels) != 1 or len(sources) != 1:
        raise ValueError("expected exactly one wheel and one source distribution")
    wheel, source = wheels[0], sources[0]
    with zipfile.ZipFile(wheel) as built, tarfile.open(source) as archive:
        for path in (root / "src" / "pyedel").rglob("*.py"):
            relative = path.relative_to(root / "src").as_posix()
            expected = path.read_bytes()
            if built.read(relative) != expected:
                raise ValueError(f"wheel source mismatch: {relative}")
            matches = [
                member
                for member in archive.getmembers()
                if member.name.endswith("/src/" + relative)
            ]
            if len(matches) != 1:
                raise ValueError(f"sdist module missing or duplicated: {relative}")
            stream = archive.extractfile(matches[0])
            if stream is None or stream.read() != expected:
                raise ValueError(f"sdist source mismatch: {relative}")
        if any(
            name.startswith(("tests/", "project_artifacts/", "dataset/"))
            for name in built.namelist()
        ):
            raise ValueError("private or non-package content in wheel")
    print("PASS: every wheel/sdist Python module matches source")
    environment = dict(os.environ)
    environment.pop("VIRTUAL_ENV", None)
    environment["POETRY_VIRTUALENVS_IN_PROJECT"] = "true"
    with tempfile.TemporaryDirectory(prefix="pyedel-wheel-smoke-") as directory:
        target = Path(directory)
        (target / "pyproject.toml").write_text(
            '[project]\nname="pyedel-wheel-smoke"\nversion="0.0.0"\n'
            'requires-python=">=3.14,<3.15"\n[tool.poetry]\npackage-mode=false\n'
        )
        prefix = ["poetry", "-C", directory]
        subprocess.run(
            [*prefix, "env", "use", sys.executable], env=environment, check=True
        )
        # pip only installs the already built artifact, with no dependency
        # resolution or parallel dependency declaration. Poetry owns the env.
        subprocess.run(
            [*prefix, "run", "python", "-m", "pip", "install", "--no-deps", str(wheel)],
            env=environment,
            check=True,
        )
        subprocess.run(
            [
                *prefix,
                "run",
                "python",
                "-I",
                "-c",
                "import importlib.util, sys; from pathlib import Path; "
                "import pyedel, pyedel.prep, pyedel.data; "
                "assert Path(pyedel.__file__).is_relative_to(Path(sys.prefix)); "
                "assert importlib.util.find_spec('rdkit') is None; "
                "print('PASS: clean wheel core/prep/data imports without optional RDKit')",
            ],
            env=environment,
            check=True,
        )


if __name__ == "__main__":
    check_package(Path.cwd())
