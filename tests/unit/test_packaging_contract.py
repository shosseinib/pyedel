"""Regression tests for package dependency boundaries."""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import cast


_PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def _project_metadata() -> dict[str, object]:
    with _PYPROJECT.open("rb") as stream:
        return tomllib.load(stream)["project"]


def test_rdkit_is_cheminformatics_extra_not_core_dependency() -> None:
    project = _project_metadata()
    core_dependencies = tuple(cast(list[str], project["dependencies"]))
    optional_dependencies = cast(dict[str, list[str]], project["optional-dependencies"])
    cheminformatics = tuple(optional_dependencies["cheminformatics"])

    assert not any(
        dependency.lower().startswith("rdkit ") for dependency in core_dependencies
    )
    assert cheminformatics.count("rdkit (>=2026.3.6,<2027.0.0)") == 1
