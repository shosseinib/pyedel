"""The registry shell retains parent denominators and rejects overwrites."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from pyedel.prep.chemical_states import (
    EnumerationResult,
    EnumerationStatus,
    enumerate_tautomers,
)
from tools import probe_chemical_state_registry as probe


def _invoke(input_path: Path, out: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "probe",
            "--input",
            str(input_path),
            "--out",
            str(out),
            "--id-column",
            "working_compound_id",
        ],
    )
    return probe.main()


def test_failed_input_remains_in_parent_level_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text(
        "working_compound_id,smiles_canonical,provisional_Ki_nM_NOT_ADMITTED\n"
        "A,CCO,12\n"
        "B,C1CCC,34\n"
    )

    def enumerate_fixture(
        parent: str, smiles: str, **_options: object
    ) -> EnumerationResult:
        return enumerate_tautomers(parent, smiles)

    monkeypatch.setattr(probe, "enumerate_chemical_states", enumerate_fixture)
    output = tmp_path / "evidence"
    assert _invoke(registry, output, monkeypatch) == 1
    lines = (output / "chemical_states.jsonl").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    assert len(rows) == 2
    assert [r["parent_id"] for r in rows] == ["A", "B"]
    assert [r["status"] for r in rows] == ["COMPLETE", "FAILED"]
    assert all("provisional_Ki_nM_NOT_ADMITTED" not in r for r in rows)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["n_parents"] == 2
    assert manifest["n_rows"] == 2


def test_registry_refuses_duplicate_parent_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text("working_compound_id,smiles_canonical\nA,CCO\nA,CCN\n")
    output = tmp_path / "result"
    with pytest.raises(ValueError, match="duplicate operational parent identity"):
        _invoke(registry, output, monkeypatch)
    assert not output.exists()


def test_registry_refuses_to_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text("working_compound_id,smiles_canonical\nA,CCO\n")
    output = tmp_path / "evidence"
    output.mkdir()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        _invoke(registry, output, monkeypatch)


@pytest.mark.parametrize("completed", [True, False])
def test_review_status_is_independent_of_route_completion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, completed: bool
) -> None:
    registry = tmp_path / "registry.csv"
    registry.write_text("working_compound_id,smiles_canonical\nA,CCO\n")

    def enumerate_fixture(
        parent: str, smiles: str, **_options: object
    ) -> EnumerationResult:
        result = enumerate_tautomers(parent, smiles)
        return replace(
            result,
            status=EnumerationStatus.REVIEW_REQUIRED,
            states=result.states if completed else (),
        )

    monkeypatch.setattr(probe, "enumerate_chemical_states", enumerate_fixture)
    output = tmp_path / "evidence"
    assert _invoke(registry, output, monkeypatch) == (0 if completed else 1)
    row = json.loads((output / "chemical_states.jsonl").read_text())
    assert row["status"] == "REVIEW_REQUIRED"
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["n_parents_with_completed_routes"] == int(completed)
