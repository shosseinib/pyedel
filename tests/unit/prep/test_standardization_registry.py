"""CSV shell retains rows and experimental columns around the public API."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import pytest

from tools.standardize_ligand_registry import main


def _invoke(source: Path, output: Path, monkeypatch: pytest.MonkeyPatch) -> int:
    monkeypatch.setattr(
        sys,
        "argv",
        ["standardize", "--input", str(source), "--output-dir", str(output)],
    )
    return main()


def test_registry_preserves_all_rows_and_labels_on_invalid_smiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.csv"
    original = "working_compound_id,smiles_canonical,reported_Ki\nA,CCO,1.23\nB,not-smiles,4.56\n"
    source.write_text(original)
    output = tmp_path / "result"
    assert _invoke(source, output, monkeypatch) == 1
    with (output / "standardized_registry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert [row["working_compound_id"] for row in rows] == ["A", "B"]
    assert [row["reported_Ki"] for row in rows] == ["1.23", "4.56"]
    assert [row["standardization_status"] for row in rows] == ["PASS_NO_CHANGE", "FAIL"]
    assert rows[1]["smiles_canonical"] == "not-smiles"
    assert rows[1]["smiles_normalized"] == ""
    assert source.read_text() == original
    assert (output / "run_manifest.json").is_file()


def test_registry_preserves_cxsmiles_row_and_labels_on_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.csv"
    smiles = "C[C@H](F)Cl |&1:1|"
    original = f"working_compound_id,smiles_canonical,reported_Ki\nA,{smiles},1.23\n"
    source.write_text(original)
    output = tmp_path / "result"
    assert _invoke(source, output, monkeypatch) == 1
    with (output / "standardized_registry.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["working_compound_id"] == "A"
    assert rows[0]["smiles_canonical"] == smiles
    assert rows[0]["reported_Ki"] == "1.23"
    assert rows[0]["standardization_status"] == "FAIL"
    assert rows[0]["smiles_normalized"] == ""
    assert source.read_text() == original


@pytest.mark.parametrize(
    "contents",
    [
        "working_compound_id,smiles_canonical\nA,CCO\nA,CCN\n",
        "working_compound_id,smiles_canonical\n,CCO\n",
        "working_compound_id,smiles_canonical\nA\n",
        "working_compound_id,smiles_canonical\nA,CCO,extra\n",
        "working_compound_id,smiles_canonical,smiles_canonical\nA,CCO,CCN\n",
    ],
)
def test_malformed_registry_fails_before_output(
    contents: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.csv"
    source.write_text(contents)
    output = tmp_path / "result"
    with pytest.raises(SystemExit) as error:
        _invoke(source, output, monkeypatch)
    assert error.value.code == 2
    assert not output.exists()
    assert source.read_text() == contents


def test_existing_output_is_not_overwritten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "input.csv"
    source.write_text("working_compound_id,smiles_canonical\nA,CCO\n")
    output = tmp_path / "result"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("user evidence")
    with pytest.raises(FileExistsError):
        _invoke(source, output, monkeypatch)
    assert sentinel.read_text() == "user evidence"
