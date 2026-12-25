"""Read-only 2D registry probe using public PyEDEL chemical-state API.

This tool is an I/O shell, not a second chemical-state implementation.
It writes one JSONL record per parent, including failed/incomplete parents.
Exit zero means both routes completed for every parent. Scientific review
statuses are independent of that exit code.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from pyedel.prep.chemical_states import (
    EnumerationOrder,
    EnumerationResult,
    EnumerationStatus,
    enumerate_chemical_states,
)


def _parse() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--id-column", default="canonical_parent_identity")
    parser.add_argument("--smiles-column", default="smiles_canonical")
    return parser.parse_args()


def _routes_completed(result: EnumerationResult) -> bool:
    # An input held for standardization review never reaches either route.
    return bool(result.states) and result.status in (
        EnumerationStatus.COMPLETE,
        EnumerationStatus.REVIEW_REQUIRED,
    )


def main() -> int:
    options = _parse()
    source: Path = options.input
    output: Path = options.out
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing evidence: {output}")
    with source.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(
            reader.fieldnames
        ):
            raise ValueError("missing or duplicated input header")
        if (
            options.id_column not in reader.fieldnames
            or options.smiles_column not in reader.fieldnames
        ):
            raise ValueError("required id/SMILES column absent")
        records = list(reader)
    if not records or any(None in record for record in records):
        raise ValueError("empty registry or extra unexpected CSV fields")
    identities = [record[options.id_column] for record in records]
    if any(not identity or not identity.strip() for identity in identities):
        raise ValueError("empty parent identity")
    if len(set(identities)) != len(identities):
        raise ValueError("duplicate operational parent identity")

    results: list[EnumerationResult] = []
    for record in records:
        identity = record[options.id_column]
        smiles = record[options.smiles_column]
        # Each record contains nested variants, never independently labeled rows.
        result = enumerate_chemical_states(
            identity,
            smiles or "",
            order=EnumerationOrder.BOTH_FOR_COMPARISON,
        )
        results.append(result)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "chemical_states.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(
                json.dumps(asdict(result), ensure_ascii=False, sort_keys=True) + "\n"
            )
    counts = {
        status.value: sum(r.status is status for r in results)
        for status in EnumerationStatus
    }
    routes_completed = sum(_routes_completed(result) for result in results)
    manifest = {
        "schema": "pyedel.chemical_state_probe.v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(source.resolve()),
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "n_parents": len(records),
        "n_rows": len(results),
        "status_counts": counts,
        "order": EnumerationOrder.BOTH_FOR_COMPARISON.value,
        "ph_reference": 7.4,
        "comparison_only": True,
        "n_parents_with_completed_routes": routes_completed,
        "no_ki_replication": True,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps({"n_parents": len(records), "status_counts": counts}, sort_keys=True)
    )
    return 0 if routes_completed == len(records) else 1


if __name__ == "__main__":
    sys.exit(main())
