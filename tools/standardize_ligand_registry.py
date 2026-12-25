#!/usr/bin/env python3.14
"""Read-only-input batch adapter for pyedel.prep.standardize_smiles.

Use a separate evidence directory. This script contains no chemistry policy.
Rows remain traceable, including invalid structures requiring review.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

from rdkit import rdBase

from pyedel.prep import StandardizationStatus, file_sha256, standardize_smiles


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--id-column", default="working_compound_id")
    parser.add_argument("--smiles-column", default="smiles_canonical")
    parser.add_argument("--expected-count", type=int)
    args = parser.parse_args()

    input_path = args.input.resolve(strict=True)
    output_dir = args.output_dir.resolve()
    if output_dir == input_path.parent or output_dir == input_path:
        parser.error("output directory must differ from input location")
    if args.expected_count is not None and args.expected_count < 1:
        parser.error("expected count must be positive")
    snapshot = input_path.read_bytes()
    input_digest = hashlib.sha256(snapshot).hexdigest()
    with io.StringIO(snapshot.decode("utf-8"), newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames
        if fields is None:
            parser.error("CSV header missing")
        if len(set(fields)) != len(fields) or any(not field for field in fields):
            parser.error("CSV header must have unique nonblank column names")
        required = {args.id_column, args.smiles_column}
        if not required.issubset(fields):
            parser.error(f"missing required columns: {sorted(required - set(fields))}")
        rows = list(reader)

    if any(None in row or any(value is None for value in row.values()) for row in rows):
        parser.error("every CSV row must match the header column count")
    reserved_qc = {
        "source_smiles",
        "smiles_normalized",
        "standardization_status",
        "review_reasons",
        "input_canonical_smiles",
        "fragment_count_before",
        "fragment_count_after",
        "formal_charge_before",
        "formal_charge_after",
        "unassigned_stereo_before",
        "unassigned_stereo_after",
    }
    if args.id_column in reserved_qc:
        parser.error("identifier column conflicts with a QC output column")

    identifiers = [rec[args.id_column].strip() for rec in rows]
    if not rows or any(not identifier for identifier in identifiers):
        parser.error("every source row must have a nonblank identifier")
    if len(set(identifiers)) != len(identifiers):
        parser.error("source identifiers are not unique")
    if args.expected_count is not None and len(rows) != args.expected_count:
        parser.error(f"expected {args.expected_count} rows, found {len(rows)}")
    if {"smiles_normalized", "standardization_status"} & set(fields):
        parser.error("input has output columns; refuse to overwrite")

    reports: list[dict[str, str]] = []
    standardized: list[dict[str, str]] = []
    for rec in rows:
        source = rec[args.smiles_column]
        try:
            result = standardize_smiles(source)
            normalized = result.normalized_smiles
            status = result.status.value
            reasons = result.review_reasons
            report = {
                "input_canonical_smiles": result.canonical_input_smiles,
                "fragment_count_before": str(result.fragment_count_before),
                "fragment_count_after": str(result.fragment_count_after),
                "formal_charge_before": str(result.formal_charge_before),
                "formal_charge_after": str(result.formal_charge_after),
                "unassigned_stereo_before": str(result.unassigned_stereocenters_before),
                "unassigned_stereo_after": str(result.unassigned_stereocenters_after),
            }
        except ValueError as exc:
            normalized, status, reasons = "", "FAIL", (str(exc),)
            report = {
                "input_canonical_smiles": "",
                "fragment_count_before": "",
                "fragment_count_after": "",
                "formal_charge_before": "",
                "formal_charge_after": "",
                "unassigned_stereo_before": "",
                "unassigned_stereo_after": "",
            }
        reports.append(
            {
                args.id_column: rec[args.id_column],
                "source_smiles": source,
                "smiles_normalized": normalized,
                "standardization_status": status,
                "review_reasons": "|".join(reasons),
                **report,
            }
        )
        standardized.append(
            {
                **rec,
                "smiles_normalized": normalized,
                "standardization_status": status,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    qc_path = output_dir / "standardization_qc.csv"
    reg_path = output_dir / "standardized_registry.csv"
    for path, header, entries in (
        (qc_path, list(reports[0].keys()), reports),
        (
            reg_path,
            [*fields, "smiles_normalized", "standardization_status"],
            standardized,
        ),
    ):
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=header)
            writer.writeheader()
            writer.writerows(entries)

    if file_sha256(input_path) != input_digest:
        raise RuntimeError("input file changed during standardization")
    counts = dict(sorted(Counter(r["standardization_status"] for r in reports).items()))
    manifest = {
        "tool": "pyedel.prep.standardize_smiles",
        "policy": "rdMolStandardize.Normalize; any changed graph requires review",
        "rdkit_version": rdBase.rdkitVersion,
        "implementation_sha256": file_sha256(
            Path(standardize_smiles.__code__.co_filename)
        ),
        "source_path": str(input_path),
        "source_sha256": input_digest,
        "rows": len(rows),
        "unique_id_count": len(set(identifiers)),
        "statuses": counts,
        "unassigned_stereo_parents": sum(
            int(r["unassigned_stereo_before"] or 0) > 0 for r in reports
        ),
        "output_sha256": {path.name: file_sha256(path) for path in (qc_path, reg_path)},
        "gate": (
            "PASS"
            if counts.get(StandardizationStatus.PASS_NO_CHANGE.value) == len(rows)
            else "FAIL"
        ),
        "boundary": (
            "Not protonation, tautomerism, dataset admission, docking, "
            "or Ki duplication"
        ),
    }
    (output_dir / "run_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "rows": manifest["rows"],
                "statuses": manifest["statuses"],
                "unassigned_stereo_parents": manifest["unassigned_stereo_parents"],
                "gate": manifest["gate"],
                "rdkit_version": manifest["rdkit_version"],
            },
            sort_keys=True,
        )
    )
    return 0 if manifest["gate"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
