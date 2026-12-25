"""Focused tests for the explicit 30-job input set."""

from __future__ import annotations

from collections.abc import Mapping
from typing import cast

import pytest

from pyedel.prep.contracts import (
    AltlocPolicy,
    AltlocSelection,
    AtomIdentityMapping,
    PilotJob,
    PreparationCheck,
    PreparationProvenance,
    PreparationStatus,
    PreparedChemicalState,
    PreparedLigand,
    PreparedReceptor,
    ResidueKey,
    ResidueTemplateAssignment,
)
from pyedel.prep.input_set import build_pilot_input_set


def _job(
    job_id: str, receptor: str, compound: str, phase: int, exhaust: int = 1
) -> PilotJob:
    return PilotJob(
        job_id=job_id,
        receptor_id=receptor,
        compound_id=compound,
        state_label="STATE",
        exhaustiveness=exhaust,
        seed=20261110,
        box_center=(0.0, 0.0, 0.0),
        box_size=(30.0, 30.0, 30.0),
        phase=phase,
        t8_context="OUTSIDE_FOLD_EVALUATION_PILOT_ONLY",
        pilot_use="FEASIBILITY_ONLY_NOT_PREDICTIVE_EVIDENCE",
    )


def _artifacts() -> tuple[tuple[PreparedReceptor, ...], tuple[PreparedLigand, ...]]:
    """Use real validated records at the input-set contract boundary."""
    provenance = PreparationProvenance(
        tool="test",
        tool_version="1",
        command=("test",),
        input_sha256="a" * 64,
        output_sha256="b" * 64,
        charge_model="gasteiger",
        created_utc="test",
        templates={"test": "test"},
        decisions={},
    )
    checks = (
        PreparationCheck(check_id="TEST", status=PreparationStatus.PASS, detail="test"),
    )
    receptors = tuple(
        PreparedReceptor(
            receptor_id=name,
            source_path="source",
            source_sha256="a" * 64,
            selected_pdb_path="selected",
            selected_pdb_sha256="a" * 64,
            pdbqt_path="pdbqt",
            pdbqt_sha256=f"{i:064x}",
            json_path="json",
            json_sha256="a" * 64,
            atoms=1,
            heavy_atoms=1,
            residues=1,
            altloc=AltlocSelection(
                policy=AltlocPolicy.OCCUPANCY_CLASH_LETTER,
                choices=(),
                override_events=(),
                short_contacts=(),
            ),
            templates=(
                ResidueTemplateAssignment(
                    residue=ResidueKey(chain="A", resseq=1),
                    resname="ALA",
                    template_key="ALA",
                    reason="test",
                ),
            ),
            provenance=provenance,
            checks=checks,
        )
        for i, name in enumerate(("4GCJA", "1FINA", "4CFVA"), start=1)
    )
    ligands = tuple(
        PreparedLigand(
            compound_id=name,
            state=PreparedChemicalState(
                compound_id=name,
                state_label="STATE",
                formal_charge=0,
                protonation_note="test",
                tautomer_note="test",
                stereochemistry_note="test",
                identity_inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-C",
            ),
            prepared_inchikey="AAAAAAAAAAAAAA-BBBBBBBBBB-C",
            prepared_charge=0,
            pdbqt_path="pdbqt",
            pdbqt_sha256=f"{i:064x}",
            atoms=1,
            heavy_atoms=1,
            torsdof=0,
            mapping=(
                AtomIdentityMapping(
                    source_index=0, prepared_serial=1, name="C", element="C"
                ),
            ),
            provenance=provenance,
            checks=checks,
        )
        for i, name in enumerate(("L73", "L16", "L91", "L60", "L165"), start=10)
    )
    return receptors, ligands


def _jobs() -> tuple[PilotJob, ...]:
    rows: list[PilotJob] = []
    index = 0
    for receptor, phase in (("4GCJA", 1), ("1FINA", 1), ("4CFVA", 2)):
        for compound in ("L73", "L16", "L91", "L60", "L165"):
            for exhaust in (1, 8):
                index += 1
                rows.append(
                    _job(f"PILOT_{index:03d}", receptor, compound, phase, exhaust)
                )
    return tuple(rows)


EXPECTED = tuple(f"PILOT_{index:03d}" for index in range(1, 31))
PHASES = {"4GCJA": 1, "1FINA": 1, "4CFVA": 2}


def test_valid_input_set_passes_and_records_hashes() -> None:
    receptors, ligands = _artifacts()
    result = build_pilot_input_set(
        jobs=_jobs(),
        receptors=receptors,
        ligands=ligands,
        expected_job_ids=EXPECTED,
        receptor_phase=PHASES,
    )
    assert result.passed
    record = result.record()
    jobs = record["jobs"]
    receptor_hashes = record["receptors"]
    assert isinstance(jobs, list)
    assert isinstance(receptor_hashes, dict)
    assert len(cast(list[object], jobs)) == 30
    assert set(cast(Mapping[object, object], receptor_hashes)) == {
        "4GCJA",
        "1FINA",
        "4CFVA",
    }


def test_duplicate_job_id_fails() -> None:
    receptors, ligands = _artifacts()
    jobs = _jobs()
    broken = jobs[:-1] + (jobs[0],)
    with pytest.raises(ValueError, match="J1"):
        build_pilot_input_set(
            jobs=broken,
            receptors=receptors,
            ligands=ligands,
            expected_job_ids=EXPECTED,
            receptor_phase=PHASES,
        )


def test_missing_ligand_fails() -> None:
    receptors, ligands = _artifacts()
    with pytest.raises(ValueError, match="J2"):
        build_pilot_input_set(
            jobs=_jobs(),
            receptors=receptors,
            ligands=ligands[:-1],
            expected_job_ids=EXPECTED,
            receptor_phase=PHASES,
        )


def test_phase_mismatch_fails() -> None:
    receptors, ligands = _artifacts()
    with pytest.raises(ValueError, match="J4"):
        build_pilot_input_set(
            jobs=_jobs(),
            receptors=receptors,
            ligands=ligands,
            expected_job_ids=EXPECTED,
            receptor_phase={"4GCJA": 2, "1FINA": 1, "4CFVA": 2},
        )
