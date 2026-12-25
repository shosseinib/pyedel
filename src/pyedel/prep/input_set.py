"""Explicit receptor x ligand input-set construction for the calibration pilot.

Every job must resolve to a prepared receptor and a prepared ligand state that
passed their own checks. Missing, duplicated or substituted artifacts fail the
set instead of being filled in.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from pyedel.prep._validation import require_type

from pyedel.prep.contracts import (
    PilotJob,
    PreparationCheck,
    PreparationStatus,
    PreparedLigand,
    PreparedReceptor,
)


__all__ = ["PilotInputSet", "build_pilot_input_set"]


@dataclass(frozen=True, slots=True, kw_only=True)
class PilotInputSet:
    """Validated explicit input set for the 30-job calibration pilot."""

    jobs: tuple[PilotJob, ...]
    receptors: tuple[PreparedReceptor, ...]
    ligands: tuple[PreparedLigand, ...]
    checks: tuple[PreparationCheck, ...]

    def __post_init__(self) -> None:
        """Validate the container."""
        require_type(self.jobs, tuple, "jobs must be a non-empty tuple.")
        if not self.jobs:
            raise ValueError("jobs must be a non-empty tuple.")
        require_type(self.receptors, tuple, "receptors must be a non-empty tuple.")
        if not self.receptors:
            raise ValueError("receptors must be a non-empty tuple.")
        require_type(self.ligands, tuple, "ligands must be a non-empty tuple.")
        if not self.ligands:
            raise ValueError("ligands must be a non-empty tuple.")
        require_type(self.checks, tuple, "checks must be a non-empty tuple.")
        if not self.checks:
            raise ValueError("checks must be a non-empty tuple.")

    @property
    def passed(self) -> bool:
        """Return whether every J check passed."""
        return all(check.status is PreparationStatus.PASS for check in self.checks)

    def record(self) -> dict[str, object]:
        """Return a deterministic serialization record with artifact hashes."""
        receptor_hashes = {
            receptor.receptor_id: receptor.pdbqt_sha256 for receptor in self.receptors
        }
        ligand_hashes = {
            ligand.compound_id: ligand.pdbqt_sha256 for ligand in self.ligands
        }
        return {
            "receptors": dict(sorted(receptor_hashes.items())),
            "ligands": dict(sorted(ligand_hashes.items())),
            "jobs": [
                {
                    "job_id": job.job_id,
                    "receptor_id": job.receptor_id,
                    "receptor_sha256": receptor_hashes[job.receptor_id],
                    "compound_id": job.compound_id,
                    "ligand_sha256": ligand_hashes[job.compound_id],
                    "state_label": job.state_label,
                    "exhaustiveness": job.exhaustiveness,
                    "seed": job.seed,
                    "box_center": list(job.box_center),
                    "box_size": list(job.box_size),
                    "phase": job.phase,
                    "t8_context": job.t8_context,
                    "pilot_use": job.pilot_use,
                }
                for job in self.jobs
            ],
        }


def build_pilot_input_set(
    *,
    jobs: tuple[PilotJob, ...],
    receptors: tuple[PreparedReceptor, ...],
    ligands: tuple[PreparedLigand, ...],
    expected_job_ids: tuple[str, ...],
    receptor_phase: Mapping[str, int],
) -> PilotInputSet:
    """Validate the explicit 30-job input set and return it.

    Checks J1-J5: identifiers and count; explicit artifact resolution; declared
    ligand state and engine parameters; phase partition; provenance and reuse.

    Raises:
        ValueError: on an inconsistent input set.
    """
    require_type(jobs, tuple, "jobs must be a non-empty tuple.")
    if not jobs:
        raise ValueError("jobs must be a non-empty tuple.")
    require_type(expected_job_ids, tuple, "expected_job_ids must be a non-empty tuple.")
    if not expected_job_ids:
        raise ValueError("expected_job_ids must be a non-empty tuple.")
    receptor_by_id = {receptor.receptor_id: receptor for receptor in receptors}
    ligand_by_id = {ligand.compound_id: ligand for ligand in ligands}
    if len(receptor_by_id) != len(receptors):
        raise ValueError("receptors must not repeat an identifier.")
    if len(ligand_by_id) != len(ligands):
        raise ValueError("ligands must not repeat a compound identifier.")

    checks: list[PreparationCheck] = []

    def record(check_id: str, passed: bool, detail: str) -> None:
        checks.append(
            PreparationCheck(
                check_id=check_id,
                status=PreparationStatus.PASS if passed else PreparationStatus.FAIL,
                detail=detail,
            )
        )

    job_ids = tuple(job.job_id for job in jobs)
    record(
        "J1",
        job_ids == expected_job_ids and len(set(job_ids)) == len(job_ids),
        f"jobs={len(job_ids)}; expected={len(expected_job_ids)}; unique={len(set(job_ids))}",
    )

    unresolved = [
        job.job_id
        for job in jobs
        if job.receptor_id not in receptor_by_id or job.compound_id not in ligand_by_id
    ]
    failed_artifacts = [
        job.job_id
        for job in jobs
        if job.receptor_id in receptor_by_id
        and job.compound_id in ligand_by_id
        and not (
            receptor_by_id[job.receptor_id].passed
            and ligand_by_id[job.compound_id].passed
        )
    ]
    record(
        "J2",
        not unresolved and not failed_artifacts,
        f"unresolved={unresolved[:5]}; failed artifacts={failed_artifacts[:5]}",
    )

    state_mismatch = [
        job.job_id
        for job in jobs
        if job.compound_id in ligand_by_id
        and job.state_label != ligand_by_id[job.compound_id].state.state_label
    ]
    bad_engine = [
        job.job_id
        for job in jobs
        if job.exhaustiveness not in (1, 8) or job.seed != 20261110
    ]
    record(
        "J3",
        not state_mismatch and not bad_engine,
        f"state mismatches={state_mismatch[:5]}; bad engine rows={bad_engine[:5]}",
    )

    phase_mismatch = [
        job.job_id for job in jobs if receptor_phase.get(job.receptor_id) != job.phase
    ]
    phase_counts = {
        1: sum(1 for job in jobs if job.phase == 1),
        2: sum(1 for job in jobs if job.phase == 2),
    }
    record(
        "J4",
        not phase_mismatch and phase_counts == {1: 20, 2: 10},
        f"phase mismatches={phase_mismatch[:5]}; counts={phase_counts}",
    )

    missing_flags = [
        job.job_id for job in jobs if not job.t8_context or not job.pilot_use
    ]
    bad_box = [
        job.job_id
        for job in jobs
        if len(job.box_center) != 3
        or len(job.box_size) != 3
        or any(value <= 0 for value in job.box_size)
    ]
    ligand_hash_by_state = {
        (ligand.compound_id, ligand.state.state_label): ligand.pdbqt_sha256
        for ligand in ligands
    }
    reused = all(
        ligand_hash_by_state.get((job.compound_id, job.state_label)) for job in jobs
    )
    record(
        "J5",
        not missing_flags and not bad_box and reused,
        f"missing flags={missing_flags[:5]}; bad boxes={bad_box[:5]}; "
        f"ligand hash reused={reused}",
    )

    result = PilotInputSet(
        jobs=jobs,
        receptors=receptors,
        ligands=ligands,
        checks=tuple(checks),
    )
    if not result.passed:
        failures = [
            check.check_id for check in checks if check.status is PreparationStatus.FAIL
        ]
        raise ValueError(f"pilot input set failed checks: {failures}")
    return result
