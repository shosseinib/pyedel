"""Score terms shared by native AutoDock4 result producers."""

from .results import DockingScoreTerm

AUTODOCK4_VDW_HBOND_DESOLV_TERM = DockingScoreTerm(
    name="autodock4_vdw_hbond_desolv_energy",
    unit="kcal/mol",
)

AUTODOCK4_ELECTROSTATIC_TERM = DockingScoreTerm(
    name="autodock4_electrostatic_energy",
    unit="kcal/mol",
)

AUTODOCK4_FINAL_INTERNAL_TERM = DockingScoreTerm(
    name="autodock4_final_total_internal_energy",
    unit="kcal/mol",
)

AUTODOCK4_TORSIONAL_FREE_ENERGY_TERM = DockingScoreTerm(
    name="autodock4_torsional_free_energy",
    unit="kcal/mol",
)
