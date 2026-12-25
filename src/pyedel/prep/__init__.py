"""Package-controlled preparation of receptors and ligands.

The core (contracts, altloc, templates, mapping, provenance) is pure. The
adapters (:mod:`pyedel.prep.receptor`, :mod:`pyedel.prep.ligand`) run pinned
external engines inside the Poetry environment and are imported lazily so that
importing the base package never requires the optional ``preparation`` extra.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyedel.prep.acetylation import (
    DonorAcetylation,
    GeometryError,
    construct_donor_acetylation,
)
from pyedel.prep.altloc import (
    AltlocPlan,
    count_short_contacts,
    plan_alternate_locations,
    select_alternate_locations,
    select_from_altloc_plan,
)
from pyedel.prep.contracts import (
    AltlocChoice,
    AltlocPolicy,
    AltlocPreparationContext,
    AltlocSelection,
    AtomIdentityMapping,
    AtomRecord,
    CTerminalState,
    NTerminalState,
    TerminalChemistry,
    QualifiedReceptorInput,
    LigandPreparationRequest,
    PilotJob,
    PreparationCheck,
    PreparationProvenance,
    PreparationStatus,
    PreparedChemicalState,
    PreparedLigand,
    PreparedReceptor,
    ReceptorPreparationRequest,
    ResidueKey,
    ResidueTemplateAssignment,
)
from pyedel.prep.input_set import PilotInputSet, build_pilot_input_set
from pyedel.prep.mapping import AtomMappingResult, map_prepared_to_source
from pyedel.prep.modified_residues import ModifiedResidueExpectation
from pyedel.prep.provenance import canonical_digest, file_sha256, write_manifest
from pyedel.prep.templates import (
    TemplatePolicy,
    assign_residue_templates,
    meeko_template_argument,
    validate_terminal_atom_inventory,
)


if TYPE_CHECKING:  # pragma: no cover - typing only
    from pyedel.prep.chemical_states import (
        ChemicalState,
        EnumerationOrder,
        EnumerationResult,
        EnumerationStatus,
        enumerate_chemical_states,
        enumerate_protonation_states,
        enumerate_tautomers,
    )
    from pyedel.prep.standardization import (
        StandardizationResult,
        StandardizationStatus,
        standardize_smiles,
    )
    from pyedel.prep.ligand import prepare_ligand, prepare_ligand_from_sdf
    from pyedel.prep.receptor import (
        ReceptorExpectations,
        load_prepared_receptor,
        prepare_receptor,
    )


__all__ = [
    "DonorAcetylation",
    "GeometryError",
    "construct_donor_acetylation",
    "AltlocChoice",
    "AltlocPlan",
    "AltlocPolicy",
    "AltlocPreparationContext",
    "AltlocSelection",
    "AtomIdentityMapping",
    "AtomMappingResult",
    "AtomRecord",
    "CTerminalState",
    "NTerminalState",
    "TerminalChemistry",
    "QualifiedReceptorInput",
    "LigandPreparationRequest",
    "ModifiedResidueExpectation",
    "PilotInputSet",
    "PilotJob",
    "PreparationCheck",
    "PreparationProvenance",
    "PreparationStatus",
    "PreparedChemicalState",
    "PreparedLigand",
    "PreparedReceptor",
    "ReceptorPreparationRequest",
    "ResidueKey",
    "ResidueTemplateAssignment",
    "TemplatePolicy",
    "ChemicalState",
    "EnumerationOrder",
    "EnumerationResult",
    "EnumerationStatus",
    "enumerate_chemical_states",
    "enumerate_protonation_states",
    "enumerate_tautomers",
    "StandardizationResult",
    "StandardizationStatus",
    "standardize_smiles",
    "assign_residue_templates",
    "build_pilot_input_set",
    "canonical_digest",
    "count_short_contacts",
    "file_sha256",
    "map_prepared_to_source",
    "meeko_template_argument",
    "validate_terminal_atom_inventory",
    "plan_alternate_locations",
    "select_alternate_locations",
    "select_from_altloc_plan",
    "load_prepared_receptor",
    "prepare_ligand",
    "prepare_ligand_from_sdf",
    "prepare_receptor",
    "ReceptorExpectations",
    "write_manifest",
]


def __getattr__(name: str):
    """Import engine adapters lazily so the core stays dependency-free."""
    if name in {"prepare_receptor", "load_prepared_receptor", "ReceptorExpectations"}:
        from pyedel.prep import receptor

        return getattr(receptor, name)
    if name in {"prepare_ligand", "prepare_ligand_from_sdf"}:
        from pyedel.prep import ligand

        return getattr(ligand, name)
    if name in {
        "ChemicalState",
        "EnumerationOrder",
        "EnumerationResult",
        "EnumerationStatus",
        "enumerate_chemical_states",
        "enumerate_protonation_states",
        "enumerate_tautomers",
    }:
        from pyedel.prep import chemical_states

        return getattr(chemical_states, name)
    if name in {"standardize_smiles", "StandardizationResult", "StandardizationStatus"}:
        from pyedel.prep import standardization

        return getattr(standardization, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
