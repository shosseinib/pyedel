"""Assembly of the frozen matched-evaluation inputs.

This module contains no fitting. It projects the frozen cohort, the audited
ligand identities and the signed structural matrix into the representation views
declared by SPEC 46, and returns them together with their provenance so a later
authorized run consumes exactly these artifacts.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path as Path

import numpy as np
from numpy.typing import NDArray as NDArray

from pyedel.evaluation.cohort import (
    CohortMaterializationError,
    FrozenCohortInputs,
    MaterializedCohort,
    materialize_cohort,
)
from pyedel.evaluation.fitting_contract import (
    BootstrapSpec,
    CandidateGrid,
    MatchedCells,
    PreprocessingSpec,
    RuntimeContract,
    build_candidate_grids,
    build_matched_cells,
)
from pyedel.evaluation.representations import (
    REPRESENTATION_WIDTHS,
    RepresentationView,
    StructuralSubset,
    build_representation_matrix,
)
from pyedel.modeling.contracts import Fold, FoldPlan, RegressionTarget
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "EvaluationPreparation",
    "PreparedFoldPlan",
    "prepare_evaluation_inputs",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class PreparedFoldPlan:
    """Outer plan and all four frozen three-fold contexts per outer fold."""

    outer_plan: FoldPlan
    inner_plans: tuple[tuple[str, int, FoldPlan], ...]

    def __post_init__(self) -> None:
        outer_ids = tuple(fold.fold_id for fold in self.outer_plan.folds)
        expected = tuple(
            (fold_id, context) for fold_id in outer_ids for context in range(4)
        )
        observed = tuple((fold_id, context) for fold_id, context, _ in self.inner_plans)
        if observed != expected:
            raise ValueError("all four inner contexts must follow each outer fold.")
        if any(len(plan.folds) != 3 for _, _, plan in self.inner_plans):
            raise ValueError("every frozen inner context must contain three folds.")


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationPreparation:
    """Everything the authorized fitting run needs, plus its provenance."""

    cohort: MaterializedCohort
    folds: PreparedFoldPlan
    views: tuple[RepresentationView, ...]
    cells: MatchedCells
    grid: CandidateGrid
    runtime: RuntimeContract
    bootstrap: BootstrapSpec
    preprocessing: PreprocessingSpec
    source_sha256: dict[str, str]

    def view(self, representation_id: str) -> RepresentationView:
        """Return one prepared representation view."""
        for view in self.views:
            if view.representation_id == representation_id:
                return view
        raise ValueError(f"representation {representation_id!r} was not prepared.")

    @property
    def target(self) -> RegressionTarget:
        """Return the curated regression target."""
        return self.cohort.target

    def fingerprint(self) -> str:
        """Bind numeric values, labels, folds and study contract to one digest."""
        digest = hashlib.sha256()
        for view in sorted(self.views, key=lambda item: item.representation_id):
            digest.update(view.representation_id.encode("utf-8"))
            digest.update(
                np.ascontiguousarray(view.matrix.values, dtype="<f8").tobytes()
            )
        metadata = {
            "compounds": self.cohort.compound_ids,
            "labels_pki": self.target.values,
            "outer_test": tuple(
                (
                    fold.fold_id,
                    tuple(
                        compound.compound_id for compound in fold.validation_compounds
                    ),
                )
                for fold in self.folds.outer_plan.folds
            ),
            "inner_validation": tuple(
                (
                    fold_id,
                    context,
                    tuple(
                        (
                            fold.fold_id,
                            tuple(
                                compound.compound_id
                                for compound in fold.validation_compounds
                            ),
                        )
                        for fold in plan.folds
                    ),
                )
                for fold_id, context, plan in self.folds.inner_plans
            ),
            "view_coordinates": tuple(
                (view.representation_id, view.coordinate_ids) for view in self.views
            ),
            "source_sha256": self.source_sha256,
            "grid_fingerprint": self.grid.fingerprint,
            "runtime": asdict(self.runtime),
            "bootstrap": asdict(self.bootstrap),
            "preprocessing": asdict(self.preprocessing),
        }
        digest.update(
            json.dumps(
                metadata, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode("utf-8")
        )
        return digest.hexdigest()


def _inner_plans(
    cohort: MaterializedCohort,
) -> tuple[tuple[str, int, FoldPlan], ...]:
    """Preserve all four source-recorded inner contexts for each outer fold.

    The frozen ``inner_fold_by_context`` tokens name a context, not a compound,
    so the split is reconstructed from the frozen assignment itself: a compound
    belongs to the inner validation fold named by its token in that context.
    """
    plans: list[tuple[str, int, FoldPlan]] = []
    for outer in cohort.outer_plan.folds:
        training_ids = {compound.compound_id for compound in outer.training_compounds}
        for context in range(4):
            tokens = tuple(
                sorted(
                    {
                        cohort.inner_token(compound.compound_id, context)
                        for compound in outer.training_compounds
                    }
                )
            )
            if len(tokens) != 3:
                raise CohortMaterializationError(
                    f"{outer.fold_id} context {context} requires exactly three inner folds."
                )
            for group in cohort.retention_groups:
                group_tokens = {
                    cohort.inner_token(compound.compound_id, context)
                    for compound in group.compounds
                    if compound.compound_id in training_ids
                }
                if len(group_tokens) > 1:
                    raise CohortMaterializationError(
                        f"component {group.group_id} crosses {outer.fold_id} context {context}."
                    )
            plan = FoldPlan(
                plan_id=f"cdk2_inner_3fold_{outer.fold_id}_ctx{context}",
                folds=tuple(
                    Fold(
                        fold_id=f"{outer.fold_id}_ctx{context}_inner_{token}",
                        training_compounds=tuple(
                            compound
                            for compound in outer.training_compounds
                            if cohort.inner_token(compound.compound_id, context)
                            != token
                        ),
                        validation_compounds=tuple(
                            compound
                            for compound in outer.training_compounds
                            if cohort.inner_token(compound.compound_id, context)
                            == token
                        ),
                    )
                    for token in tokens
                ),
            )
            plans.append((outer.fold_id, context, plan))
    return tuple(plans)


def prepare_evaluation_inputs(
    inputs: FrozenCohortInputs,
    *,
    runtime: RuntimeContract | None = None,
    bootstrap: BootstrapSpec | None = None,
) -> EvaluationPreparation:
    """Materialize the frozen cohort and every signed representation view."""
    from pyedel.evaluation.ligand_representations import (
        LigandRepresentationError,
        materialize_r_l1,
    )

    cohort = materialize_cohort(inputs)
    r_l1_values, r_l1_ids = materialize_r_l1(
        compounds=cohort.compounds,
        smiles=cohort.ligand_smiles,
    )
    from pyedel.evaluation.ligand_descriptors import (
        derive_r_l2,
        descriptor_source_reference,
    )

    r_l2_values, r_l2_ids = derive_r_l2(
        compounds=cohort.compounds,
        smiles=cohort.ligand_smiles,
        source_reference=descriptor_source_reference(inputs.ligand_smiles),
    )

    receptor_states = _receptor_states()
    views: list[RepresentationView] = []
    for view_id in REPRESENTATION_WIDTHS:
        ligand_needed = view_id.startswith("r_l1") or view_id.startswith("r_l2")
        use_r_l1 = view_id.startswith("r_l1")
        views.append(
            build_representation_matrix(
                representation_id=view_id,
                compounds=cohort.compounds,
                receptor_states=receptor_states,
                ligand_values=(r_l1_values if use_r_l1 else r_l2_values)
                if ligand_needed
                else None,
                ligand_coordinate_ids=(r_l1_ids if use_r_l1 else r_l2_ids)
                if ligand_needed
                else None,
                structural_values=cohort.structural_matrix,
                structural_coordinate_ids=cohort.structural_coordinates,
                structural_subset=StructuralSubset.FULL,
            )
        )

    runtime = runtime or RuntimeContract()
    bootstrap = bootstrap or BootstrapSpec(
        resamples=runtime.bootstrap_resamples, seed=runtime.bootstrap_seed
    )
    del LigandRepresentationError
    return EvaluationPreparation(
        cohort=cohort,
        folds=PreparedFoldPlan(
            outer_plan=cohort.outer_plan,
            inner_plans=_inner_plans(cohort),
        ),
        views=tuple(views),
        cells=build_matched_cells(),
        grid=build_candidate_grids(),
        runtime=runtime,
        bootstrap=bootstrap,
        preprocessing=PreprocessingSpec(),
        source_sha256=dict(cohort.source_sha256),
    )


def _receptor_states() -> dict[str, ReceptorStateIdentity]:
    """Return the eight signed receptor identities used for column provenance."""
    from pyedel.data.constructs import (
        ConstructExtent,
        ConstructIdentity,
        ConstructVariantState,
    )
    from pyedel.data.targets import (
        ExternalIdentifier,
        OrganismIdentity,
        TargetIdentity,
    )
    from pyedel.evaluation.cohort import RECEPTOR_IDS
    from pyedel.receptors.states import (
        ModificationState,
        ReceptorStateIdentity,
        StructureChainReference,
        StructureCompleteness,
        StructureReference,
    )

    target = TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(taxonomy_id=9606, scientific_name="Homo sapiens"),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt", value="P24941"
        ),
    )
    states: dict[str, ReceptorStateIdentity] = {}
    for index, receptor_id in enumerate(RECEPTOR_IDS, start=1):
        states[receptor_id] = ReceptorStateIdentity(
            receptor_state_id=f"RSTATE_{index:06d}",
            construct=ConstructIdentity(
                construct_id="CONSTRUCT_000001",
                target=target,
                extent=ConstructExtent.UNKNOWN,
                variant_state=ConstructVariantState.UNKNOWN,
            ),
            structure_reference=StructureReference(
                structure_identifier=ExternalIdentifier(
                    namespace="PDB", value=receptor_id[:4]
                ),
                chains=(
                    StructureChainReference(
                        label_asym_id=receptor_id[-1],
                        auth_asym_id=receptor_id[-1],
                    ),
                ),
            ),
            completeness=StructureCompleteness.UNKNOWN,
            modification_state=ModificationState.UNKNOWN,
        )
    return states
