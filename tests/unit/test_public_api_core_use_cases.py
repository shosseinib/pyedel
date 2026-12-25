"""Public-only witness for Phase 3 exit-gate core scientific use cases."""

from __future__ import annotations

import math

from pyedel.data import (
    CompoundIdentity,
    ConstructExtent,
    ConstructIdentity,
    ConstructVariantState,
    ExternalIdentifier,
    OrganismIdentity,
    TargetIdentity,
)
from pyedel.evaluation import (
    CompoundGrouping,
    EvaluationCell,
    EvaluationInformation,
    EvaluationLearningMode,
    FoldScore,
    GroupingAxis,
    GroupingConstraint,
    MetricDirection,
    MetricSpec,
    build_grouped_fold_plan,
    build_nested_evaluation_plan,
    decompose_fold_scores,
)
from pyedel.features import (
    CompoundFeatureRepresentation,
    FoundationLigandValues,
    FoundationReceptorRecord,
    FoundationReceptorValues,
    build_early_fusion_view,
    build_ligand_only_view,
    project_supplied_foundation_representation,
)
from pyedel.modeling import (
    DecisionTreeRegressorFactory,
    LearnerCandidate,
    RegressionTarget,
    build_oof_predictions,
    fit_super_learner,
    materialize_modeling_matrix,
)
from pyedel.receptors import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def _compounds() -> tuple[CompoundIdentity, ...]:
    return tuple(
        CompoundIdentity(
            compound_id=f"CMPD_{serial:06d}",
            preferred_name=f"gate1-fixture-{serial}",
        )
        for serial in range(1, 7)
    )


def _receptor_state() -> ReceptorStateIdentity:
    target = TargetIdentity(
        target_id="CDK2_P24941_000001",
        canonical_name="CDK2",
        protein_name="Cyclin-dependent kinase 2",
        organism=OrganismIdentity(
            taxonomy_id=9606,
            scientific_name="Homo sapiens",
        ),
        preferred_external_identifier=ExternalIdentifier(
            namespace="UniProt",
            value="P24941",
        ),
    )
    construct = ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=target,
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )
    return ReceptorStateIdentity(
        receptor_state_id="RSTATE_000001",
        construct=construct,
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="fixture_structure",
                value="gate1_receptor_1",
            ),
            chains=(
                StructureChainReference(
                    label_asym_id="A",
                    auth_asym_id="A",
                ),
            ),
        ),
        completeness=StructureCompleteness.UNKNOWN,
        modification_state=ModificationState.UNKNOWN,
    )


def _representations(
    compounds: tuple[CompoundIdentity, ...],
) -> tuple[CompoundFeatureRepresentation, ...]:
    receptor_state = _receptor_state()
    return tuple(
        project_supplied_foundation_representation(
            compound=compound,
            ligand_values=FoundationLigandValues(
                molecular_weight=300.0 + serial,
                alogp=1.0 + serial / 10.0,
                polar_surface_area=50.0 + serial,
                hydrogen_bond_acceptor_count=serial % 4 + 1,
                hydrogen_bond_donor_count=serial % 2,
                rotatable_bond_count=serial % 3 + 1,
                aromatic_ring_count=1,
                heavy_atom_count=20 + serial,
            ),
            receptor_records=(
                FoundationReceptorRecord(
                    receptor_state=receptor_state,
                    values=FoundationReceptorValues(
                        vdw_hbond_desolv_energy=-7.0 - serial / 10.0,
                        electrostatic_energy=-1.0 - serial / 20.0,
                        torsional_free_energy=0.5 + serial / 100.0,
                        final_total_internal_energy=-0.2 - serial / 50.0,
                    ),
                ),
            ),
            source_reference="gate1-public-api-fixture",
        )
        for serial, compound in enumerate(compounds, start=1)
    )


def _groupings(
    compounds: tuple[CompoundIdentity, ...],
) -> tuple[CompoundGrouping, ...]:
    return tuple(
        CompoundGrouping(
            compound=compound,
            constraints=(
                GroupingConstraint(
                    axis=GroupingAxis.CANONICAL_PARENT,
                    group_id=f"fixture_parent_{(index - 1) // 2 + 1}",
                ),
            ),
        )
        for index, compound in enumerate(compounds, start=1)
    )


def _matched_scores(
    test_compounds: tuple[CompoundIdentity, ...],
) -> tuple[FoldScore, ...]:
    metric = MetricSpec(
        metric_id="fixture_rmse",
        direction=MetricDirection.LOWER_IS_BETTER,
        unit="fixture",
        description="Contract-only fixture metric; not scientific evidence.",
    )
    cells = (
        EvaluationCell(
            information=EvaluationInformation.LIGAND_ONLY,
            learning=EvaluationLearningMode.SINGLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_ONLY,
            learning=EvaluationLearningMode.ENSEMBLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            learning=EvaluationLearningMode.SINGLE,
        ),
        EvaluationCell(
            information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
            learning=EvaluationLearningMode.ENSEMBLE,
        ),
    )
    values = (1.00, 0.90, 0.80, 0.65)
    return tuple(
        FoldScore(
            outer_fold_id="fold_01",
            target_id="fixture_affinity",
            metric=metric,
            cell=cell,
            test_compounds=test_compounds,
            value=value,
        )
        for cell, value in zip(cells, values, strict=True)
    )


def test_representation_modeling_and_evaluation_core_use_case_is_public_only() -> None:
    compounds = _compounds()
    representations = _representations(compounds)

    ligand_vectors = tuple(map(build_ligand_only_view, representations))
    structural_vectors = tuple(map(build_early_fusion_view, representations))
    ligand_matrix = materialize_modeling_matrix(ligand_vectors)
    structural_matrix = materialize_modeling_matrix(structural_vectors)

    target = RegressionTarget(
        target_id="fixture_affinity",
        compounds=tuple(reversed(compounds)),
        values=tuple(float(serial) for serial in reversed(range(1, 7))),
        unit="fixture",
        description="Synthetic identity-alignment target for the public API witness.",
    )
    groupings = _groupings(compounds)
    outer_plan = build_grouped_fold_plan(
        groupings,
        n_splits=3,
        seed=17,
        plan_id="gate1_outer",
    )
    inner_plans = tuple(
        build_grouped_fold_plan(
            tuple(
                grouping
                for grouping in groupings
                if grouping.compound in outer_fold.training_compounds
            ),
            n_splits=2,
            seed=17 + index,
            plan_id=f"gate1_inner_{index}",
        )
        for index, outer_fold in enumerate(outer_plan.folds, start=1)
    )
    nested_plan = build_nested_evaluation_plan(
        plan_id="gate1_nested",
        outer_plan=outer_plan,
        inner_plans=inner_plans,
    )

    candidates = (
        LearnerCandidate(
            candidate_id="ligand_tree",
            matrix=ligand_matrix,
            factory=DecisionTreeRegressorFactory(max_depth=2),
        ),
        LearnerCandidate(
            candidate_id="structural_tree",
            matrix=structural_matrix,
            factory=DecisionTreeRegressorFactory(max_depth=2),
        ),
    )
    oof = build_oof_predictions(candidates, target, outer_plan, seed=23)
    super_learner = fit_super_learner(candidates, target, outer_plan, seed=23)
    gains = decompose_fold_scores(
        _matched_scores(outer_plan.folds[0].validation_compounds)
    )

    assert ligand_matrix.values.shape == (6, 8)
    assert structural_matrix.values.shape == (6, 12)
    assert tuple(vector.compound for vector in ligand_vectors) == compounds
    assert tuple(vector.compound for vector in structural_vectors) == compounds
    assert len(nested_plan.folds) == 3
    assert all(
        {
            compound.compound_id
            for inner_fold in nested_fold.inner_plan.folds
            for compound in (
                *inner_fold.training_compounds,
                *inner_fold.validation_compounds,
            )
        }
        == {
            compound.compound_id
            for compound in nested_fold.outer_fold.training_compounds
        }
        for nested_fold in nested_plan.folds
    )
    assert oof.values.shape == (6, 2)
    assert oof.fold_plan_id == outer_plan.plan_id
    assert len(super_learner.weights) == 2
    assert math.isclose(sum(super_learner.weights), 1.0, abs_tol=1e-12)
    assert math.isclose(gains.structural_gain_single, 0.20, abs_tol=1e-12)
    assert math.isclose(gains.ensemble_gain_structure, 0.15, abs_tol=1e-12)
