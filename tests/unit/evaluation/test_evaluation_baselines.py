"""Unit tests for the declared falsification-baseline registry."""

import pytest

from pyedel.evaluation.baselines import (
    BASELINE_REGISTRY,
    BaselineFamily,
    BaselineReadiness,
    BaselineSpec,
    blocked_baselines,
    executable_baselines,
    validate_registry,
)
from pyedel.evaluation.contracts import (
    EvaluationInformation,
    EvaluationLearningMode,
)


MANDATORY_BASELINE_IDS = (
    "chemical_similarity_knn",
    "ligand_only_single_learner",
    "ligand_only_ensemble_learning",
    "target_mean_control",
    "source_nuisance_control",
    "docking_only_score",
    "simple_structure_score",
    "fixed_single_receptor",
    "best_single_receptor_fold_local",
    "mean_consensus",
    "minimum_consensus",
    "rank_consensus",
    "foundation_compatible_comparator",
    "full_receptor_ensemble",
)


def _spec(**overrides: object) -> BaselineSpec:
    """Return one valid ligand-only baseline specification."""
    base: dict[str, object] = {
        "baseline_id": "probe_baseline",
        "title": "Probe baseline",
        "family": BaselineFamily.LIGAND_ONLY,
        "scientific_question": "Does the probe work?",
        "information": (EvaluationInformation.LIGAND_ONLY,),
        "learning": EvaluationLearningMode.SINGLE,
        "inputs": ("ligand representation",),
        "training_requirements": "Fit one regressor per fold.",
        "fold_local_operations": ("feature selection",),
        "comparison_partner": "A",
        "leakage_controls": ("one shared outer split",),
        "readiness": BaselineReadiness.EXECUTABLE,
    }
    base.update(overrides)
    return BaselineSpec(**base)  # type: ignore[arg-type]


def test_registry_covers_every_mandatory_baseline() -> None:
    """The declared set must contain every required comparator."""
    declared = tuple(spec.baseline_id for spec in BASELINE_REGISTRY)

    for baseline_id in MANDATORY_BASELINE_IDS:
        assert baseline_id in declared


def test_registry_passes_validation() -> None:
    """The shipped registry must satisfy its own contract."""
    validate_registry(BASELINE_REGISTRY)


def test_registry_declares_every_family() -> None:
    """No falsification family may be silently absent."""
    families = {spec.family for spec in BASELINE_REGISTRY}

    assert families == set(BaselineFamily)


def test_ligand_only_baselines_are_executable() -> None:
    """Baselines that need no receptor evidence must be runnable now."""
    executable = {spec.baseline_id for spec in executable_baselines(BASELINE_REGISTRY)}

    assert {
        "chemical_similarity_knn",
        "ligand_only_single_learner",
        "ligand_only_ensemble_learning",
        "target_mean_control",
    } <= executable


def test_structural_baselines_stay_blocked_with_prerequisites() -> None:
    """Every structural baseline must stay blocked and name its prerequisite."""
    for spec in blocked_baselines(BASELINE_REGISTRY):
        assert spec.prerequisites
        if spec.uses_structural_evidence:
            assert spec.readiness is BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE


def test_structural_baseline_cannot_be_executable() -> None:
    """An executable structural baseline would bypass the leakage certificate."""
    with pytest.raises(ValueError, match="cannot be executable"):
        _spec(
            information=(EvaluationInformation.LIGAND_PLUS_STRUCTURE,),
            readiness=BaselineReadiness.EXECUTABLE,
        )


def test_ligand_only_baseline_cannot_be_structural_blocked() -> None:
    """A ligand-only control has no structural dependency to be blocked by."""
    with pytest.raises(ValueError, match="ligand-only baseline cannot be blocked"):
        _spec(
            readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
            prerequisites=("something",),
        )


def test_blocked_baseline_must_state_prerequisite() -> None:
    """A blocked baseline without a prerequisite is not actionable."""
    with pytest.raises(ValueError, match="must state its missing prerequisite"):
        _spec(readiness=BaselineReadiness.BLOCKED_PENDING_DECISION)


def test_unlearned_family_rejects_a_learning_mode() -> None:
    """Similarity, nuisance, docking and consensus rules are not learners."""
    with pytest.raises(ValueError, match="not a learned procedure"):
        _spec(
            family=BaselineFamily.CHEMICAL_SIMILARITY,
            learning=EvaluationLearningMode.SINGLE,
        )


def test_dangling_comparison_partner_is_rejected() -> None:
    """A partner must be a declared baseline or an evaluation cell code."""
    with pytest.raises(ValueError, match="comparison_partner"):
        validate_registry((_spec(comparison_partner="not_a_partner"),))


def test_duplicate_baseline_ids_are_rejected() -> None:
    """Registry identity must be unique."""
    with pytest.raises(ValueError, match="duplicate baseline_id"):
        validate_registry((_spec(), _spec()))


def test_registry_requires_an_executable_ligand_only_baseline() -> None:
    """A registry of only blocked baselines is not executable evidence."""
    with pytest.raises(ValueError, match="at least one executable"):
        validate_registry(
            (
                _spec(
                    family=BaselineFamily.RECEPTOR_SINGLE,
                    information=(EvaluationInformation.LIGAND_PLUS_STRUCTURE,),
                    readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
                    prerequisites=("receptor linkage",),
                ),
            )
        )


def test_registry_records_are_serializable() -> None:
    """Every baseline must expose a deterministic record."""
    record = BASELINE_REGISTRY[0].record()

    assert record["baseline_id"] == "chemical_similarity_knn"
    assert record["readiness"] == "executable"
    assert record["information"] == ["ligand_only"]
    assert record["learning"] is None
