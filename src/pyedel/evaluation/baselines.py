"""Declared falsification baselines for the Phase 5 target-level comparison.

The registry is documentation that can be validated. It states, for every
baseline, the scientific question it answers, the information it may use, its
fold-local obligations, its comparison partner, its leakage controls and its
readiness. It selects no model family, tunes nothing and reports no performance.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from pyedel.evaluation._validation import is_of_type
from pyedel.evaluation.contracts import (
    EvaluationInformation,
    EvaluationLearningMode,
)


__all__ = [
    "BASELINE_REGISTRY",
    "BaselineFamily",
    "BaselineReadiness",
    "BaselineSpec",
    "blocked_baselines",
    "executable_baselines",
    "validate_registry",
]


_BASELINE_ID_PATTERN = re.compile(r"[a-z][a-z0-9_]*")
_CELL_CODES = frozenset({"A", "B", "C", "D"})


class BaselineFamily(StrEnum):
    """Grouping of falsification controls by the evidence they consume."""

    CHEMICAL_SIMILARITY = "chemical_similarity"
    LIGAND_ONLY = "ligand_only"
    NUISANCE_CONTROL = "nuisance_control"
    DOCKING = "docking"
    RECEPTOR_SINGLE = "receptor_single"
    RECEPTOR_CONSENSUS = "receptor_consensus"
    RECEPTOR_ENSEMBLE = "receptor_ensemble"
    FOUNDATION = "foundation"


class BaselineReadiness(StrEnum):
    """Execution state of one declared baseline."""

    EXECUTABLE = "executable"
    BLOCKED_STRUCTURAL_LEAKAGE = "blocked_structural_leakage"
    BLOCKED_PENDING_DECISION = "blocked_pending_decision"


_UNLEARNED_FAMILIES = frozenset(
    {
        BaselineFamily.CHEMICAL_SIMILARITY,
        BaselineFamily.NUISANCE_CONTROL,
        BaselineFamily.DOCKING,
        BaselineFamily.RECEPTOR_CONSENSUS,
    }
)


def _require_text(field_name: str, value: str) -> str:
    """Validate one required source-faithful text field."""
    if not is_of_type(value, str) or not value or value != value.strip():
        raise ValueError(
            f"{field_name} must be non-empty without surrounding whitespace."
        )
    return value


def _require_texts(field_name: str, values: tuple[str, ...]) -> None:
    """Validate a non-empty tuple of unique required texts."""
    if not is_of_type(values, tuple) or not values:
        raise ValueError(f"{field_name} must be a non-empty tuple.")
    for value in values:
        _require_text(field_name, value)
    if len(set(values)) != len(values):
        raise ValueError(f"{field_name} must not contain duplicates.")


@dataclass(frozen=True, slots=True, kw_only=True)
class BaselineSpec:
    """One declared falsification baseline with its readiness contract."""

    baseline_id: str
    title: str
    family: BaselineFamily
    scientific_question: str
    information: tuple[EvaluationInformation, ...]
    learning: EvaluationLearningMode | None
    inputs: tuple[str, ...]
    training_requirements: str
    fold_local_operations: tuple[str, ...]
    comparison_partner: str
    leakage_controls: tuple[str, ...]
    readiness: BaselineReadiness
    prerequisites: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate declared identity, information use, and readiness coherence."""
        if (
            not is_of_type(self.baseline_id, str)
            or _BASELINE_ID_PATTERN.fullmatch(self.baseline_id) is None
        ):
            raise ValueError(
                "baseline_id must use lowercase letters, digits, and "
                "underscores and must start with a letter."
            )
        _require_text("title", self.title)
        if not is_of_type(self.family, BaselineFamily):
            raise ValueError("family must be a BaselineFamily.")
        _require_text("scientific_question", self.scientific_question)
        _require_text("training_requirements", self.training_requirements)
        _require_text("comparison_partner", self.comparison_partner)
        _require_texts("inputs", self.inputs)
        _require_texts("fold_local_operations", self.fold_local_operations)
        _require_texts("leakage_controls", self.leakage_controls)

        if not is_of_type(self.information, tuple) or not self.information:
            raise ValueError("information must be a non-empty tuple.")
        if not all(
            map(
                lambda item: is_of_type(item, EvaluationInformation),
                self.information,
            )
        ):
            raise ValueError("Every information item must be an EvaluationInformation.")
        if len(set(self.information)) != len(self.information):
            raise ValueError("information must not contain duplicates.")

        if self.learning is not None and not is_of_type(
            self.learning, EvaluationLearningMode
        ):
            raise ValueError("learning must be an EvaluationLearningMode or None.")
        if self.family in _UNLEARNED_FAMILIES and self.learning is not None:
            raise ValueError(
                f"{self.baseline_id}: a {self.family.value} baseline is not a "
                "learned procedure and must not declare a learning mode."
            )
        if self.family not in _UNLEARNED_FAMILIES and self.learning is None:
            raise ValueError(
                f"{self.baseline_id}: a {self.family.value} baseline must "
                "declare its learning mode."
            )

        uses_structure = EvaluationInformation.LIGAND_PLUS_STRUCTURE in self.information
        if not is_of_type(self.readiness, BaselineReadiness):
            raise ValueError("readiness must be a BaselineReadiness.")
        if self.readiness is BaselineReadiness.EXECUTABLE and uses_structure:
            raise ValueError(
                f"{self.baseline_id}: a baseline that consumes structural "
                "evidence cannot be executable while structural leakage is "
                "uncertified."
            )
        if not uses_structure and self.readiness is (
            BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE
        ):
            raise ValueError(
                f"{self.baseline_id}: a ligand-only baseline cannot be blocked "
                "by structural leakage."
            )

        if not is_of_type(self.prerequisites, tuple):
            raise ValueError("prerequisites must be a tuple.")
        if self.readiness is not BaselineReadiness.EXECUTABLE and (
            not self.prerequisites
        ):
            raise ValueError(
                f"{self.baseline_id}: a blocked baseline must state its "
                "missing prerequisite."
            )
        if self.prerequisites:
            _require_texts("prerequisites", self.prerequisites)

    @property
    def uses_structural_evidence(self) -> bool:
        """Return whether the baseline consumes receptor-dependent evidence."""
        return EvaluationInformation.LIGAND_PLUS_STRUCTURE in self.information

    def record(self) -> dict[str, object]:
        """Return a deterministic, serialization-ready record."""
        return {
            "baseline_id": self.baseline_id,
            "title": self.title,
            "family": self.family.value,
            "scientific_question": self.scientific_question,
            "information": [item.value for item in self.information],
            "learning": None if self.learning is None else self.learning.value,
            "inputs": list(self.inputs),
            "training_requirements": self.training_requirements,
            "fold_local_operations": list(self.fold_local_operations),
            "comparison_partner": self.comparison_partner,
            "leakage_controls": list(self.leakage_controls),
            "readiness": self.readiness.value,
            "prerequisites": list(self.prerequisites),
        }


_LIGAND_ONLY: tuple[EvaluationInformation, ...] = (EvaluationInformation.LIGAND_ONLY,)
_STRUCTURE: tuple[EvaluationInformation, ...] = (
    EvaluationInformation.LIGAND_PLUS_STRUCTURE,
)

_COMPONENT_CONTROL = (
    "outer and inner test groups are excluded from every receptor and feature decision"
)
_RECEPTOR_LEAKAGE = (
    "no receptor conformation derived from a test-fold ligand or its grouping "
    "component may contribute to a test prediction"
)
_SAME_OUTER_SPLIT = "one shared outer partition across all four cells"
_T8_PREREQUISITE = (
    "receptor-to-co-crystal-ligand linkage must be established and enforced "
    "per fold, so that no receptor derived from a test-fold ligand or its "
    "grouping component contributes to a test prediction (T8)"
)

BASELINE_REGISTRY: tuple[BaselineSpec, ...] = (
    BaselineSpec(
        baseline_id="chemical_similarity_knn",
        title="Chemical-similarity nearest-neighbour regression",
        family=BaselineFamily.CHEMICAL_SIMILARITY,
        scientific_question=(
            "Can a simple ligand-similarity model already explain the "
            "observed potency, leaving no room for structural gain?"
        ),
        information=_LIGAND_ONLY,
        learning=None,
        inputs=(
            "ligand identity and molecular representation",
            "training-fold pKi labels",
        ),
        training_requirements=(
            "No fitted parameters beyond the training neighbourhood; the "
            "similarity measure and neighbour count are fixed before scoring."
        ),
        fold_local_operations=(
            "neighbour search restricted to the outer-training fold",
            "similarity metric and neighbour count frozen before any result",
        ),
        comparison_partner="A",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            "grouping components are indivisible, so a neighbour cannot be a "
            "sibling inside the same test component",
        ),
        readiness=BaselineReadiness.EXECUTABLE,
    ),
    BaselineSpec(
        baseline_id="ligand_only_single_learner",
        title="Ligand-only single learner",
        family=BaselineFamily.LIGAND_ONLY,
        scientific_question=(
            "What potency is predictable from ligand chemistry alone with one "
            "learner, and is that the reference for Structural Gain?"
        ),
        information=_LIGAND_ONLY,
        learning=EvaluationLearningMode.SINGLE,
        inputs=("ligand representation", "training-fold pKi labels"),
        training_requirements=(
            "One fitted regressor per outer fold; family and hyperparameters "
            "selected only inside that fold's inner validation folds."
        ),
        fold_local_operations=(
            "feature selection and normalisation",
            "hyperparameter selection",
            "final refit on the outer-training fold",
        ),
        comparison_partner="C",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _COMPONENT_CONTROL,
            "no fitted transform sees outer-test compounds",
        ),
        readiness=BaselineReadiness.EXECUTABLE,
    ),
    BaselineSpec(
        baseline_id="ligand_only_ensemble_learning",
        title="Ligand-only Ensemble Learning",
        family=BaselineFamily.LIGAND_ONLY,
        scientific_question=(
            "Does Ensemble Learning on ligand chemistry alone change the "
            "predictable signal, so that Ensemble-Learning Gain can be "
            "separated from structural gain?"
        ),
        information=_LIGAND_ONLY,
        learning=EvaluationLearningMode.ENSEMBLE,
        inputs=(
            "ligand representation",
            "training-fold pKi labels",
            "candidate base learners",
        ),
        training_requirements=(
            "Base learners and meta-learner fitted inside the outer-training "
            "fold only; stacking weights from inner validation folds."
        ),
        fold_local_operations=(
            "base-learner and meta-learner fitting",
            "ensemble weighting and calibration",
            "final refit on the outer-training fold",
        ),
        comparison_partner="D",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _COMPONENT_CONTROL,
            "no meta-feature may be built from outer-test labels",
        ),
        readiness=BaselineReadiness.EXECUTABLE,
    ),
    BaselineSpec(
        baseline_id="target_mean_control",
        title="Target-mean intercept control",
        family=BaselineFamily.NUISANCE_CONTROL,
        scientific_question=(
            "Does any learner beat the training-fold mean potency, so that a "
            "reported gain is not just shrinkage toward the cohort mean?"
        ),
        information=_LIGAND_ONLY,
        learning=None,
        inputs=("training-fold pKi labels",),
        training_requirements=(
            "Prediction is the arithmetic mean of the outer-training labels."
        ),
        fold_local_operations=("training-fold mean recomputed per fold",),
        comparison_partner="A",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            "the mean never includes outer-test labels",
        ),
        readiness=BaselineReadiness.EXECUTABLE,
    ),
    BaselineSpec(
        baseline_id="source_nuisance_control",
        title="Assay/source nuisance control",
        family=BaselineFamily.NUISANCE_CONTROL,
        scientific_question=(
            "Could apparent predictive value be explained by source or assay "
            "artefact rather than chemistry or structure?"
        ),
        information=_LIGAND_ONLY,
        learning=None,
        inputs=("source record provenance", "training-fold pKi labels"),
        training_requirements=(
            "Requires at least two independent source series with adequate "
            "per-series sample size."
        ),
        fold_local_operations=("source-effect estimation inside the fold",),
        comparison_partner="A",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            "source identity is never used as a test-fold feature",
        ),
        readiness=BaselineReadiness.BLOCKED_PENDING_DECISION,
        prerequisites=(
            "the admitted cohort currently carries one ChEMBL assay and one "
            "primary source series, so a source-effect factor cannot be "
            "estimated; a second admitted source series or an explicit owner "
            "waiver is required",
        ),
    ),
    BaselineSpec(
        baseline_id="docking_only_score",
        title="Docking-only score comparator",
        family=BaselineFamily.DOCKING,
        scientific_question=(
            "Does a learned structural model beat the raw docking score, so "
            "that any gain is not merely docking energy?"
        ),
        information=_STRUCTURE,
        learning=None,
        inputs=("prepared receptor ensemble", "ligand poses", "docking scores"),
        training_requirements=(
            "No fitted mapping: the selected docking score is used directly."
        ),
        fold_local_operations=(
            "receptor selection inside the outer-training fold",
            "pose selection rule frozen before scoring",
        ),
        comparison_partner="C",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            _COMPONENT_CONTROL,
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(
            _T8_PREREQUISITE,
            "receptor preparation policy and docking protocol are not yet authorized",
        ),
    ),
    BaselineSpec(
        baseline_id="simple_structure_score",
        title="Simple structural score comparator",
        family=BaselineFamily.DOCKING,
        scientific_question=(
            "Does a complex model beat a trivial structural descriptor such "
            "as contact count or buried fraction?"
        ),
        information=_STRUCTURE,
        learning=None,
        inputs=("receptor-ligand contact geometry",),
        training_requirements=(
            "No fitted parameters; the descriptor and its direction are fixed "
            "before scoring."
        ),
        fold_local_operations=("receptor selection inside the outer fold",),
        comparison_partner="C",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            _COMPONENT_CONTROL,
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(_T8_PREREQUISITE,),
    ),
    BaselineSpec(
        baseline_id="fixed_single_receptor",
        title="Prefixed single-receptor comparator",
        family=BaselineFamily.RECEPTOR_SINGLE,
        scientific_question=(
            "Does the ensemble add value over one representative receptor "
            "structure chosen before any result is known?"
        ),
        information=_STRUCTURE,
        learning=EvaluationLearningMode.SINGLE,
        inputs=("one prefixed receptor structure", "training-fold pKi labels"),
        training_requirements=(
            "One learner fitted on features from the prefixed receptor only."
        ),
        fold_local_operations=(
            "feature construction from the fixed receptor",
            "hyperparameter selection inside inner folds",
        ),
        comparison_partner="C",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            _COMPONENT_CONTROL,
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(
            _T8_PREREQUISITE,
            "the representative receptor must be designated prospectively",
        ),
    ),
    BaselineSpec(
        baseline_id="best_single_receptor_fold_local",
        title="Best single receptor selected inside training folds",
        family=BaselineFamily.RECEPTOR_SINGLE,
        scientific_question=(
            "Is the ensemble better than the best receptor that could be "
            "selected honestly from training evidence alone?"
        ),
        information=_STRUCTURE,
        learning=EvaluationLearningMode.SINGLE,
        inputs=("receptor-specific features", "training-fold pKi labels"),
        training_requirements=(
            "Per-fold receptor ranking and refit using inner validation folds "
            "only; a receptor selected on test evidence invalidates the "
            "comparator."
        ),
        fold_local_operations=(
            "receptor ranking",
            "refit for the selected receptor",
            "hyperparameter selection",
        ),
        comparison_partner="D",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            "receptor ranking cannot see outer-test labels",
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(_T8_PREREQUISITE,),
    ),
    BaselineSpec(
        baseline_id="mean_consensus",
        title="Fixed mean consensus across receptors",
        family=BaselineFamily.RECEPTOR_CONSENSUS,
        scientific_question=(
            "Does learned receptor weighting beat an unweighted mean over the "
            "receptor ensemble?"
        ),
        information=_STRUCTURE,
        learning=None,
        inputs=("receptor-specific scores",),
        training_requirements="No fitted weights; the mean is fixed.",
        fold_local_operations=("receptor pool determined inside the fold",),
        comparison_partner="D",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            _COMPONENT_CONTROL,
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(_T8_PREREQUISITE,),
    ),
    BaselineSpec(
        baseline_id="minimum_consensus",
        title="Fixed minimum consensus across receptors",
        family=BaselineFamily.RECEPTOR_CONSENSUS,
        scientific_question=(
            "Does learned receptor weighting beat the pessimistic minimum "
            "rule, which favours the strongest predicted binding?"
        ),
        information=_STRUCTURE,
        learning=None,
        inputs=("receptor-specific scores",),
        training_requirements="No fitted weights; the minimum is fixed.",
        fold_local_operations=("receptor pool determined inside the fold",),
        comparison_partner="D",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            _COMPONENT_CONTROL,
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(_T8_PREREQUISITE,),
    ),
    BaselineSpec(
        baseline_id="rank_consensus",
        title="Fixed rank consensus across receptors",
        family=BaselineFamily.RECEPTOR_CONSENSUS,
        scientific_question=(
            "Does learned receptor weighting beat a fixed rank-averaging "
            "consensus that ignores score scale?"
        ),
        information=_STRUCTURE,
        learning=None,
        inputs=("receptor-specific rank orderings",),
        training_requirements="No fitted weights; the rank rule is fixed.",
        fold_local_operations=("receptor pool determined inside the fold",),
        comparison_partner="D",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            _COMPONENT_CONTROL,
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(_T8_PREREQUISITE,),
    ),
    BaselineSpec(
        baseline_id="foundation_compatible_comparator",
        title="Foundation-model-compatible comparator",
        family=BaselineFamily.FOUNDATION,
        scientific_question=(
            "Does the PyEDEL procedure add value over a reproducible "
            "foundation-model representation used as an external comparator?"
        ),
        information=_LIGAND_ONLY,
        learning=EvaluationLearningMode.SINGLE,
        inputs=("foundation-model representation", "training-fold pKi labels"),
        training_requirements=(
            "Foundation weights are frozen; only a fold-local head is fitted."
        ),
        fold_local_operations=(
            "head fitting and hyperparameter selection",
            "representation extraction done once and independently of labels",
        ),
        comparison_partner="B",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            "the foundation model is frozen and must not have been trained on "
            "these labels",
        ),
        readiness=BaselineReadiness.BLOCKED_PENDING_DECISION,
        prerequisites=(
            "a reproducible, license-compatible foundation representation must "
            "be selected and its training data audited for overlap with this "
            "cohort",
        ),
    ),
    BaselineSpec(
        baseline_id="full_receptor_ensemble",
        title="Full receptor-ensemble comparator",
        family=BaselineFamily.RECEPTOR_ENSEMBLE,
        scientific_question=(
            "What does the full receptor ensemble achieve, as the reference "
            "for receptor reduction and conditional selection later?"
        ),
        information=_STRUCTURE,
        learning=EvaluationLearningMode.ENSEMBLE,
        inputs=(
            "full receptor ensemble features",
            "training-fold pKi labels",
        ),
        training_requirements=(
            "Receptor-specific learners and their combination fitted inside "
            "the outer-training fold only."
        ),
        fold_local_operations=(
            "receptor pool and receptor-specific learners",
            "ensemble weighting, calibration and refit",
        ),
        comparison_partner="D",
        leakage_controls=(
            _SAME_OUTER_SPLIT,
            _RECEPTOR_LEAKAGE,
            _COMPONENT_CONTROL,
            "no receptor reduction or conditioning is applied here",
        ),
        readiness=BaselineReadiness.BLOCKED_STRUCTURAL_LEAKAGE,
        prerequisites=(
            _T8_PREREQUISITE,
            "receptor preparation and docking are not yet authorized",
        ),
    ),
)


def validate_registry(
    registry: tuple[BaselineSpec, ...],
) -> None:
    """Validate registry identity, coverage, and comparison wiring."""
    if not is_of_type(registry, tuple) or not registry:
        raise ValueError("registry must be a non-empty tuple.")
    if not all(map(lambda spec: is_of_type(spec, BaselineSpec), registry)):
        raise ValueError("Every registry item must be a BaselineSpec.")

    identifiers = tuple(map(lambda spec: spec.baseline_id, registry))
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("registry must not contain duplicate baseline_id values.")

    known = set(identifiers) | _CELL_CODES
    for spec in registry:
        if spec.comparison_partner not in known:
            raise ValueError(
                f"{spec.baseline_id}: comparison_partner "
                f"{spec.comparison_partner!r} is neither a declared baseline "
                "nor an evaluation cell code."
            )

    if not any(
        spec.readiness is BaselineReadiness.EXECUTABLE
        and not spec.uses_structural_evidence
        for spec in registry
    ):
        raise ValueError(
            "registry must contain at least one executable ligand-only baseline."
        )
    if not any(spec.uses_structural_evidence for spec in registry):
        raise ValueError("registry must declare at least one structural baseline.")

    required_families = set(BaselineFamily)
    missing = required_families - {spec.family for spec in registry}
    if missing:
        raise ValueError(
            "registry must cover every baseline family; missing "
            f"{sorted(family.value for family in missing)}."
        )


def executable_baselines(
    registry: tuple[BaselineSpec, ...],
) -> tuple[BaselineSpec, ...]:
    """Return the baselines that may run under current certified controls."""
    validate_registry(registry)
    return tuple(
        spec for spec in registry if spec.readiness is BaselineReadiness.EXECUTABLE
    )


def blocked_baselines(
    registry: tuple[BaselineSpec, ...],
) -> tuple[BaselineSpec, ...]:
    """Return the baselines that must not run yet, with their prerequisites."""
    validate_registry(registry)
    return tuple(
        spec for spec in registry if spec.readiness is not BaselineReadiness.EXECUTABLE
    )
