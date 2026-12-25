"""Prospective execution contract for the matched A/B/C/D evaluation.

Everything here is frozen *before* any model touches CDK2 labels: the candidate
grids, the runtime settings, the bootstrap specification and the four matched
cells. Values are proposals until the owner signs them off; the module records
them so a later fitting run cannot choose them after seeing results.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, replace
from typing import Literal, Protocol, cast

from pyedel.evaluation.contracts import (
    EvaluationCell,
    EvaluationInformation,
    EvaluationLearningMode,
    MetricDirection,
    MetricSpec,
)
from pyedel.modeling.contracts import RegressorFactory
from pyedel.modeling.sklearn_estimators import (
    AdaBoostRegressorFactory,
    BaggingRegressorFactory,
    DecisionTreeRegressorFactory,
    ExtraTreesRegressorFactory,
    GradientBoostingRegressorFactory,
    RandomForestRegressorFactory,
)


__all__ = [
    "BootstrapSpec",
    "CandidateFamily",
    "CandidateGrid",
    "EvaluationCellPlan",
    "FamilyRole",
    "MatchedCells",
    "MAE_METRIC",
    "PreprocessingSpec",
    "RuntimeContract",
    "build_candidate_grids",
    "build_matched_cells",
    "derive_seed",
    "PRIMARY_FAMILY_IDS",
]


#: Primary metric: pooled out-of-fold MAE in curated pKi units.
MAE_METRIC = MetricSpec(
    metric_id="mae_pki",
    direction=MetricDirection.LOWER_IS_BETTER,
    unit="pKi",
    description="Pooled out-of-fold mean absolute error in curated pKi units.",
)

FamilyRole = Literal["primary", "secondary", "exploratory", "conditional"]

#: Algorithm families whose role SPEC 46 fixes.
FAMILY_ROLES: dict[str, FamilyRole] = {
    "decision_tree": "primary",
    "bagging": "primary",
    "adaboost": "secondary",
    "xgboost": "secondary",
    "random_forest": "secondary",
    "extra_trees": "exploratory",
    "gradient_boosting": "exploratory",
    "lightgbm": "conditional",
}
PRIMARY_FAMILY_IDS: tuple[str, ...] = ("decision_tree", "bagging")


class _NJobsFactory(Protocol):
    """Configuration object exposing an explicit ``n_jobs`` field."""

    __dataclass_fields__: dict[str, object]
    n_jobs: int | None


MAX_CANDIDATES_PER_FAMILY = 24


class GridConfigurationError(ValueError):
    """A candidate grid violates the signed execution policy."""


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateFamily:
    """One algorithm family with its bounded candidate list."""

    family_id: str
    role: FamilyRole
    candidates: tuple[RegressorFactory, ...]

    def __post_init__(self) -> None:
        if self.family_id not in FAMILY_ROLES:
            raise GridConfigurationError(f"unknown family {self.family_id!r}.")
        if FAMILY_ROLES[self.family_id] != self.role:
            raise GridConfigurationError(
                f"{self.family_id} must keep the role {FAMILY_ROLES[self.family_id]!r}."
            )
        if not self.candidates:
            raise GridConfigurationError(f"{self.family_id} has no candidates.")
        if len(self.candidates) > MAX_CANDIDATES_PER_FAMILY:
            raise GridConfigurationError(
                f"{self.family_id} exceeds {MAX_CANDIDATES_PER_FAMILY} candidates."
            )
        learner_ids = {candidate.learner_id for candidate in self.candidates}
        if learner_ids != {self.family_id}:
            raise GridConfigurationError(
                f"{self.family_id} candidates must all declare that learner_id."
            )
        signatures = tuple(_signature(candidate) for candidate in self.candidates)
        if len(set(signatures)) != len(signatures):
            raise GridConfigurationError(
                f"{self.family_id} contains duplicate candidate configurations."
            )

    def __len__(self) -> int:
        return len(self.candidates)


def _signature(factory: RegressorFactory) -> str:
    """Return a stable identity string for one candidate configuration."""
    fields = tuple(
        (name, getattr(factory, name))
        for name in sorted(getattr(factory, "__dataclass_fields__", {}))
    )
    return f"{factory.learner_id}|" + "|".join(
        f"{name}={value}" for name, value in fields
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CandidateGrid:
    """The complete ordered family list for one evaluation stage."""

    families: tuple[CandidateFamily, ...]

    def __post_init__(self) -> None:
        identifiers = tuple(family.family_id for family in self.families)
        if len(set(identifiers)) != len(identifiers):
            raise GridConfigurationError("families must not repeat.")
        if identifiers[: len(PRIMARY_FAMILY_IDS)] != PRIMARY_FAMILY_IDS:
            raise GridConfigurationError(
                "the primary families must come first, in signed order."
            )

    @property
    def fingerprint(self) -> str:
        """Return a deterministic digest of the whole ordered grid."""
        payload = "\n".join(
            f"{family.family_id}:{family.role}:"
            + ";".join(_signature(candidate) for candidate in family.candidates)
            for family in self.families
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def family(self, family_id: str) -> CandidateFamily:
        """Return one declared family."""
        for family in self.families:
            if family.family_id == family_id:
                return family
        raise GridConfigurationError(f"family {family_id!r} is not declared.")


def build_candidate_grids() -> CandidateGrid:
    """Build the ordered, bounded candidate grids proposed by SPEC 46.

    Every family gets at most 24 explicit configurations. The order is fixed
    here, increases in model complexity, and never depends on any evaluation
    result.
    """
    decision_tree = CandidateFamily(
        family_id="decision_tree",
        role="primary",
        candidates=tuple(
            DecisionTreeRegressorFactory(max_depth=depth, min_samples_leaf=leaf)
            for depth, leaf in (
                (2, 1),
                (2, 5),
                (4, 1),
                (4, 5),
                (6, 1),
                (6, 5),
                (None, 1),
                (None, 5),
            )
        ),
    )
    bagging = CandidateFamily(
        family_id="bagging",
        role="primary",
        candidates=tuple(
            BaggingRegressorFactory(
                n_estimators=estimators,
                max_samples=samples,
                max_features=features,
                n_jobs=1,
            )
            for estimators, samples, features in (
                (50, 1.0, 1.0),
                (50, 0.8, 1.0),
                (100, 1.0, 1.0),
                (100, 0.8, 1.0),
                (100, 0.8, 0.5),
                (200, 1.0, 1.0),
                (200, 0.8, 0.5),
                (200, 0.6, 0.5),
            )
        ),
    )
    adaboost = CandidateFamily(
        family_id="adaboost",
        role="secondary",
        candidates=tuple(
            AdaBoostRegressorFactory(
                n_estimators=estimators, learning_rate=rate, base_max_depth=depth
            )
            for estimators, rate, depth in (
                (50, 1.0, 2),
                (50, 0.5, 2),
                (100, 0.5, 2),
                (100, 0.1, 2),
                (200, 0.5, 3),
                (100, 0.5, 3),
                (100, 0.1, 3),
                (200, 0.1, 3),
            )
        ),
    )
    random_forest = CandidateFamily(
        family_id="random_forest",
        role="secondary",
        candidates=tuple(
            RandomForestRegressorFactory(
                n_estimators=estimators,
                max_depth=depth,
                min_samples_leaf=leaf,
                n_jobs=1,
            )
            for estimators, depth, leaf in (
                (200, None, 1),
                (200, None, 3),
                (500, None, 1),
                (500, None, 3),
                (500, 8, 1),
                (500, 8, 3),
                (500, 4, 2),
                (500, 16, 2),
            )
        ),
    )
    extra_trees = CandidateFamily(
        family_id="extra_trees",
        role="exploratory",
        candidates=tuple(
            ExtraTreesRegressorFactory(
                n_estimators=estimators,
                max_depth=depth,
                min_samples_leaf=leaf,
                n_jobs=1,
            )
            for estimators, depth, leaf in (
                (200, None, 1),
                (500, None, 1),
                (500, None, 3),
                (500, 8, 1),
            )
        ),
    )
    gradient_boosting = CandidateFamily(
        family_id="gradient_boosting",
        role="exploratory",
        candidates=tuple(
            GradientBoostingRegressorFactory(
                n_estimators=estimators, learning_rate=rate, max_depth=depth
            )
            for estimators, rate, depth in (
                (100, 0.1, 2),
                (100, 0.05, 3),
                (200, 0.05, 3),
                (200, 0.05, 2),
            )
        ),
    )
    families = (
        decision_tree,
        bagging,
        adaboost,
        random_forest,
        extra_trees,
        gradient_boosting,
        _xgboost_family(),
        _lightgbm_family(),
    )
    return CandidateGrid(families=families)


def _xgboost_family() -> CandidateFamily:
    """Declare XGBoost candidates without importing the optional engine."""
    from pyedel.modeling.boosting_estimators import XGBoostRegressorFactory

    return CandidateFamily(
        family_id="xgboost",
        role="secondary",
        candidates=tuple(
            XGBoostRegressorFactory(
                n_estimators=estimators,
                learning_rate=rate,
                max_depth=depth,
                min_child_weight=weight,
                subsample=subsample,
                colsample_bytree=columns,
                reg_lambda=lam,
                n_jobs=1,
            )
            for estimators, rate, depth, weight, subsample, columns, lam in (
                (200, 0.1, 3, 1.0, 1.0, 1.0, 1.0),
                (200, 0.05, 3, 1.0, 0.8, 0.8, 1.0),
                (400, 0.05, 3, 1.0, 0.8, 0.8, 1.0),
                (200, 0.1, 2, 1.0, 1.0, 1.0, 1.0),
                (400, 0.05, 2, 2.0, 0.8, 0.5, 1.0),
                (400, 0.05, 4, 2.0, 0.8, 0.5, 5.0),
            )
        ),
    )


def _lightgbm_family() -> CandidateFamily:
    """Declare LightGBM candidates without importing the optional engine."""
    from pyedel.modeling.boosting_estimators import LightGBMRegressorFactory

    return CandidateFamily(
        family_id="lightgbm",
        role="conditional",
        candidates=tuple(
            LightGBMRegressorFactory(
                n_estimators=estimators,
                learning_rate=rate,
                num_leaves=leaves,
                min_child_samples=min_child,
                subsample=subsample,
                subsample_freq=1 if subsample < 1.0 else 0,
                colsample_bytree=columns,
                reg_lambda=lam,
                n_jobs=1,
            )
            for estimators, rate, leaves, min_child, subsample, columns, lam in (
                (200, 0.1, 4, 5, 1.0, 1.0, 1.0),
                (200, 0.05, 4, 10, 0.8, 0.8, 1.0),
                (400, 0.05, 8, 10, 0.8, 0.8, 1.0),
                (400, 0.05, 15, 20, 0.8, 0.5, 5.0),
            )
        ),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class PreprocessingSpec:
    """Prospective identity preprocessing for the initial tree-based study.

    Every approved input is a finite, already-materialized numeric feature.
    No model is fitted here, and no global statistics are learned. Missing
    inputs cause failure rather than imputation or silent value substitution.
    A future learned transform requires a separate fold-local specification.
    """

    scaling: Literal["none"] = "none"
    imputation: Literal["fail_on_missing"] = "fail_on_missing"
    feature_selection: Literal["none"] = "none"
    dimensionality_reduction: Literal["none"] = "none"
    training_transform: Literal["identity"] = "identity"
    status: Literal["PROPOSED"] = "PROPOSED"


@dataclass(frozen=True, slots=True, kw_only=True)
class RuntimeContract:
    """Prospective reproducibility settings for the first matched run."""

    master_seed: int = 20261118
    estimator_n_jobs: int = 1
    external_workers: int = 6
    bootstrap_resamples: int = 10_000
    bootstrap_seed: int = 20261119
    backend_versions: tuple[tuple[str, str], ...] = ()
    determinism_note: str = (
        "Seeds are derived with SHA-256 over 'master:family:fold:candidate', so they "
        "are stable across processes and independent of Python's randomized hash()."
    )

    def __post_init__(self) -> None:
        for field_name in ("master_seed", "bootstrap_seed"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{field_name} must be a non-negative integer.")
        if self.estimator_n_jobs != 1:
            raise ValueError(
                "the reproducibility contract fixes estimator n_jobs at 1 to avoid "
                "thread-level nondeterminism."
            )
        if self.bootstrap_resamples <= 0:
            raise ValueError("bootstrap_resamples must be positive.")


def derive_seed(master_seed: int, *parts: str | int) -> int:
    """Derive one stable 32-bit seed without relying on ``hash()``."""
    payload = ":".join([str(master_seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(payload.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big")


@dataclass(frozen=True, slots=True, kw_only=True)
class BootstrapSpec:
    """Component-level paired bootstrap proposed for the 95 % intervals."""

    resampling_unit: Literal["leakage_component"] = "leakage_component"
    resamples: int = 10_000
    seed: int = 20261119
    quantiles: tuple[float, float] = (0.025, 0.975)
    paired_across_cells: bool = True
    algorithm: str = (
        "draw 89 components with replacement using one Generator seeded by "
        "bootstrap_seed; reuse the identical draw for every paired cell; recompute "
        "the pooled compound-level MAE of each cell and its contrast per replicate; "
        "report the two-sided percentile interval."
    )

    def __post_init__(self) -> None:
        if self.resamples <= 0:
            raise ValueError("resamples must be positive.")
        if not 0 < self.quantiles[0] < self.quantiles[1] < 1:
            raise ValueError("quantiles must be two increasing probabilities.")
        if not self.paired_across_cells:
            raise ValueError("paired resampling is required by the design.")


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluationCellPlan:
    """One declared factorial cell and the representation it consumes."""

    cell: EvaluationCell
    representation_id: str
    family_ids: tuple[str, ...] = PRIMARY_FAMILY_IDS


@dataclass(frozen=True, slots=True, kw_only=True)
class MatchedCells:
    """The four matched cells sharing one cohort, endpoint and outer split."""

    a: EvaluationCellPlan
    b: EvaluationCellPlan
    c: EvaluationCellPlan
    d: EvaluationCellPlan

    def __post_init__(self) -> None:
        expected = {
            (EvaluationInformation.LIGAND_ONLY, EvaluationLearningMode.SINGLE): self.a,
            (
                EvaluationInformation.LIGAND_ONLY,
                EvaluationLearningMode.ENSEMBLE,
            ): self.b,
            (
                EvaluationInformation.LIGAND_PLUS_STRUCTURE,
                EvaluationLearningMode.SINGLE,
            ): self.c,
            (
                EvaluationInformation.LIGAND_PLUS_STRUCTURE,
                EvaluationLearningMode.ENSEMBLE,
            ): self.d,
        }
        for plan in (self.a, self.b, self.c, self.d):
            key = (plan.cell.information, plan.cell.learning)
            if key not in expected:  # pragma: no cover - construction guarded below
                raise GridConfigurationError(f"unexpected cell {plan.cell!r}.")
        if len({plan.representation_id for plan in (self.a, self.b)}) != 1:
            raise GridConfigurationError("ligand-only cells must share one view.")
        if len({plan.representation_id for plan in (self.c, self.d)}) != 1:
            raise GridConfigurationError("structural cells must share one view.")

    def ordered(self) -> tuple[EvaluationCellPlan, ...]:
        """Return the cells in the canonical A, B, C, D order."""
        return (self.a, self.b, self.c, self.d)


def build_matched_cells(
    *,
    ligand_representation_id: str = "r_l1_structural",
    ligand_only_representation_id: str = "r_l1",
) -> MatchedCells:
    """Return the four signed cells over the declared representation views."""
    if not ligand_only_representation_id.startswith("r_l1"):
        raise GridConfigurationError("R-L1 is the primary ligand-only control.")
    return MatchedCells(
        a=EvaluationCellPlan(
            cell=EvaluationCell(
                information=EvaluationInformation.LIGAND_ONLY,
                learning=EvaluationLearningMode.SINGLE,
            ),
            representation_id=ligand_only_representation_id,
            family_ids=("decision_tree",),
        ),
        b=EvaluationCellPlan(
            cell=EvaluationCell(
                information=EvaluationInformation.LIGAND_ONLY,
                learning=EvaluationLearningMode.ENSEMBLE,
            ),
            representation_id=ligand_only_representation_id,
            family_ids=("bagging",),
        ),
        c=EvaluationCellPlan(
            cell=EvaluationCell(
                information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
                learning=EvaluationLearningMode.SINGLE,
            ),
            representation_id=ligand_representation_id,
            family_ids=("decision_tree",),
        ),
        d=EvaluationCellPlan(
            cell=EvaluationCell(
                information=EvaluationInformation.LIGAND_PLUS_STRUCTURE,
                learning=EvaluationLearningMode.ENSEMBLE,
            ),
            representation_id=ligand_representation_id,
            family_ids=("bagging",),
        ),
    )


def family_with_jobs(family: CandidateFamily, n_jobs: int) -> CandidateFamily:
    """Return the same family with an explicit thread count where supported."""
    rebuilt: list[RegressorFactory] = []
    for candidate in family.candidates:
        rebuilt.append(_with_jobs(candidate, n_jobs))
    return CandidateFamily(
        family_id=family.family_id,
        role=family.role,
        candidates=tuple(rebuilt),
    )


def _with_jobs(candidate: RegressorFactory, n_jobs: int) -> RegressorFactory:
    """Return one candidate with ``n_jobs`` set when the family exposes it.

    Candidate configurations are frozen dataclasses; ``dataclasses.replace`` is
    the only supported way to derive a variant without rebuilding the grid.
    """
    if not hasattr(candidate, "n_jobs"):
        return candidate
    return replace(cast("_NJobsFactory", candidate), n_jobs=n_jobs)  # type: ignore[return-value]
