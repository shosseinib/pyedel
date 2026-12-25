"""Successful docking-result semantic contracts."""

import math
import re
from dataclasses import dataclass, field
from enum import StrEnum

from pyedel.data.compounds import CompoundIdentity
from pyedel.docking._validation import has_runtime_type
from pyedel.docking.poses import PoseIdentity
from pyedel.receptors.states import ReceptorStateIdentity


__all__ = [
    "DockingPoseResult",
    "DockingResultIdentity",
    "DockingScore",
    "DockingScoreTerm",
    "PoseMetric",
    "PoseMetricTerm",
    "ScoreDirection",
]


_DOCKING_RESULT_ID_PATTERN = re.compile(r"DRESULT_[0-9]{6}")


class ScoreDirection(StrEnum):
    """Optimization direction associated with a docking score term."""

    LOWER_IS_BETTER = "lower_is_better"
    HIGHER_IS_BETTER = "higher_is_better"
    UNKNOWN = "unknown"


def _clean_text(field_name: str, value: str) -> None:
    """Validate required source-faithful text."""
    if not has_runtime_type(value, str):
        raise ValueError(f"{field_name} must be a string.")

    if not value:
        raise ValueError(f"{field_name} must not be empty.")

    if value != value.strip():
        raise ValueError(f"{field_name} must not contain surrounding whitespace.")


def _optional_clean_text(
    field_name: str,
    value: str | None,
) -> None:
    """Validate optional source-faithful text."""
    if value is not None:
        _clean_text(field_name, value)


def _positive_integer(field_name: str, value: int) -> None:
    """Validate a positive integer."""
    if isinstance(value, bool) or not has_runtime_type(value, int) or value <= 0:
        raise ValueError(f"{field_name} must be a positive integer.")


def _finite_number(field_name: str, value: float) -> None:
    """Validate a finite real-valued quantity."""
    if isinstance(value, bool) or not has_runtime_type(
        value,
        (int, float),
    ):
        raise ValueError(f"{field_name} must be a finite real number.")

    if not math.isfinite(float(value)):
        raise ValueError(f"{field_name} must be a finite real number.")


def _validate_result_id(result_id: str) -> None:
    """Validate the stable internal docking-result identifier."""
    _clean_text("result_id", result_id)

    if _DOCKING_RESULT_ID_PATTERN.fullmatch(result_id) is None:
        raise ValueError("result_id must use the form DRESULT_<six_digit_serial>.")

    if result_id.endswith("_000000"):
        raise ValueError("result_id serial must be between 000001 and 999999.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingScoreTerm:
    """Source-faithful semantics of one docking score term."""

    name: str
    unit: str | None = None
    direction: ScoreDirection = ScoreDirection.UNKNOWN

    def __post_init__(self) -> None:
        """Validate score-term label, unit, and optimization direction."""
        _clean_text("name", self.name)
        _optional_clean_text("unit", self.unit)

        if not has_runtime_type(
            self.direction,
            ScoreDirection,
        ):
            raise ValueError("direction must be a ScoreDirection.")


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingScore:
    """One numeric value for a declared docking score term."""

    term: DockingScoreTerm
    value: float

    def __post_init__(self) -> None:
        """Validate score semantics and numeric value."""
        if not has_runtime_type(
            self.term,
            DockingScoreTerm,
        ):
            raise ValueError("term must be a DockingScoreTerm.")

        _finite_number("value", self.value)


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseMetricTerm:
    """Source-faithful semantics of one pose-associated numeric metric."""

    name: str
    unit: str | None = None

    def __post_init__(self) -> None:
        """Validate metric-term label and optional unit."""
        _clean_text("name", self.name)
        _optional_clean_text("unit", self.unit)


@dataclass(frozen=True, slots=True, kw_only=True)
class PoseMetric:
    """One numeric value for a declared pose metric term."""

    term: PoseMetricTerm
    value: float

    def __post_init__(self) -> None:
        """Validate pose-metric semantics and numeric value."""
        if not has_runtime_type(self.term, PoseMetricTerm):
            raise ValueError("term must be a PoseMetricTerm.")

        _finite_number("value", self.value)


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingPoseResult:
    """Result metadata attached to one pre-existing pose hypothesis."""

    pose: PoseIdentity
    scores: tuple[DockingScore, ...] = ()
    metrics: tuple[PoseMetric, ...] = ()
    rank: int | None = None

    def __post_init__(self) -> None:
        """Validate pose-result membership, scores, and reported rank."""
        if not has_runtime_type(
            self.pose,
            PoseIdentity,
        ):
            raise ValueError("pose must be a PoseIdentity.")

        if not has_runtime_type(self.scores, tuple):
            raise ValueError("scores must be a tuple.")

        if not all(
            map(
                lambda score: has_runtime_type(
                    score,
                    DockingScore,
                ),
                self.scores,
            )
        ):
            raise ValueError("Every scores item must be a DockingScore.")

        score_names = tuple(
            map(
                lambda score: score.term.name.casefold(),
                self.scores,
            )
        )

        if len(set(score_names)) != len(score_names):
            raise ValueError(
                "A pose result must not contain duplicate score-term names."
            )

        if not has_runtime_type(self.metrics, tuple):
            raise ValueError("metrics must be a tuple.")

        if not all(
            map(
                lambda metric: has_runtime_type(
                    metric,
                    PoseMetric,
                ),
                self.metrics,
            )
        ):
            raise ValueError("Every metrics item must be a PoseMetric.")

        metric_names = tuple(
            map(
                lambda metric: metric.term.name.casefold(),
                self.metrics,
            )
        )

        if len(set(metric_names)) != len(metric_names):
            raise ValueError(
                "A pose result must not contain duplicate metric-term names."
            )

        if self.rank is not None:
            _positive_integer("rank", self.rank)


@dataclass(frozen=True, slots=True, kw_only=True)
class DockingResultIdentity:
    """Stable identity of one successful docking output."""

    result_id: str
    compound: CompoundIdentity = field(compare=False)
    receptor_state: ReceptorStateIdentity = field(compare=False)
    pose_results: tuple[DockingPoseResult, ...] = field(
        compare=False,
    )

    def __post_init__(self) -> None:
        """Validate successful docking-result context and invariants."""
        _validate_result_id(self.result_id)

        if not has_runtime_type(
            self.compound,
            CompoundIdentity,
        ):
            raise ValueError("compound must be a CompoundIdentity.")

        if not has_runtime_type(
            self.receptor_state,
            ReceptorStateIdentity,
        ):
            raise ValueError("receptor_state must be a ReceptorStateIdentity.")

        if not has_runtime_type(self.pose_results, tuple):
            raise ValueError("pose_results must be a tuple.")

        if not self.pose_results:
            raise ValueError(
                "A successful docking result must contain at least one pose result."
            )

        if not all(
            map(
                lambda pose_result: has_runtime_type(
                    pose_result,
                    DockingPoseResult,
                ),
                self.pose_results,
            )
        ):
            raise ValueError("Every pose_results item must be a DockingPoseResult.")

        pose_ids = tuple(
            map(
                lambda pose_result: pose_result.pose.pose_id,
                self.pose_results,
            )
        )

        if len(set(pose_ids)) != len(pose_ids):
            raise ValueError("pose_results must not contain duplicate poses.")

        if not all(
            map(
                lambda pose_result: pose_result.pose.compound == self.compound,
                self.pose_results,
            )
        ):
            raise ValueError("Every pose must reference the result compound.")

        if not all(
            map(
                lambda pose_result: (
                    pose_result.pose.receptor_state == self.receptor_state
                ),
                self.pose_results,
            )
        ):
            raise ValueError("Every pose must reference the result receptor_state.")

        semantics_by_name: dict[
            str,
            tuple[str | None, ScoreDirection],
        ] = {}

        for pose_result in self.pose_results:
            for score in pose_result.scores:
                key = score.term.name.casefold()
                semantics = (
                    score.term.unit,
                    score.term.direction,
                )
                previous = semantics_by_name.get(key)

                if previous is None:
                    semantics_by_name[key] = semantics
                    continue

                if previous != semantics:
                    raise ValueError(
                        "A score-term name must have consistent "
                        "unit and direction across one docking result."
                    )

        metric_units_by_name: dict[str, str | None] = {}

        for pose_result in self.pose_results:
            for metric in pose_result.metrics:
                key = metric.term.name.casefold()
                unit = metric.term.unit
                previous = metric_units_by_name.get(key)

                if key not in metric_units_by_name:
                    metric_units_by_name[key] = unit
                    continue

                if previous != unit:
                    raise ValueError(
                        "A metric-term name must have a consistent "
                        "unit across one docking result."
                    )
