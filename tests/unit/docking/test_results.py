"""Unit tests for successful docking-result semantic contracts."""

from dataclasses import FrozenInstanceError, fields
from typing import cast

import pytest

from pyedel.data.compounds import CompoundIdentity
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
from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
    PoseIdentity,
)
from pyedel.docking.results import (
    DockingPoseResult,
    DockingResultIdentity,
    DockingScore,
    DockingScoreTerm,
    PoseMetric,
    PoseMetricTerm,
    ScoreDirection,
)
from pyedel.receptors.states import (
    ModificationState,
    ReceptorStateIdentity,
    StructureChainReference,
    StructureCompleteness,
    StructureReference,
)


def _target() -> TargetIdentity:
    return TargetIdentity(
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


def _compound(
    *,
    compound_id: str = "CMPD_000001",
) -> CompoundIdentity:
    return CompoundIdentity(
        compound_id=compound_id,
        preferred_name="example ligand",
    )


def _construct() -> ConstructIdentity:
    return ConstructIdentity(
        construct_id="CONSTRUCT_000001",
        target=_target(),
        extent=ConstructExtent.FULL_LENGTH,
        variant_state=ConstructVariantState.WILD_TYPE,
    )


def _receptor_state(
    *,
    receptor_state_id: str = "RSTATE_000001",
) -> ReceptorStateIdentity:
    return ReceptorStateIdentity(
        receptor_state_id=receptor_state_id,
        construct=_construct(),
        structure_reference=StructureReference(
            structure_identifier=ExternalIdentifier(
                namespace="PDB",
                value="1HCK",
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


def _pose(
    *,
    pose_id: str = "POSE_000001",
    compound: CompoundIdentity | None = None,
    receptor_state: ReceptorStateIdentity | None = None,
) -> PoseIdentity:
    return PoseIdentity(
        pose_id=pose_id,
        compound=(_compound() if compound is None else compound),
        receptor_state=(
            _receptor_state() if receptor_state is None else receptor_state
        ),
        geometry=PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(
                frame_id="CFRAME_000001",
            ),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=0.0,
                    y=0.0,
                    z=0.0,
                ),
                PoseAtomCoordinate(
                    local_atom_index=2,
                    atomic_number=8,
                    x=1.0,
                    y=0.0,
                    z=0.0,
                ),
            ),
        ),
    )


def _vina_term() -> DockingScoreTerm:
    return DockingScoreTerm(
        name="vina_affinity",
        unit="kcal/mol",
        direction=ScoreDirection.LOWER_IS_BETTER,
    )


def _rmsd_term() -> PoseMetricTerm:
    return PoseMetricTerm(
        name="vina_rmsd_lower_bound_from_best_mode",
        unit="angstrom",
    )


def _pose_result(
    *,
    pose_id: str = "POSE_000001",
    rank: int | None = 1,
    scores: tuple[DockingScore, ...] | None = None,
    metrics: tuple[PoseMetric, ...] | None = None,
    compound: CompoundIdentity | None = None,
    receptor_state: ReceptorStateIdentity | None = None,
) -> DockingPoseResult:
    return DockingPoseResult(
        pose=_pose(
            pose_id=pose_id,
            compound=compound,
            receptor_state=receptor_state,
        ),
        scores=(
            (
                DockingScore(
                    term=_vina_term(),
                    value=-8.1,
                ),
            )
            if scores is None
            else scores
        ),
        metrics=(
            (
                PoseMetric(
                    term=_rmsd_term(),
                    value=0.0,
                ),
            )
            if metrics is None
            else metrics
        ),
        rank=rank,
    )


def _result(
    *,
    result_id: str = "DRESULT_000001",
    pose_results: tuple[DockingPoseResult, ...] | None = None,
    compound: CompoundIdentity | None = None,
    receptor_state: ReceptorStateIdentity | None = None,
) -> DockingResultIdentity:
    resolved_compound = _compound() if compound is None else compound
    resolved_receptor = _receptor_state() if receptor_state is None else receptor_state

    return DockingResultIdentity(
        result_id=result_id,
        compound=resolved_compound,
        receptor_state=resolved_receptor,
        pose_results=(
            (
                _pose_result(
                    compound=resolved_compound,
                    receptor_state=resolved_receptor,
                ),
            )
            if pose_results is None
            else pose_results
        ),
    )


def test_score_term_preserves_source_semantics() -> None:
    term = _vina_term()

    assert term.name == "vina_affinity"
    assert term.unit == "kcal/mol"
    assert term.direction is ScoreDirection.LOWER_IS_BETTER


def test_score_term_allows_unknown_unit_and_direction() -> None:
    term = DockingScoreTerm(
        name="engine_native_score",
    )

    assert term.unit is None
    assert term.direction is ScoreDirection.UNKNOWN


@pytest.mark.parametrize(
    ("name", "unit"),
    [
        ("", None),
        (" score", None),
        ("score ", None),
        ("score", ""),
        ("score", " kcal/mol"),
        ("score", "kcal/mol "),
    ],
)
def test_score_term_rejects_invalid_text(
    name: str,
    unit: str | None,
) -> None:
    with pytest.raises(ValueError):
        DockingScoreTerm(
            name=name,
            unit=unit,
        )


def test_score_term_rejects_raw_direction_string() -> None:
    with pytest.raises(ValueError):
        DockingScoreTerm(
            name="score",
            direction=cast(
                ScoreDirection,
                "lower_is_better",
            ),
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        cast(float, True),
        cast(float, "1.0"),
    ],
)
def test_docking_score_requires_finite_numeric_value(
    value: float,
) -> None:
    with pytest.raises(ValueError):
        DockingScore(
            term=_vina_term(),
            value=value,
        )


def test_docking_score_accepts_negative_engine_score() -> None:
    score = DockingScore(
        term=_vina_term(),
        value=-9.4,
    )

    assert score.value == -9.4


def test_pose_metric_term_preserves_source_semantics() -> None:
    term = _rmsd_term()

    assert term.name == "vina_rmsd_lower_bound_from_best_mode"
    assert term.unit == "angstrom"


@pytest.mark.parametrize(
    ("name", "unit"),
    [
        ("", None),
        (" rmsd", None),
        ("rmsd ", None),
        ("rmsd", ""),
        ("rmsd", " angstrom"),
        ("rmsd", "angstrom "),
    ],
)
def test_pose_metric_term_rejects_invalid_text(
    name: str,
    unit: str | None,
) -> None:
    with pytest.raises(ValueError):
        PoseMetricTerm(
            name=name,
            unit=unit,
        )


@pytest.mark.parametrize(
    "value",
    [
        float("nan"),
        float("inf"),
        float("-inf"),
        cast(float, True),
        cast(float, "1.0"),
    ],
)
def test_pose_metric_requires_finite_numeric_value(
    value: float,
) -> None:
    with pytest.raises(ValueError):
        PoseMetric(
            term=_rmsd_term(),
            value=value,
        )


def test_pose_metric_accepts_zero_distance() -> None:
    metric = PoseMetric(
        term=_rmsd_term(),
        value=0.0,
    )

    assert metric.value == 0.0


def test_pose_result_may_preserve_pose_membership_without_score_or_rank() -> None:
    pose_result = DockingPoseResult(
        pose=_pose(),
    )

    assert pose_result.scores == ()
    assert pose_result.metrics == ()
    assert pose_result.rank is None


@pytest.mark.parametrize(
    "rank",
    [0, -1, cast(int, True)],
)
def test_pose_result_rejects_invalid_rank(
    rank: int,
) -> None:
    with pytest.raises(ValueError):
        DockingPoseResult(
            pose=_pose(),
            rank=rank,
        )


def test_pose_result_rejects_score_list() -> None:
    with pytest.raises(ValueError):
        DockingPoseResult(
            pose=_pose(),
            scores=cast(
                tuple[DockingScore, ...],
                [
                    DockingScore(
                        term=_vina_term(),
                        value=-8.0,
                    ),
                ],
            ),
        )


def test_pose_result_rejects_duplicate_score_names_case_insensitively() -> None:
    with pytest.raises(ValueError):
        DockingPoseResult(
            pose=_pose(),
            scores=(
                DockingScore(
                    term=DockingScoreTerm(
                        name="Affinity",
                        unit="kcal/mol",
                        direction=ScoreDirection.LOWER_IS_BETTER,
                    ),
                    value=-8.0,
                ),
                DockingScore(
                    term=DockingScoreTerm(
                        name="affinity",
                        unit="kcal/mol",
                        direction=ScoreDirection.LOWER_IS_BETTER,
                    ),
                    value=-7.9,
                ),
            ),
        )


def test_pose_result_rejects_metric_list() -> None:
    with pytest.raises(ValueError):
        DockingPoseResult(
            pose=_pose(),
            metrics=cast(
                tuple[PoseMetric, ...],
                [
                    PoseMetric(
                        term=_rmsd_term(),
                        value=0.0,
                    ),
                ],
            ),
        )


def test_pose_result_rejects_duplicate_metric_names_case_insensitively() -> None:
    with pytest.raises(ValueError):
        DockingPoseResult(
            pose=_pose(),
            metrics=(
                PoseMetric(
                    term=PoseMetricTerm(
                        name="RMSD",
                        unit="angstrom",
                    ),
                    value=0.0,
                ),
                PoseMetric(
                    term=PoseMetricTerm(
                        name="rmsd",
                        unit="angstrom",
                    ),
                    value=1.0,
                ),
            ),
        )


@pytest.mark.parametrize(
    "result_id",
    [
        "DRESULT_000000",
        "DRESULT_00001",
        "dresult_000001",
        "RESULT_000001",
        "DRESULT_000001 ",
    ],
)
def test_result_rejects_invalid_internal_id(
    result_id: str,
) -> None:
    with pytest.raises(ValueError):
        _result(result_id=result_id)


def test_successful_result_requires_at_least_one_pose() -> None:
    with pytest.raises(ValueError):
        _result(pose_results=())


def test_result_requires_pose_result_tuple() -> None:
    with pytest.raises(ValueError):
        _result(
            pose_results=cast(
                tuple[DockingPoseResult, ...],
                [_pose_result()],
            ),
        )


def test_result_rejects_duplicate_pose_identity() -> None:
    compound = _compound()
    receptor = _receptor_state()
    first = _pose_result(
        pose_id="POSE_000001",
        compound=compound,
        receptor_state=receptor,
    )
    second = _pose_result(
        pose_id="POSE_000001",
        rank=2,
        compound=compound,
        receptor_state=receptor,
    )

    with pytest.raises(ValueError):
        _result(
            compound=compound,
            receptor_state=receptor,
            pose_results=(first, second),
        )


def test_result_rejects_pose_from_other_compound() -> None:
    receptor = _receptor_state()
    expected = _compound(
        compound_id="CMPD_000001",
    )
    other = _compound(
        compound_id="CMPD_000002",
    )

    with pytest.raises(ValueError):
        _result(
            compound=expected,
            receptor_state=receptor,
            pose_results=(
                _pose_result(
                    compound=other,
                    receptor_state=receptor,
                ),
            ),
        )


def test_result_rejects_pose_from_other_receptor_state() -> None:
    compound = _compound()
    expected = _receptor_state(
        receptor_state_id="RSTATE_000001",
    )
    other = _receptor_state(
        receptor_state_id="RSTATE_000002",
    )

    with pytest.raises(ValueError):
        _result(
            compound=compound,
            receptor_state=expected,
            pose_results=(
                _pose_result(
                    compound=compound,
                    receptor_state=other,
                ),
            ),
        )


def test_result_preserves_source_order_independently_of_rank() -> None:
    compound = _compound()
    receptor = _receptor_state()
    pose_results = (
        _pose_result(
            pose_id="POSE_000002",
            rank=2,
            compound=compound,
            receptor_state=receptor,
        ),
        _pose_result(
            pose_id="POSE_000001",
            rank=1,
            compound=compound,
            receptor_state=receptor,
        ),
    )

    result = _result(
        compound=compound,
        receptor_state=receptor,
        pose_results=pose_results,
    )

    assert result.pose_results == pose_results


def test_result_allows_noncontiguous_and_tied_reported_ranks() -> None:
    compound = _compound()
    receptor = _receptor_state()
    pose_results = (
        _pose_result(
            pose_id="POSE_000001",
            rank=2,
            compound=compound,
            receptor_state=receptor,
        ),
        _pose_result(
            pose_id="POSE_000002",
            rank=2,
            compound=compound,
            receptor_state=receptor,
        ),
        _pose_result(
            pose_id="POSE_000003",
            rank=7,
            compound=compound,
            receptor_state=receptor,
        ),
    )

    result = _result(
        compound=compound,
        receptor_state=receptor,
        pose_results=pose_results,
    )

    assert tuple(pose_result.rank for pose_result in result.pose_results) == (2, 2, 7)


def test_result_accepts_consistent_score_semantics_across_poses() -> None:
    compound = _compound()
    receptor = _receptor_state()
    term = _vina_term()
    pose_results = (
        _pose_result(
            pose_id="POSE_000001",
            scores=(
                DockingScore(
                    term=term,
                    value=-8.1,
                ),
            ),
            compound=compound,
            receptor_state=receptor,
        ),
        _pose_result(
            pose_id="POSE_000002",
            scores=(
                DockingScore(
                    term=DockingScoreTerm(
                        name="VINA_AFFINITY",
                        unit="kcal/mol",
                        direction=ScoreDirection.LOWER_IS_BETTER,
                    ),
                    value=-7.6,
                ),
            ),
            compound=compound,
            receptor_state=receptor,
        ),
    )

    result = _result(
        compound=compound,
        receptor_state=receptor,
        pose_results=pose_results,
    )

    assert len(result.pose_results) == 2


@pytest.mark.parametrize(
    "inconsistent_term",
    [
        DockingScoreTerm(
            name="vina_affinity",
            unit=None,
            direction=ScoreDirection.LOWER_IS_BETTER,
        ),
        DockingScoreTerm(
            name="vina_affinity",
            unit="kcal/mol",
            direction=ScoreDirection.HIGHER_IS_BETTER,
        ),
    ],
)
def test_result_rejects_inconsistent_score_semantics_across_poses(
    inconsistent_term: DockingScoreTerm,
) -> None:
    compound = _compound()
    receptor = _receptor_state()
    pose_results = (
        _pose_result(
            pose_id="POSE_000001",
            compound=compound,
            receptor_state=receptor,
        ),
        _pose_result(
            pose_id="POSE_000002",
            scores=(
                DockingScore(
                    term=inconsistent_term,
                    value=-7.5,
                ),
            ),
            compound=compound,
            receptor_state=receptor,
        ),
    )

    with pytest.raises(ValueError):
        _result(
            compound=compound,
            receptor_state=receptor,
            pose_results=pose_results,
        )


def test_result_accepts_consistent_metric_semantics_across_poses() -> None:
    compound = _compound()
    receptor = _receptor_state()
    pose_results = (
        _pose_result(
            pose_id="POSE_000001",
            metrics=(
                PoseMetric(
                    term=_rmsd_term(),
                    value=0.0,
                ),
            ),
            compound=compound,
            receptor_state=receptor,
        ),
        _pose_result(
            pose_id="POSE_000002",
            metrics=(
                PoseMetric(
                    term=PoseMetricTerm(
                        name="VINA_RMSD_LOWER_BOUND_FROM_BEST_MODE",
                        unit="angstrom",
                    ),
                    value=1.2,
                ),
            ),
            compound=compound,
            receptor_state=receptor,
        ),
    )

    result = _result(
        compound=compound,
        receptor_state=receptor,
        pose_results=pose_results,
    )

    assert len(result.pose_results) == 2


def test_result_rejects_inconsistent_metric_units_across_poses() -> None:
    compound = _compound()
    receptor = _receptor_state()
    pose_results = (
        _pose_result(
            pose_id="POSE_000001",
            metrics=(
                PoseMetric(
                    term=_rmsd_term(),
                    value=0.0,
                ),
            ),
            compound=compound,
            receptor_state=receptor,
        ),
        _pose_result(
            pose_id="POSE_000002",
            metrics=(
                PoseMetric(
                    term=PoseMetricTerm(
                        name="vina_rmsd_lower_bound_from_best_mode",
                        unit="nm",
                    ),
                    value=0.12,
                ),
            ),
            compound=compound,
            receptor_state=receptor,
        ),
    )

    with pytest.raises(ValueError, match="metric-term name"):
        _result(
            compound=compound,
            receptor_state=receptor,
            pose_results=pose_results,
        )


def test_result_equality_depends_only_on_internal_id() -> None:
    compound = _compound()
    receptor = _receptor_state()

    first = _result(
        result_id="DRESULT_000002",
        compound=compound,
        receptor_state=receptor,
    )
    second = DockingResultIdentity(
        result_id="DRESULT_000002",
        compound=compound,
        receptor_state=receptor,
        pose_results=(
            _pose_result(
                pose_id="POSE_000009",
                rank=None,
                scores=(),
                metrics=(),
                compound=compound,
                receptor_state=receptor,
            ),
        ),
    )

    assert first == second
    assert hash(first) == hash(second)


def test_result_is_immutable() -> None:
    result = _result()

    with pytest.raises(FrozenInstanceError):
        setattr(result, "pose_results", ())


def test_result_scope_excludes_engine_failure_and_provenance_fields() -> None:
    assert {item.name for item in fields(DockingResultIdentity)} == {
        "result_id",
        "compound",
        "receptor_state",
        "pose_results",
    }


def test_pose_result_scope_keeps_scores_metrics_and_rank_outside_pose_geometry() -> (
    None
):
    assert {item.name for item in fields(DockingPoseResult)} == {
        "pose",
        "scores",
        "metrics",
        "rank",
    }


def test_pose_result_rejects_metric_in_score_axis() -> None:
    metric = PoseMetric(term=_rmsd_term(), value=0.5)
    with pytest.raises(ValueError, match="Every scores item must be a DockingScore"):
        DockingPoseResult(pose=_pose(), scores=(cast(DockingScore, metric),))


def test_pose_result_rejects_score_in_metric_axis() -> None:
    score = DockingScore(term=_vina_term(), value=-8.0)
    with pytest.raises(ValueError, match="Every metrics item must be a PoseMetric"):
        DockingPoseResult(pose=_pose(), metrics=(cast(PoseMetric, score),))


def test_docking_score_preserves_integer_numeric_input() -> None:
    assert DockingScore(term=_vina_term(), value=-8).value == -8
