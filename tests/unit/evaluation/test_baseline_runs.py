"""Focused tests for fingerprint materialization and baseline execution."""

import math
from importlib import import_module
from typing import Protocol, cast

import numpy as np
import pytest

from tools.testing import approx


pytestmark = pytest.mark.slow

rdkit = pytest.importorskip("rdkit")

from rdkit import Chem  # noqa: E402


class _FixtureChem(Protocol):
    """RDKit call forms used only to construct synthetic test molecules."""

    def MolFromSmiles(self, SMILES: str) -> Chem.Mol | None: ...
    def GetMolFrags(self, mol: Chem.Mol) -> tuple[tuple[int, ...], ...]: ...
    def FindMolChiralCenters(
        self, mol: Chem.Mol, *, includeUnassigned: bool
    ) -> list[tuple[int, str]]: ...
    def MolToSmiles(self, mol: Chem.Mol) -> str: ...


_fixture_chem = cast(_FixtureChem, import_module("rdkit.Chem"))

from pyedel.data.compounds import CompoundIdentity  # noqa: E402
from pyedel.evaluation.assignments import (  # noqa: E402
    FoldAssignment,
    MemberAssignment,
)
from pyedel.evaluation.baseline_runs import (  # noqa: E402
    TREE_CANDIDATES,
    BaselineError,
    BaselineRun,
    TreeCandidate,
    alignment_signature,
    bootstrap_paired_mae_difference,
    execute_ligand_only_baselines,
    score_predictions,
)
from pyedel.features.fingerprints import (  # noqa: E402
    MORGAN_V1,
    FingerprintMatrix,
    materialize_fingerprints,
    morgan_tanimoto_matrix,
)


SMILES = (
    "c1ccccc1C(=O)O",
    "c1ccccc1C(=O)N",
    "c1ccncc1C(=O)O",
    "CC(=O)Oc1ccccc1C(=O)O",
    "Cc1ccc(cc1)S(=O)(=O)N",
    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "OC(=O)c1ccccc1O",
    "Nc1ncnc2[nH]cnc12",
    "c1ccc2[nH]ccc2c1",
    "CCN(CC)C(=O)c1ccccc1",
    "CC(C)(C)O",
    "c1ccccc1",
)
FOLDS = ("fold_01", "fold_02", "fold_03")


RING_A = ("c1ccccc1", "c1ccncc1", "c1ccsc1", "c1ccoc1", "c1cncnc1", "c1ccc2[nH]ccc2c1")
RING_B = ("", "Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1", "Fc1ccccc1", "c1ccncc1")
LINKERS = ("", "C(=O)O", "C(=O)N", "S(=O)(=O)N", "C(=O)C", "OC", "N", "CC")
TAILS = ("", "C", "O", "N", "F", "Cl", "C(=O)O", "C#N")


def _unique_smiles(count: int) -> tuple[str, ...]:
    """Return at least ``count`` distinct, single-molecule canonical SMILES."""
    produced: list[str] = []
    seen: set[str] = set()
    for ring_a in RING_A:
        for ring_b in RING_B:
            for linker in LINKERS:
                for tail in TAILS:
                    if len(produced) >= count:
                        return tuple(produced)
                    text = ".".join(
                        part for part in (ring_a, ring_b, linker, tail) if part
                    )
                    molecule = _fixture_chem.MolFromSmiles(text)
                    if molecule is None:
                        continue
                    if len(_fixture_chem.GetMolFrags(molecule)) > 2:
                        continue
                    if len(
                        _fixture_chem.FindMolChiralCenters(
                            molecule, includeUnassigned=False
                        )
                    ):
                        continue
                    canonical = _fixture_chem.MolToSmiles(molecule)
                    if canonical in seen or molecule.GetNumHeavyAtoms() < 6:
                        continue
                    seen.add(canonical)
                    produced.append(canonical)
    if len(produced) < count:
        raise AssertionError(
            f"fixture produced {len(produced)} distinct molecules, needed {count}"
        )
    return tuple(produced)


def _compounds(count: int) -> tuple[CompoundIdentity, ...]:
    return tuple(
        CompoundIdentity(
            compound_id=f"CMPD_{index + 1:06d}",
            preferred_name=f"ligand-{index + 1}",
        )
        for index in range(count)
    )


def _molecules(
    compounds: tuple[CompoundIdentity, ...], smiles: tuple[str, ...]
) -> dict[str, Chem.Mol]:
    result: dict[str, Chem.Mol] = {}
    for compound, text in zip(compounds, smiles, strict=True):
        molecule = _fixture_chem.MolFromSmiles(text)
        assert molecule is not None
        result[compound.compound_id] = molecule
    return result


def _fixture(count: int = 12):
    compounds = _compounds(count)
    molecules = _molecules(compounds, _unique_smiles(count))
    matrix = materialize_fingerprints(
        spec=MORGAN_V1, compounds=compounds, molecules=molecules
    )
    labels = {
        compound.compound_id: 5.0 + 0.3 * index
        for index, compound in enumerate(compounds)
    }
    return compounds, matrix, labels


def _assignment(compound_ids: tuple[str, ...]) -> FoldAssignment:
    """Return a deterministic three-fold assignment with inner folds.

    Each training compound is placed in one inner fold per training context, and
    every context keeps at least one inner validation compound.
    """
    assignments: list[MemberAssignment] = []
    for position, compound_id in enumerate(compound_ids):
        outer = FOLDS[position % len(FOLDS)]
        others = sorted(set(FOLDS) - {outer})
        inner = tuple((context, others[position % len(others)]) for context in others)
        assignments.append(
            MemberAssignment(
                compound_id=compound_id,
                component_id=f"group_{position:04d}",
                outer_fold_id=outer,
                inner_fold_ids=tuple(sorted(inner)),
            )
        )
    return FoldAssignment(
        plan_id="test_outer_3fold", seed=20261108, assignments=tuple(assignments)
    )


def test_fingerprint_matrix_is_compound_aligned_and_binary() -> None:
    """Rows follow compound identifier order and contain binary values."""
    compounds = _compounds(4)
    molecules = _molecules(compounds, _unique_smiles(4))
    matrix = materialize_fingerprints(
        spec=MORGAN_V1, compounds=compounds, molecules=molecules
    )

    assert matrix.compound_ids == tuple(sorted(item.compound_id for item in compounds))
    assert matrix.values.shape == (4, MORGAN_V1.n_bits)
    assert set(np.unique(matrix.values)) <= {0.0, 1.0}
    assert all(row.sum() > 0 for row in matrix.values)


def test_fingerprint_construction_never_uses_labels() -> None:
    """The same molecules yield the same matrix regardless of labels."""
    compounds = _compounds(3)
    molecules = _molecules(compounds, _unique_smiles(3))

    first = materialize_fingerprints(
        spec=MORGAN_V1, compounds=compounds, molecules=molecules
    )
    second = materialize_fingerprints(
        spec=MORGAN_V1, compounds=compounds, molecules=molecules
    )

    assert np.array_equal(first.values, second.values)


def test_missing_molecule_fails_closed() -> None:
    """A compound without a parsed molecule must raise, not be skipped."""
    compounds = _compounds(2)
    molecules = _molecules(compounds, _unique_smiles(2))
    molecules.pop(compounds[0].compound_id)

    with pytest.raises(ValueError, match="no supplied molecule"):
        materialize_fingerprints(
            spec=MORGAN_V1, compounds=compounds, molecules=molecules
        )


def test_tanimoto_matrix_is_symmetric_and_bounded() -> None:
    """Tanimoto similarity is symmetric with a unit diagonal."""
    _compounds_, matrix, _labels = _fixture(5)

    similarity = morgan_tanimoto_matrix(fingerprint_rows=matrix.values)

    assert np.allclose(similarity, similarity.T)
    assert np.allclose(np.diag(similarity), 1.0)
    assert similarity.min() >= 0.0 and similarity.max() <= 1.0


def test_tanimoto_rejects_non_binary_input() -> None:
    """Similarity must reject a counted fingerprint matrix."""
    with pytest.raises(ValueError, match="binary"):
        morgan_tanimoto_matrix(fingerprint_rows=np.array([[0.0, 2.0]]))


def test_run_predicts_every_compound_exactly_once() -> None:
    """All four baselines cover the cohort exactly once and stay aligned."""
    compounds, matrix, labels = _fixture()
    assignment = _assignment(tuple(item.compound_id for item in compounds))

    run = execute_ligand_only_baselines(
        feature_matrix=matrix, assignment=assignment, labels=labels, n_jobs=1
    )

    for baseline_id in run.baselines:
        ids = tuple(item.compound_id for item in run.predictions[baseline_id])
        assert len(set(ids)) == len(ids) == len(compounds)
        assert ids == run.compound_ids
        assert all(math.isfinite(item.value) for item in run.predictions[baseline_id])


def test_run_is_reproducible_for_fixed_seed() -> None:
    """Identical inputs reproduce identical predictions and selections."""
    compounds, matrix, labels = _fixture()
    assignment = _assignment(tuple(item.compound_id for item in compounds))

    first = execute_ligand_only_baselines(
        feature_matrix=matrix, assignment=assignment, labels=labels, n_jobs=1
    )
    second = execute_ligand_only_baselines(
        feature_matrix=matrix, assignment=assignment, labels=labels, n_jobs=1
    )

    for baseline_id in first.baselines:
        assert first.values(baseline_id) == second.values(baseline_id)
    assert first.selections[0].single_candidate_id == (
        second.selections[0].single_candidate_id
    )


def test_mean_control_uses_training_fold_only() -> None:
    """The mean control must equal the outer-training label mean."""
    compounds, matrix, labels = _fixture()
    assignment = _assignment(tuple(item.compound_id for item in compounds))

    run = execute_ligand_only_baselines(
        feature_matrix=matrix, assignment=assignment, labels=labels, n_jobs=1
    )

    for fold_id in FOLDS:
        test_ids = {
            item.compound_id
            for item in assignment.assignments
            if item.outer_fold_id == fold_id
        }
        training_ids = {item.compound_id for item in compounds} - test_ids
        expected = float(np.mean([labels[item] for item in training_ids]))
        observed = {
            item.value
            for item in run.predictions["target_mean_control"]
            if item.outer_fold_id == fold_id
        }
        assert len(observed) == 1
        assert abs(observed.pop() - expected) < 1e-12


def test_similarity_neighbour_is_a_training_compound() -> None:
    """Each nearest neighbour must belong to the outer-training set."""
    compounds, matrix, labels = _fixture()
    assignment = _assignment(tuple(item.compound_id for item in compounds))

    run = execute_ligand_only_baselines(
        feature_matrix=matrix, assignment=assignment, labels=labels, n_jobs=1
    )

    universe = {item.compound_id for item in compounds}
    for item in run.predictions["chemical_similarity_knn"]:
        neighbour = item.detail.split("=", 1)[1]
        test_ids = {
            member.compound_id
            for member in assignment.assignments
            if member.outer_fold_id == item.outer_fold_id
        }
        assert neighbour in universe
        assert neighbour not in test_ids
        assert item.value == labels[neighbour]


def test_selected_candidates_come_from_the_frozen_grid() -> None:
    """Every selected configuration must belong to the declared candidate set."""
    compounds, matrix, labels = _fixture()
    assignment = _assignment(tuple(item.compound_id for item in compounds))

    run = execute_ligand_only_baselines(
        feature_matrix=matrix, assignment=assignment, labels=labels, n_jobs=1
    )

    declared = {candidate.candidate_id for candidate in TREE_CANDIDATES}
    for selection in run.selections:
        assert selection.single_candidate_id in declared
        assert selection.ensemble_candidate_id in declared


def test_metrics_handle_negative_and_undefined_r2() -> None:
    """R2 may be negative and must be undefined only for a constant truth."""
    negative = score_predictions(
        compound_ids=("CMPD_000001", "CMPD_000002"),
        truth=(5.0, 7.0),
        predicted=(7.0, 5.0),
    )
    constant = score_predictions(
        compound_ids=("CMPD_000001", "CMPD_000002"),
        truth=(6.0, 6.0),
        predicted=(6.0, 6.0),
    )

    assert negative.r2 < 0.0
    assert negative.mae == approx(2.0)
    assert constant.constant_baseline is True
    assert constant.record()["r2"] is None


def test_metric_alignment_mismatch_fails_closed() -> None:
    """Misaligned vectors must raise instead of scoring silently."""
    with pytest.raises(BaselineError, match="aligned"):
        score_predictions(
            compound_ids=("CMPD_000001",),
            truth=(5.0,),
            predicted=(5.0, 6.0),
        )


def test_leakage_component_crossing_fold_fails_closed() -> None:
    """A component spanning two outer folds invalidates the run."""
    compounds, matrix, labels = _fixture()
    base = _assignment(tuple(item.compound_id for item in compounds))
    first = base.assignments[0]
    conflict = next(
        item for item in base.assignments if item.outer_fold_id != first.outer_fold_id
    )
    tampered = FoldAssignment(
        plan_id=base.plan_id,
        seed=base.seed,
        assignments=tuple(
            MemberAssignment(
                compound_id=item.compound_id,
                component_id=first.component_id
                if item.compound_id == conflict.compound_id
                else item.component_id,
                outer_fold_id=item.outer_fold_id,
                inner_fold_ids=item.inner_fold_ids,
            )
            for item in base.assignments
        ),
    )

    with pytest.raises(BaselineError, match="crosses the train/test boundary"):
        execute_ligand_only_baselines(
            feature_matrix=matrix, assignment=tampered, labels=labels, n_jobs=1
        )


def test_label_universe_mismatch_fails_closed() -> None:
    """Predicting compounds without labels must raise."""
    compounds, matrix, labels = _fixture()
    assignment = _assignment(tuple(item.compound_id for item in compounds))
    labels.pop(compounds[0].compound_id)

    with pytest.raises(BaselineError, match="labels must cover"):
        execute_ligand_only_baselines(
            feature_matrix=matrix, assignment=assignment, labels=labels, n_jobs=1
        )


def test_baseline_run_rejects_incomplete_results() -> None:
    """A run missing a baseline cannot be constructed."""
    with pytest.raises(ValueError, match="missing baseline results"):
        BaselineRun(
            baselines=("target_mean_control", "chemical_similarity_knn"),
            compound_ids=("CMPD_000001",),
            predictions={},
        )


def test_tree_candidate_ordering_breaks_ties_deterministically() -> None:
    """Candidate identifiers and order keys are stable and total."""
    keys = [candidate.order_key for candidate in TREE_CANDIDATES]

    assert keys == sorted(keys)
    assert len({candidate.candidate_id for candidate in TREE_CANDIDATES}) == len(
        TREE_CANDIDATES
    )
    assert TreeCandidate(max_depth=None, min_samples_leaf=5).candidate_id == (
        "depth_none_leaf_5"
    )


def test_grouped_bootstrap_is_deterministic_and_centred() -> None:
    """The component bootstrap reproduces exactly for a fixed seed."""
    compound_ids = tuple(f"CMPD_{index:06d}" for index in range(1, 7))
    truth = {item: 6.0 for item in compound_ids}
    predictions_a = {item: 6.5 for item in compound_ids}
    predictions_b = {item: 6.1 for item in compound_ids}
    component_of = {item: str(index % 3) for index, item in enumerate(compound_ids)}

    first = bootstrap_paired_mae_difference(
        compound_ids=compound_ids,
        truth=truth,
        predictions_a=predictions_a,
        predictions_b=predictions_b,
        component_of=component_of,
        baseline_a="a",
        baseline_b="b",
        resamples=200,
        seed=7,
    )
    second = bootstrap_paired_mae_difference(
        compound_ids=compound_ids,
        truth=truth,
        predictions_a=predictions_a,
        predictions_b=predictions_b,
        component_of=component_of,
        baseline_a="a",
        baseline_b="b",
        resamples=200,
        seed=7,
    )

    assert first.observed_difference == approx(0.4)
    assert first.lower_quantile == second.lower_quantile
    assert first.upper_quantile == second.upper_quantile
    assert first.components == 3
    assert first.lower_quantile <= first.observed_difference <= first.upper_quantile


def test_alignment_signature_binds_order_to_values() -> None:
    """Swapping prediction order must change the signature."""
    compound_ids = ("CMPD_000001", "CMPD_000002")
    first = alignment_signature(
        compound_ids=compound_ids,
        predictions={"a": (1.0, 2.0)},
    )
    swapped = alignment_signature(
        compound_ids=compound_ids,
        predictions={"a": (2.0, 1.0)},
    )

    assert first != swapped
    assert len(first) == 64


def test_fingerprint_matrix_rejects_unsorted_compounds() -> None:
    """Rows must follow the canonical compound ordering."""
    with pytest.raises(ValueError, match="ordered by compound identifier"):
        FingerprintMatrix(
            spec=MORGAN_V1,
            compounds=(
                CompoundIdentity(compound_id="CMPD_000002", preferred_name="b"),
                CompoundIdentity(compound_id="CMPD_000001", preferred_name="a"),
            ),
            values=np.zeros((2, MORGAN_V1.n_bits)),
        )
