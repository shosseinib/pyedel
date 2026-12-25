"""Regression checks for engine-independent ligand state preparation."""

from pathlib import Path

import pytest

from pyedel.prep import ligand_sdf
from pyedel.prep.chemical_states import enumerate_protonation_states
from pyedel.prep.ligand_sdf import (
    SDFError,
    SDFFailure,
    declare_ligand_sdf_state,
    prepare_ligand_sdf,
    validate_ligand_sdf,
)


def request(smiles: str):
    return declare_ligand_sdf_state("candidate", "state", smiles, provenance="test")


def test_deterministic_embedding_state_validation_and_sdf_only(tmp_path: Path) -> None:
    declared = request("C[C@H](O)F")
    first = prepare_ligand_sdf(declared, output=tmp_path / "first.sdf")
    second = prepare_ligand_sdf(declared, output=tmp_path / "second.sdf")
    assert first.sha256 == second.sha256
    assert first.mmff_status == 0
    assert first.embedding_attempts >= 1
    assert (
        validate_ligand_sdf(request("F[C@@H](O)C"), first.path).sha256 == first.sha256
    )
    assert {path.suffix for path in tmp_path.iterdir()} == {".sdf"}


def test_geometry_independent_stereo_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = request("C[C@H](O)F")
    source = prepare_ligand_sdf(declared, output=tmp_path / "source.sdf")

    def inverted(_molecule: object) -> str:
        return "C[C@@H](O)F"

    monkeypatch.setattr(ligand_sdf, "_coordinate_graph", inverted)
    with pytest.raises(SDFError) as caught:
        validate_ligand_sdf(declared, source.path)
    assert caught.value.reason is SDFFailure.STEREO_MISMATCH


def test_retains_isotope_and_stereo_during_deprotonation(tmp_path: Path) -> None:
    acid = request("[2H][C@](F)(Cl)CC(=O)O")
    base = request("[2H][C@](F)(Cl)CC(=O)[O-]")
    original = prepare_ligand_sdf(acid, output=tmp_path / "source.sdf")
    final = prepare_ligand_sdf(base, source=original.path, output=tmp_path / "base.sdf")
    assert final.operation == "protonation_relaxed"
    assert final.formal_charge == -1
    assert "[2H]" in final.state_smiles
    assert final.mmff_status == 0
    assert final.max_retained_atom_displacement is not None
    assert validate_ligand_sdf(base, final.path).state_smiles == final.state_smiles


def test_source_reuse_and_all_protonation_outcomes(tmp_path: Path) -> None:
    source_smiles = "O=C(O)CCCCNS(=O)(=O)c1cc(Cl)cc(Cl)c1"
    declared = request(source_smiles)
    starting = prepare_ligand_sdf(declared, output=tmp_path / "source.sdf")
    reused = prepare_ligand_sdf(
        declared, output=tmp_path / "copy.sdf", source=starting.path
    )
    assert reused.operation == "coordinates_reused"
    assert reused.sha256 == starting.sha256
    result = enumerate_protonation_states("candidate", source_smiles)
    assert {state.formal_charge for state in result.states} == {-1, -2}
    for state in result.states:
        target = request(state.isomeric_smiles)
        prepared = prepare_ligand_sdf(
            target, source=starting.path, output=tmp_path / f"{state.state_id}.sdf"
        )
        assert prepared.formal_charge == state.formal_charge


@pytest.mark.parametrize(
    ("hook", "value", "failure"),
    [
        ("_has_mmff", False, SDFFailure.MMFF_PARAMETERS_MISSING),
        ("MMFFOptimizeMolecule", 1, SDFFailure.MMFF_NOT_CONVERGED),
    ],
)
def test_mmff_failures_have_no_output(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    hook: str,
    value: bool | int,
    failure: SDFFailure,
) -> None:
    module = ligand_sdf if hook.startswith("_") else ligand_sdf.AllChem

    def force_result(*_args: object, **_kwargs: object) -> bool | int:
        return value

    monkeypatch.setattr(module, hook, force_result)
    destination = tmp_path / "failed.sdf"
    with pytest.raises(SDFError) as caught:
        prepare_ligand_sdf(request("CCO"), output=destination)
    assert caught.value.reason is failure
    assert not destination.exists()


def test_bounded_embedding_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    attempted = 0

    def fail(_mol: object, _settings: object) -> int:
        nonlocal attempted
        attempted += 1
        return -1

    monkeypatch.setattr(ligand_sdf, "_embed", fail)
    with pytest.raises(SDFError) as caught:
        prepare_ligand_sdf(
            request("CCO"), output=tmp_path / "failed.sdf", embedding_retries=2
        )
    assert caught.value.reason is SDFFailure.EMBEDDING_FAILED
    assert attempted == 2


def test_invalid_geometry(tmp_path: Path) -> None:
    source = tmp_path / "linear.sdf"
    source.write_text(
        "linear\n     RDKit          3D\n\n"
        "  3  2  0  0  0  0  0  0  0  0999 V2000\n"
        "    0.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    1.0000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "    2.0000    0.0000    0.0000 O   0  0  0  0  0  0  0  0  0  0  0  0\n"
        "  1  2  1  0\n  2  3  1  0\nM  END\n$$$$\n"
    )
    with pytest.raises(SDFError) as caught:
        prepare_ligand_sdf(
            request("CCO"), source=source, output=tmp_path / "failed.sdf"
        )
    assert caught.value.reason is SDFFailure.INVALID_GEOMETRY
