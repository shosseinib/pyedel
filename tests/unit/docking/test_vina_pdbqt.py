"""Unit tests for pure AutoDock Vina PDBQT output parsing."""

from dataclasses import FrozenInstanceError

import pytest

from pyedel.docking.vina_pdbqt import (
    VinaPdbqtAtom,
    VinaPdbqtParseError,
    parse_vina_pdbqt,
)


def _put(chars: list[str], start: int, value: str) -> None:
    """Place one fixed-width value into a synthetic PDBQT record."""
    chars[start : start + len(value)] = value


def _atom_line(
    *,
    serial: int,
    atom_name: str = "C1",
    residue_name: str = "LIG",
    chain_id: str = "L",
    residue_number: int | None = 1,
    x: float = 1.0,
    y: float = 2.0,
    z: float = 3.0,
    charge: float | None = 0.125,
    atom_type: str = "C",
    record_name: str = "ATOM",
) -> str:
    """Build exact-column PDBQT fields used by Vina 1.2.x parsing."""
    chars = [" "] * max(80, 77 + len(atom_type))
    _put(chars, 0, f"{record_name:<6}")
    _put(chars, 6, f"{serial:5d}")
    _put(chars, 12, f"{atom_name:<4}"[:4])
    _put(chars, 17, f"{residue_name:<3}"[:3])
    _put(chars, 21, (chain_id or " ")[:1])
    if residue_number is not None:
        _put(chars, 22, f"{residue_number:4d}")
    _put(chars, 30, f"{x:8.3f}")
    _put(chars, 38, f"{y:8.3f}")
    _put(chars, 46, f"{z:8.3f}")
    if charge is not None:
        _put(chars, 68, f"{charge:8.3f}")
    _put(chars, 77, atom_type)
    return "".join(chars).rstrip()


def _model(
    number: int,
    *,
    affinity: float = -7.5,
    lower: float = 0.0,
    upper: float = 0.0,
    atoms: tuple[str, ...] | None = None,
    auxiliary_remarks: tuple[str, ...] = (
        "REMARK INTER + INTRA: -8.100",
        "REMARK INTER: -8.000",
        "REMARK INTRA: -0.100",
        "REMARK UNBOUND: -0.050",
    ),
) -> str:
    """Build one upstream-style single-ligand Vina MODEL block."""
    atom_lines = atoms or (_atom_line(serial=1),)
    return "\n".join(
        (
            f"MODEL {number}",
            f"REMARK VINA RESULT: {affinity} {lower} {upper}",
            *auxiliary_remarks,
            "REMARK SMILES C",
            "ROOT",
            *atom_lines,
            "ENDROOT",
            "TORSDOF 0",
            "ENDMDL",
        )
    )


def test_parse_preserves_model_order_score_coordinates_and_score_terms() -> None:
    parsed = parse_vina_pdbqt(
        "\n".join(
            (
                _model(1, affinity=-8.2),
                _model(
                    2,
                    affinity=-7.7,
                    lower=1.25,
                    upper=1.80,
                    atoms=(
                        _atom_line(
                            serial=1,
                            x=-1.5,
                            y=4.25,
                            z=10.0,
                            charge=-0.321,
                            atom_type="OA",
                        ),
                    ),
                ),
            )
        )
    )

    assert tuple(pose.model_number for pose in parsed.poses) == (1, 2)
    assert parsed.poses[0].score is not None
    assert parsed.poses[0].score.affinity == -8.2
    assert parsed.poses[0].score.inter_plus_intra == -8.1
    assert parsed.poses[0].score.inter == -8.0
    assert parsed.poses[0].score.intra == -0.1
    assert parsed.poses[0].score.unbound == -0.05
    assert parsed.poses[1].score is not None
    assert parsed.poses[1].score.rmsd_lower_bound == 1.25
    assert parsed.poses[1].score.rmsd_upper_bound == 1.8

    atom = parsed.poses[1].ligand_atoms[0]
    assert (atom.x, atom.y, atom.z) == (-1.5, 4.25, 10.0)
    assert atom.partial_charge == -0.321
    assert atom.autodock_type == "OA"


def test_parse_preserves_ad4_conf_independent_score_term() -> None:
    text = _model(
        1,
        auxiliary_remarks=(
            "REMARK INTER + INTRA: -9.200",
            "REMARK INTER: -8.700",
            "REMARK INTRA: -0.500",
            "REMARK CONF_INDEPENDENT: -0.300",
            "REMARK UNBOUND: -0.100",
        ),
    )

    score = parse_vina_pdbqt(text).poses[0].score

    assert score is not None
    assert score.conf_independent == -0.3
    assert score.unbound == -0.1


def test_parse_uses_vina_charge_columns_69_to_76() -> None:
    text = _model(1, atoms=(_atom_line(serial=1, charge=-12.345),))

    atom = parse_vina_pdbqt(text).poses[0].ligand_atoms[0]

    assert atom.partial_charge == -12.345


def test_parse_treats_blank_charge_as_zero_like_vina() -> None:
    text = _model(1, atoms=(_atom_line(serial=1, charge=None),))

    atom = parse_vina_pdbqt(text).poses[0].ligand_atoms[0]

    assert atom.partial_charge == 0.0


def test_parse_accepts_trimmed_standard_pdbqt_atom_record() -> None:
    atom_line = _atom_line(
        serial=1,
        atom_name="A1",
        residue_name="INH",
        chain_id="I",
        residue_number=None,
        x=1.054,
        y=3.021,
        z=1.101,
        charge=0.002,
        atom_type="A",
    )

    parsed = parse_vina_pdbqt(
        "\n".join(
            (
                "MODEL 1",
                "REMARK VINA RESULT: -7.8 0.0 0.0",
                atom_line,
                "ENDMDL",
            )
        )
    )

    atom = parsed.poses[0].ligand_atoms[0]
    assert atom.atom_name == "A1"
    assert atom.residue_name == "INH"
    assert atom.chain_id == "I"
    assert atom.residue_number is None
    assert atom.autodock_type == "A"


def test_parse_tolerates_blank_line_before_endmdl() -> None:
    text = _model(1).replace("TORSDOF 0\nENDMDL", "TORSDOF 0\n\nENDMDL")

    parsed = parse_vina_pdbqt(text)

    assert parsed.poses[0].model_number == 1


def test_parse_supports_unwrapped_local_or_randomized_pose() -> None:
    text = "\n".join(
        (
            "REMARK Flexibility Score: inf",
            "ROOT",
            _atom_line(serial=1),
            "ENDROOT",
            "TORSDOF 0",
        )
    )

    parsed = parse_vina_pdbqt(text)

    assert len(parsed.poses) == 1
    assert parsed.poses[0].model_number is None
    assert parsed.poses[0].score is None


def test_parse_separates_flexible_receptor_atoms_from_ligand_atoms() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            "REMARK VINA RESULT: -9.1 0.0 0.0",
            "ROOT",
            _atom_line(serial=1, atom_name="C1"),
            _atom_line(serial=2, atom_name="N1", atom_type="NA"),
            "ENDROOT",
            "TORSDOF 1",
            "BEGIN_RES THR A 315",
            "ROOT",
            _atom_line(
                serial=1,
                atom_name="CA",
                residue_name="THR",
                chain_id="A",
                residue_number=315,
            ),
            "ENDROOT",
            "BRANCH 1 2",
            _atom_line(
                serial=2,
                atom_name="CB",
                residue_name="THR",
                chain_id="A",
                residue_number=315,
            ),
            "ENDBRANCH 1 2",
            "END_RES THR A 315",
            "ENDMDL",
        )
    )

    pose = parse_vina_pdbqt(text).poses[0]

    assert tuple(atom.serial for atom in pose.ligand_atoms) == (1, 2)
    assert len(pose.flexible_residues) == 1
    residue = pose.flexible_residues[0]
    assert residue.residue_name == "THR"
    assert residue.chain_id == "A"
    assert residue.residue_number == 315
    assert tuple(atom.serial for atom in residue.atoms) == (1, 2)


def test_parse_supports_chainless_flexible_residue_boundaries() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            "REMARK VINA RESULT: -7.0 0.0 0.0",
            _atom_line(serial=1),
            "BEGIN_RES HIE 2",
            _atom_line(
                serial=9,
                atom_name="CA",
                residue_name="HIE",
                chain_id="",
                residue_number=2,
            ),
            "END_RES HIE 2",
            "ENDMDL",
        )
    )

    residue = parse_vina_pdbqt(text).poses[0].flexible_residues[0]

    assert residue.chain_id is None
    assert residue.residue_number == 2


def test_parse_preserves_hydrated_water_type_without_element_inference() -> None:
    text = _model(
        1,
        atoms=(
            _atom_line(
                serial=1,
                atom_name="WAT",
                residue_name="UNL",
                atom_type="W",
            ),
        ),
    )

    atom = parse_vina_pdbqt(text).poses[0].ligand_atoms[0]

    assert atom.autodock_type == "W"
    assert not hasattr(atom, "atomic_number")


@pytest.mark.parametrize("atom_type", ("G0", "CG0"))
def test_parse_preserves_macrocycle_dummy_types_without_element_inference(
    atom_type: str,
) -> None:
    text = _model(1, atoms=(_atom_line(serial=1, atom_type=atom_type),))

    atom = parse_vina_pdbqt(text).poses[0].ligand_atoms[0]

    assert atom.autodock_type == atom_type
    assert not hasattr(atom, "atomic_number")


def test_parse_supports_hetatm_records() -> None:
    text = _model(1, atoms=(_atom_line(serial=1, record_name="HETATM"),))

    atom = parse_vina_pdbqt(text).poses[0].ligand_atoms[0]

    assert atom.record_name == "HETATM"


def test_parsed_atoms_are_immutable() -> None:
    atom = parse_vina_pdbqt(_model(1)).poses[0].ligand_atoms[0]

    with pytest.raises(FrozenInstanceError):
        atom.x = 5.0  # type: ignore[misc]


def test_parser_rejects_simultaneous_multiple_ligand_output() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            "REMARK VINA RESULT: -8.0 0.0 0.0",
            "ROOT",
            _atom_line(serial=1, residue_name="L01"),
            "ENDROOT",
            "TORSDOF 0",
            "ROOT",
            _atom_line(serial=1, residue_name="L02"),
            "ENDROOT",
            "TORSDOF 0",
            "ENDMDL",
        )
    )

    with pytest.raises(
        VinaPdbqtParseError,
        match="Simultaneous multiple-ligand",
    ):
        parse_vina_pdbqt(text)


def test_flexible_residue_root_is_not_treated_as_second_ligand() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            "REMARK VINA RESULT: -8.0 0.0 0.0",
            "ROOT",
            _atom_line(serial=1),
            "ENDROOT",
            "TORSDOF 0",
            "BEGIN_RES THR A 315",
            "ROOT",
            _atom_line(
                serial=1,
                atom_name="CA",
                residue_name="THR",
                chain_id="A",
                residue_number=315,
            ),
            "ENDROOT",
            "END_RES THR A 315",
            "ENDMDL",
        )
    )

    pose = parse_vina_pdbqt(text).poses[0]

    assert len(pose.ligand_atoms) == 1
    assert len(pose.flexible_residues) == 1


def test_parser_rejects_auxiliary_score_remark_without_vina_result() -> None:
    text = "\n".join(
        (
            "REMARK INTER: -8.0",
            "ROOT",
            _atom_line(serial=1),
            "ENDROOT",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="require a VINA RESULT"):
        parse_vina_pdbqt(text)


def test_parser_rejects_duplicate_auxiliary_score_remark() -> None:
    text = _model(1).replace(
        "REMARK INTER: -8.000",
        "REMARK INTER: -8.000\nREMARK INTER: -7.900",
    )

    with pytest.raises(VinaPdbqtParseError, match="multiple REMARK INTER"):
        parse_vina_pdbqt(text)


def test_parser_rejects_malformed_auxiliary_score_remark() -> None:
    text = _model(1).replace(
        "REMARK INTRA: -0.100",
        "REMARK INTRA: -0.100 0.200",
    )

    with pytest.raises(VinaPdbqtParseError, match="exactly one numeric value"):
        parse_vina_pdbqt(text)


def test_parser_rejects_empty_input() -> None:
    with pytest.raises(VinaPdbqtParseError, match="must not be empty"):
        parse_vina_pdbqt(" \n")


def test_parser_rejects_non_string_input() -> None:
    with pytest.raises(VinaPdbqtParseError, match="must be a string"):
        parse_vina_pdbqt(42)  # type: ignore[arg-type]


def test_parser_rejects_nested_model_records() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            "MODEL 2",
            _atom_line(serial=1),
            "ENDMDL",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="Nested MODEL"):
        parse_vina_pdbqt(text)


def test_parser_rejects_missing_endmdl() -> None:
    text = "\n".join(("MODEL 1", _atom_line(serial=1)))

    with pytest.raises(VinaPdbqtParseError, match="missing ENDMDL"):
        parse_vina_pdbqt(text)


def test_parser_rejects_endmdl_without_model() -> None:
    text = "\n".join((_atom_line(serial=1), "ENDMDL"))

    with pytest.raises(VinaPdbqtParseError, match="without a preceding MODEL"):
        parse_vina_pdbqt(text)


def test_parser_rejects_duplicate_model_numbers() -> None:
    text = "\n".join((_model(1), _model(1)))

    with pytest.raises(VinaPdbqtParseError, match="MODEL numbers must be unique"):
        parse_vina_pdbqt(text)


def test_parser_rejects_duplicate_vina_result_records() -> None:
    text = _model(1).replace(
        "REMARK INTER + INTRA: -8.100",
        "REMARK VINA RESULT: -7.4 0.0 0.0",
    )

    with pytest.raises(VinaPdbqtParseError, match="multiple VINA RESULT"):
        parse_vina_pdbqt(text)


def test_parser_rejects_incomplete_vina_result_record() -> None:
    text = _model(1).replace(
        "REMARK VINA RESULT: -7.5 0.0 0.0",
        "REMARK VINA RESULT: -7.5 0.0",
    )

    with pytest.raises(VinaPdbqtParseError, match="must contain affinity"):
        parse_vina_pdbqt(text)


def test_parser_rejects_negative_rmsd_bound() -> None:
    text = _model(1).replace(
        "REMARK VINA RESULT: -7.5 0.0 0.0",
        "REMARK VINA RESULT: -7.5 -0.1 0.0",
    )

    with pytest.raises(VinaPdbqtParseError, match="RMSD bounds must be non-negative"):
        parse_vina_pdbqt(text)


def test_parser_rejects_malformed_atom_coordinate() -> None:
    atom = _atom_line(serial=1)
    malformed = atom[:30] + "BADVALUE" + atom[38:]
    text = _model(1, atoms=(malformed,))

    with pytest.raises(VinaPdbqtParseError, match="x coordinate"):
        parse_vina_pdbqt(text)


def test_parser_rejects_short_atom_record() -> None:
    text = _model(1, atoms=("ATOM      1  C1  LIG",))

    with pytest.raises(VinaPdbqtParseError, match="too short"):
        parse_vina_pdbqt(text)


def test_parser_rejects_nested_flexible_residues() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            _atom_line(serial=1),
            "BEGIN_RES THR A 315",
            "BEGIN_RES LYS A 316",
            "ENDMDL",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="must not be nested"):
        parse_vina_pdbqt(text)


def test_parser_rejects_mismatched_flexible_residue_end() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            _atom_line(serial=1),
            "BEGIN_RES THR A 315",
            _atom_line(
                serial=1,
                atom_name="CA",
                residue_name="THR",
                chain_id="A",
                residue_number=315,
            ),
            "END_RES THR A 316",
            "ENDMDL",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="must match"):
        parse_vina_pdbqt(text)


def test_parser_rejects_unclosed_flexible_residue() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            _atom_line(serial=1),
            "BEGIN_RES THR A 315",
            _atom_line(
                serial=1,
                atom_name="CA",
                residue_name="THR",
                chain_id="A",
                residue_number=315,
            ),
            "ENDMDL",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="missing END_RES"):
        parse_vina_pdbqt(text)


def test_parser_rejects_flexible_atom_identity_mismatch() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            _atom_line(serial=1),
            "BEGIN_RES THR A 315",
            _atom_line(
                serial=1,
                atom_name="CA",
                residue_name="LYS",
                chain_id="A",
                residue_number=315,
            ),
            "END_RES THR A 315",
            "ENDMDL",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="does not match BEGIN_RES"):
        parse_vina_pdbqt(text)


def test_parser_rejects_ligand_atoms_after_flexible_residue_blocks() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            _atom_line(serial=1),
            "BEGIN_RES THR A 315",
            _atom_line(
                serial=1,
                atom_name="CA",
                residue_name="THR",
                chain_id="A",
                residue_number=315,
            ),
            "END_RES THR A 315",
            _atom_line(serial=2),
            "ENDMDL",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="cannot resume"):
        parse_vina_pdbqt(text)


def test_parser_rejects_pose_without_ligand_atoms() -> None:
    text = "\n".join(
        (
            "MODEL 1",
            "REMARK VINA RESULT: -7.5 0.0 0.0",
            "ENDMDL",
        )
    )

    with pytest.raises(VinaPdbqtParseError, match="at least one ligand"):
        parse_vina_pdbqt(text)


def test_atom_constructor_rejects_nonfinite_coordinate() -> None:
    with pytest.raises(ValueError, match="finite"):
        VinaPdbqtAtom(
            record_name="ATOM",
            serial=1,
            atom_name="C1",
            residue_name="LIG",
            chain_id="L",
            residue_number=1,
            x=float("nan"),
            y=2.0,
            z=3.0,
            partial_charge=0.0,
            autodock_type="C",
        )
