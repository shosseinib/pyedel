"""Unit tests for source-faithful AutoDock4 DLG analysis parsing."""

from dataclasses import FrozenInstanceError

import pytest

from pyedel.docking.autodock4_dlg import (
    AutoDock4DlgParseError,
    parse_autodock4_dlg,
)


def _energy_block(*, binding: float = -9.28, constant: bool = True) -> tuple[str, ...]:
    lines = [
        f"USER    Estimated Free Energy of Binding    =   {binding:+.2f} kcal/mol  [=(1)+(2)+(3)-(4)]",
        "USER    (1) Final Intermolecular Energy     =  -10.50 kcal/mol",
        "USER        vdW + Hbond + desolv Energy     =   -9.75 kcal/mol",
        "USER        Electrostatic Energy            =   -0.75 kcal/mol",
        "USER    (2) Final Total Internal Energy     =   -1.20 kcal/mol",
        "USER    (3) Torsional Free Energy           =   +2.42 kcal/mol",
        "USER    (4) Unbound System's Energy  [=(2)] =   -1.20 kcal/mol",
    ]
    if constant:
        lines.insert(
            1,
            "USER    Estimated Inhibition Constant, Ki   =  158.19 nM (nanomolar)  [Temperature = 298.15 K]",
        )
    return tuple(lines)


def _model(
    *,
    model: int = 3,
    run: int = 3,
    cluster: int = 1,
    cluster_size: int = 2,
    reference_rmsd: float = 2.224,
    binding: float = -9.28,
    with_atoms: bool = True,
) -> str:
    atoms = (
        (
            f"ATOM      1  C1  LIG A   1       1.000   2.000   3.000 -0.25 +0.05    -0.120     {reference_rmsd:0.3f}",
            f"ATOM      2  O1  LIG A   1       2.000   3.000   4.000 -0.40 -0.10    -0.300     {reference_rmsd:0.3f}",
        )
        if with_atoms
        else ()
    )
    return "\n".join(
        (
            f"MODEL        {model}",
            f"USER    Run = {run}",
            f"USER    Cluster Rank = {cluster}",
            f"USER    Number of conformations in this cluster = {cluster_size}",
            "USER  ",
            f"USER    RMSD from reference structure       = {reference_rmsd:.3f} A",
            "USER  ",
            *_energy_block(binding=binding, constant=binding < 0),
            "USER    DPF = dock.dpf",
            "USER    NEWDPF move ligand.pdbqt",
            "USER    NEWDPF about 1.000000 2.000000 3.000000",
            "USER    NEWDPF tran0 4.000000 5.000000 6.000000",
            "USER    NEWDPF axisangle0 0.000000 0.000000 1.000000 90.000000",
            "USER    NEWDPF quaternion0 0.000000 0.000000 0.707107 0.707107",
            "USER    NEWDPF dihe0 -60.00 120.00",
            *atoms,
            "TER",
            "ENDMDL",
        )
    )


def _dlg() -> str:
    return "\n".join(
        (
            " AutoDock 4.2 Release 4.2.6",
            "Number of distinct conformational clusters found = 2, out of 3 runs,",
            "Using an rmsd-tolerance of 2.0 A",
            "",
            "\tCLUSTERING HISTOGRAM",
            "   1 |     -9.28 |   3 |     -9.10 |   2 |##",
            "   2 |     -8.50 |   1 |     -8.50 |   1 |#",
            "",
            "\tRMSD TABLE",
            "   1    1    3      -9.28     0.00     2.22 RANKING",
            "   1    2    2      -8.92     1.10     2.02 RANKING",
            "   2    1    1      -8.50     0.00     3.40 RANKING",
            "",
            _model(reference_rmsd=2.224),
            _model(
                model=1,
                run=1,
                cluster=2,
                cluster_size=1,
                reference_rmsd=3.400,
                binding=-8.50,
            ),
        )
    )


def test_parse_preserves_cluster_and_rmsd_table_semantics() -> None:
    parsed = parse_autodock4_dlg(_dlg())

    assert parsed.engine_version == "4.2.6"
    assert parsed.cluster_count == 2
    assert parsed.run_count == 3
    assert parsed.rmsd_tolerance == 2.0
    assert parsed.clusters[0].representative_run == 3
    assert parsed.clusters[0].cluster_size == 2
    assert parsed.rmsd_entries[1].sub_rank == 2
    assert parsed.rmsd_entries[1].run_number == 2
    assert parsed.rmsd_entries[1].cluster_rmsd == 1.1
    assert parsed.rmsd_entries[1].reference_rmsd == 2.02


def test_parse_preserves_analysis_model_energy_state_and_coordinates() -> None:
    conformation = parse_autodock4_dlg(_dlg()).conformations[0]

    assert conformation.model_number == 3
    assert conformation.run_number == 3
    assert conformation.cluster_rank == 1
    assert conformation.cluster_size == 2
    assert conformation.energies.estimated_free_energy_of_binding == -9.28
    assert conformation.energies.vdw_hbond_desolv_energy == -9.75
    assert conformation.estimated_constant is not None
    assert conformation.estimated_constant.kind == "inhibition"
    assert conformation.estimated_constant.unit == "nM"
    assert conformation.state.about == (1.0, 2.0, 3.0)
    assert conformation.state.dihedrals == (-60.0, 120.0)
    assert conformation.atoms[0].source_descriptor == "C1 LIG A 1"
    assert (
        conformation.atoms[0].x,
        conformation.atoms[0].y,
        conformation.atoms[0].z,
    ) == (1.0, 2.0, 3.0)


def test_parse_allows_analysis_model_without_coordinate_records() -> None:
    text = _model(with_atoms=False)

    parsed = parse_autodock4_dlg(text)

    assert parsed.conformations[0].atoms == ()


def test_parser_ignores_prefixed_runtime_docked_models() -> None:
    text = "\n".join(
        (
            "DOCKED: MODEL    1",
            "DOCKED: USER Run = 1",
            "DOCKED: ENDMDL",
            _model(),
        )
    )

    parsed = parse_autodock4_dlg(text)

    assert len(parsed.conformations) == 1
    assert parsed.conformations[0].run_number == 3


def test_parse_preserves_positive_binding_energy_without_constant() -> None:
    conformation = parse_autodock4_dlg(
        _model(binding=1.13, reference_rmsd=51.55)
    ).conformations[0]

    assert conformation.energies.estimated_free_energy_of_binding == 1.13
    assert conformation.estimated_constant is None


def test_parse_supports_source_scientific_notation_in_ranking_rows() -> None:
    text = "\n".join(
        (
            "\tRMSD TABLE",
            "   1    1    1   +1.25e+06     0.00     4.50 RANKING",
        )
    )

    parsed = parse_autodock4_dlg(text)

    assert parsed.rmsd_entries[0].binding_energy == 1.25e6


def test_parser_keeps_cluster_rmsd_distinct_from_reference_rmsd() -> None:
    parsed = parse_autodock4_dlg(_dlg())
    row = parsed.rmsd_entries[1]

    assert row.cluster_rmsd == 1.1
    assert row.reference_rmsd == 2.02


def test_parser_rejects_unterminated_analysis_model() -> None:
    with pytest.raises(AutoDock4DlgParseError, match="missing ENDMDL"):
        parse_autodock4_dlg(_model().removesuffix("\nENDMDL"))


def test_parser_rejects_missing_required_energy_term() -> None:
    text = _model().replace(
        "USER    (3) Torsional Free Energy           =   +2.42 kcal/mol\n",
        "",
    )

    with pytest.raises(AutoDock4DlgParseError, match="torsional_free_energy"):
        parse_autodock4_dlg(text)


def test_parser_rejects_duplicate_run_in_rmsd_table() -> None:
    text = "\n".join(
        (
            "\tRMSD TABLE",
            "   1    1    1      -9.00     0.00     1.00 RANKING",
            "   2    1    1      -8.00     0.00     2.00 RANKING",
        )
    )

    with pytest.raises(AutoDock4DlgParseError, match="duplicate run numbers"):
        parse_autodock4_dlg(text)


def test_parser_rejects_cross_section_cluster_mismatch() -> None:
    text = _dlg().replace("USER    Cluster Rank = 1", "USER    Cluster Rank = 2", 1)

    with pytest.raises(AutoDock4DlgParseError, match="disagrees with RMSD table"):
        parse_autodock4_dlg(text)


def test_parser_rejects_atom_rmsd_inconsistent_with_model_metadata() -> None:
    text = _model().replace("     2.224\n", "     9.999\n", 1)

    with pytest.raises(AutoDock4DlgParseError, match="atom-level RMSD"):
        parse_autodock4_dlg(text)


def test_parsed_records_are_immutable() -> None:
    conformation = parse_autodock4_dlg(_model()).conformations[0]

    with pytest.raises(FrozenInstanceError):
        conformation.run_number = 8  # type: ignore[misc]


def test_parser_rejects_text_without_supported_analysis_records() -> None:
    with pytest.raises(AutoDock4DlgParseError, match="supported analysis result"):
        parse_autodock4_dlg("AutoDock 4.2 Release 4.2.6\n")
