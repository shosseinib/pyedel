"""Tests for deterministic ATP-site distance and contact geometry."""

import math
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from numpy.typing import NDArray

from pyedel.docking.poses import (
    CoordinateFrameIdentity,
    PoseAtomCoordinate,
    PoseGeometry,
)
from pyedel.features.atp_site_geometry import (
    ATP_SITE_RESIDUES,
    DEFAULT_CONTACT_CUTOFF_ANGSTROM,
    HINGE_RESIDUES,
    AtpSiteGeometryError,
    ReceptorSiteGeometry,
    ResidueKey,
    SiteResidueSelection,
    load_receptor_site_geometry,
    measure_pose_site_geometry,
)
from tools.testing import approx


_RESIDUE_TEMPLATE = (
    ("LYS", 33),
    ("GLU", 51),
    ("PHE", 80),
    ("GLU", 81),
    ("PHE", 82),
    ("LEU", 83),
    ("HIS", 84),
    ("GLN", 85),
    ("ASP", 86),
    ("ASP", 145),
)


def _pdbqt_line(
    *,
    serial: int,
    atom_name: str,
    residue_name: str,
    chain_id: str,
    residue_number: int,
    x: float,
    y: float,
    z: float,
    atom_type: str,
) -> str:
    return (
        f"ATOM  {serial:5d} {atom_name:<4s} {residue_name:>3s} {chain_id:1s}"
        f"{residue_number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}"
        f"  1.00  0.00    +0.000 {atom_type:<2s}"
    )


def _receptor_text(
    *,
    extra_hydrogen: bool = True,
    drop: tuple[str, int] | None = None,
    chain_id: str = "A",
) -> str:
    lines: list[str] = []
    serial = 1
    for index, (residue_name, residue_number) in enumerate(_RESIDUE_TEMPLATE):
        if drop is not None and (residue_name, residue_number) == drop:
            continue
        base = float(index) * 10.0
        lines.append(
            _pdbqt_line(
                serial=serial,
                atom_name="CA",
                residue_name=residue_name,
                chain_id=chain_id,
                residue_number=residue_number,
                x=base,
                y=0.0,
                z=0.0,
                atom_type="C",
            )
        )
        serial += 1
        lines.append(
            _pdbqt_line(
                serial=serial,
                atom_name="N",
                residue_name=residue_name,
                chain_id=chain_id,
                residue_number=residue_number,
                x=base,
                y=1.0,
                z=0.0,
                atom_type="N",
            )
        )
        serial += 1
        if extra_hydrogen:
            lines.append(
                _pdbqt_line(
                    serial=serial,
                    atom_name="H",
                    residue_name=residue_name,
                    chain_id=chain_id,
                    residue_number=residue_number,
                    x=base,
                    y=0.0,
                    z=9.0,
                    atom_type="HD",
                )
            )
            serial += 1
    lines.append(
        _pdbqt_line(
            serial=serial,
            atom_name="CA",
            residue_name="ALA",
            chain_id=chain_id,
            residue_number=200,
            x=99.0,
            y=99.0,
            z=99.0,
            atom_type="C",
        )
    )
    return "\n".join(lines) + "\n"


def _write_receptor(
    path: Path,
    *,
    extra_hydrogen: bool = True,
    drop: tuple[str, int] | None = None,
    chain_id: str = "A",
) -> Path:
    path.write_text(
        _receptor_text(
            extra_hydrogen=extra_hydrogen,
            drop=drop,
            chain_id=chain_id,
        ),
        encoding="utf-8",
    )
    return path


def _geometry(
    *,
    atoms: tuple[tuple[int, float, float, float], ...],
) -> PoseGeometry:
    return PoseGeometry(
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_900001"),
        atoms=tuple(
            PoseAtomCoordinate(
                local_atom_index=index,
                atomic_number=atomic_number,
                x=x,
                y=y,
                z=z,
            )
            for index, (atomic_number, x, y, z) in enumerate(atoms, start=1)
        ),
    )


@pytest.fixture()
def receptor(tmp_path: Path) -> ReceptorSiteGeometry:
    path = _write_receptor(tmp_path / "receptor.pdbqt")
    return load_receptor_site_geometry(receptor_id="1TESTA", path=path)


def test_residue_sets_match_the_signed_contract() -> None:
    assert tuple(residue.label for residue in ATP_SITE_RESIDUES) == (
        "LYS33",
        "GLU51",
        "PHE80",
        "PHE82",
        "LEU83",
        "ASP145",
    )
    assert tuple(residue.label for residue in HINGE_RESIDUES) == (
        "GLU81",
        "PHE82",
        "LEU83",
        "HIS84",
        "GLN85",
        "ASP86",
    )
    assert DEFAULT_CONTACT_CUTOFF_ANGSTROM == 4.0


def test_loader_restricts_atoms_to_the_declared_residue_sets(
    receptor: ReceptorSiteGeometry,
) -> None:
    assert receptor.site_atom_count == 2 * len(ATP_SITE_RESIDUES)
    assert receptor.hinge_atom_count == 2 * len(HINGE_RESIDUES)
    assert receptor.chain_ids == ("A",)
    assert receptor.site_coordinates.shape == (receptor.site_atom_count, 3)
    # Extra residue ALA200 at 99 A and all hydrogens must be excluded.
    assert receptor.site_coordinates.max() < 99.0


def test_loader_fails_closed_on_a_missing_required_residue(tmp_path: Path) -> None:
    path = _write_receptor(tmp_path / "receptor.pdbqt", drop=("HIS", 84))
    with pytest.raises(AtpSiteGeometryError, match="HIS84"):
        load_receptor_site_geometry(receptor_id="1TESTA", path=path)


def test_multichain_requires_explicit_selection_and_never_mixes_chains(
    tmp_path: Path,
) -> None:
    path = tmp_path / "multichain.pdbqt"
    # Each chain carries residue numbers present on the other chain.
    path.write_text(
        _receptor_text(chain_id="A") + _receptor_text(chain_id="B"),
        encoding="utf-8",
    )
    with pytest.raises(AtpSiteGeometryError, match="multi-chain"):
        load_receptor_site_geometry(receptor_id="1TESTA", path=path)
    receptor = load_receptor_site_geometry(
        receptor_id="1TESTB", path=path, chain_id="B"
    )
    assert receptor.chain_ids == ("B",)
    assert receptor.site_atom_count == 2 * len(ATP_SITE_RESIDUES)


def test_custom_residue_sets_do_not_require_cdk2_numbering(tmp_path: Path) -> None:
    path = _write_receptor(tmp_path / "custom.pdbqt")
    selection = SiteResidueSelection(
        site=(ResidueKey(residue_name="ALA", residue_number=200),),
        hinge=(ResidueKey(residue_name="LYS", residue_number=33),),
    )
    receptor = load_receptor_site_geometry(
        receptor_id="OTHER", path=path, selection=selection
    )
    assert receptor.site_atom_count == 1
    assert receptor.hinge_atom_count == 2


def test_coordinate_arrays_are_deeply_immutable(receptor: ReceptorSiteGeometry) -> None:
    assert not receptor.site_coordinates.flags.writeable
    with pytest.raises(ValueError):
        receptor.site_coordinates[0, 0] = 999.0
    with pytest.raises(ValueError):
        receptor.site_coordinates.setflags(write=True)


def test_coordinate_frame_mismatch_fails_closed(tmp_path: Path) -> None:
    receptor = load_receptor_site_geometry(
        receptor_id="1TESTA",
        path=_write_receptor(tmp_path / "frame.pdbqt"),
        coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_900002"),
    )
    with pytest.raises(AtpSiteGeometryError, match="coordinate frames differ"):
        measure_pose_site_geometry(
            geometry=_geometry(atoms=((6, 1.0, 0.0, 0.0),)),
            receptor=receptor,
        )


def test_loader_verifies_the_declared_checksum(tmp_path: Path) -> None:
    path = _write_receptor(tmp_path / "receptor.pdbqt")
    with pytest.raises(AtpSiteGeometryError, match="checksum mismatch"):
        load_receptor_site_geometry(
            receptor_id="1TESTA",
            path=path,
            expected_sha256="0" * 64,
        )


def test_loader_rejects_a_missing_file(tmp_path: Path) -> None:
    with pytest.raises(AtpSiteGeometryError, match="does not exist"):
        load_receptor_site_geometry(
            receptor_id="1TESTA",
            path=tmp_path / "absent.pdbqt",
        )


def test_hand_computable_distance_and_contact_pairs(
    receptor: ReceptorSiteGeometry,
) -> None:
    # LYS33 heavy atoms sit at (0, 0, 0) and (0, 1, 0).
    geometry = _geometry(atoms=((6, 0.0, 5.0, 0.0),))
    measurement = measure_pose_site_geometry(geometry=geometry, receptor=receptor)
    assert measurement.d_min_site == approx(4.0)
    # Only the (0, 1, 0) atom is within the cutoff; (0, 0, 0) is 5.0 A away.
    assert measurement.contact_pairs_site == 1
    assert measurement.ligand_heavy_atom_count == 1
    assert measurement.receptor_site_atom_count == 12


def test_contact_pairs_count_atom_pairs_not_atoms_or_residues(
    receptor: ReceptorSiteGeometry,
) -> None:
    # One counted pair per ligand atom: (0,5,0)-(0,1,0) and (0,-4,0)-(0,0,0).
    geometry = _geometry(
        atoms=((6, 0.0, 5.0, 0.0), (6, 0.0, -4.0, 0.0)),
    )
    measurement = measure_pose_site_geometry(geometry=geometry, receptor=receptor)
    assert measurement.contact_pairs_site == 2
    assert measurement.d_min_site == approx(4.0)
    assert measurement.ligand_heavy_atom_count == 2


def test_cutoff_is_inclusive_at_four_angstrom(
    receptor: ReceptorSiteGeometry,
) -> None:
    # LYS33 heavy atoms sit at (0, 0, 0) and (0, 1, 0).
    at_cutoff = measure_pose_site_geometry(
        geometry=_geometry(atoms=((6, 0.0, 4.0, 0.0),)),
        receptor=receptor,
    )
    beyond_cutoff = measure_pose_site_geometry(
        geometry=_geometry(atoms=((6, 0.0, 4.000001, 0.0),)),
        receptor=receptor,
    )
    assert at_cutoff.contact_pairs_site == 2
    assert beyond_cutoff.contact_pairs_site == 1
    assert at_cutoff.d_min_site == approx(3.0)
    assert beyond_cutoff.d_min_site == approx(3.000001)


def test_hydrogen_atoms_do_not_contribute(receptor: ReceptorSiteGeometry) -> None:
    heavy_only = measure_pose_site_geometry(
        geometry=_geometry(atoms=((6, 0.0, 8.0, 0.0),)),
        receptor=receptor,
    )
    with_hydrogen = measure_pose_site_geometry(
        geometry=_geometry(
            atoms=((6, 0.0, 8.0, 0.0), (1, 0.0, 1.5, 0.0)),
        ),
        receptor=receptor,
    )
    assert with_hydrogen.d_min_site == heavy_only.d_min_site
    assert with_hydrogen.contact_pairs_site == heavy_only.contact_pairs_site
    assert with_hydrogen.ligand_heavy_atom_count == 1


def test_atom_order_does_not_change_the_result(
    receptor: ReceptorSiteGeometry,
) -> None:
    first = measure_pose_site_geometry(
        geometry=_geometry(
            atoms=((6, 0.0, 5.0, 0.0), (7, 0.0, 6.0, 0.0)),
        ),
        receptor=receptor,
    )
    second = measure_pose_site_geometry(
        geometry=_geometry(
            atoms=((7, 0.0, 6.0, 0.0), (6, 0.0, 5.0, 0.0)),
        ),
        receptor=receptor,
    )
    assert first == second


def test_rigid_translation_of_pose_and_receptor_preserves_the_measurement(
    tmp_path: Path,
) -> None:
    original = load_receptor_site_geometry(
        receptor_id="1TESTA",
        path=_write_receptor(tmp_path / "a.pdbqt"),
    )
    shifted_lines: list[str] = []
    for line in _receptor_text().splitlines():
        x = float(line[30:38]) + 10.0
        shifted_lines.append(line[:30] + f"{x:8.3f}" + line[38:])
    shifted_path = tmp_path / "b.pdbqt"
    shifted_path.write_text("\n".join(shifted_lines) + "\n", encoding="utf-8")
    shifted = load_receptor_site_geometry(
        receptor_id="1TESTB",
        path=shifted_path,
    )

    base = measure_pose_site_geometry(
        geometry=_geometry(atoms=((6, 0.0, 5.0, 0.0),)),
        receptor=original,
    )
    translated = measure_pose_site_geometry(
        geometry=_geometry(atoms=((6, 10.0, 5.0, 0.0),)),
        receptor=shifted,
    )
    assert translated.d_min_site == approx(base.d_min_site, abs=1e-9)
    assert translated.contact_pairs_site == base.contact_pairs_site
    assert translated.d_min_hinge == approx(base.d_min_hinge, abs=1e-9)


def test_measured_zero_contact_is_a_value_not_missingness(
    receptor: ReceptorSiteGeometry,
) -> None:
    measurement = measure_pose_site_geometry(
        geometry=_geometry(atoms=((6, 500.0, 500.0, 500.0),)),
        receptor=receptor,
    )
    assert measurement.contact_pairs_site == 0
    assert measurement.contact_pairs_hinge == 0
    assert math.isfinite(measurement.d_min_site)
    assert measurement.d_min_site > 400.0


def test_pose_without_heavy_atoms_is_rejected(receptor: ReceptorSiteGeometry) -> None:
    with pytest.raises(AtpSiteGeometryError, match="heavy atoms"):
        measure_pose_site_geometry(
            geometry=_geometry(atoms=((1, 0.0, 0.0, 0.0),)),
            receptor=receptor,
        )


def test_pose_geometry_already_rejects_non_finite_coordinates() -> None:
    # PoseGeometry validates finiteness upstream; the descriptor relies on it and
    # keeps an additional defensive check for receptor-supplied arrays.
    with pytest.raises(ValueError, match="finite"):
        PoseGeometry(
            coordinate_frame=CoordinateFrameIdentity(frame_id="CFRAME_900002"),
            atoms=(
                PoseAtomCoordinate(
                    local_atom_index=1,
                    atomic_number=6,
                    x=float("nan"),
                    y=0.0,
                    z=0.0,
                ),
            ),
        )


def test_receptor_geometry_rejects_inconsistent_coordinate_blocks(
    receptor: ReceptorSiteGeometry,
) -> None:
    with pytest.raises(ValueError, match="row count"):
        ReceptorSiteGeometry(
            receptor_id=receptor.receptor_id,
            source_sha256=receptor.source_sha256,
            chain_ids=receptor.chain_ids,
            site_atom_count=receptor.site_atom_count + 1,
            hinge_atom_count=receptor.hinge_atom_count,
            site_coordinates=receptor.site_coordinates,
            hinge_coordinates=receptor.hinge_coordinates,
        )
    with pytest.raises(ValueError, match="float64"):
        ReceptorSiteGeometry(
            receptor_id=receptor.receptor_id,
            source_sha256=receptor.source_sha256,
            chain_ids=receptor.chain_ids,
            site_atom_count=receptor.site_atom_count,
            hinge_atom_count=receptor.hinge_atom_count,
            site_coordinates=cast(
                NDArray[np.float64],
                np.zeros((receptor.site_atom_count, 3), dtype=np.float32),
            ),
            hinge_coordinates=receptor.hinge_coordinates,
        )


def test_residue_key_retains_runtime_type_validation() -> None:
    with pytest.raises(ValueError, match="residue_name must be a string"):
        ResidueKey(residue_name=cast(str, 33), residue_number=33)
    with pytest.raises(ValueError, match="residue_number must be an integer"):
        ResidueKey(residue_name="LYS", residue_number=cast(int, "33"))
    with pytest.raises(ValueError, match="residue_number must be an integer"):
        ResidueKey(residue_name="LYS", residue_number=True)
