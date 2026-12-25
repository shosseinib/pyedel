"""Donor-supported acetylation of one audited peptide witness."""

from dataclasses import dataclass
from math import dist, isfinite
from typing import Final

from pyedel.prep.contracts import AtomRecord, ResidueKey

Point = tuple[float, float, float]
METHYL_C_BOND_A: Final[float] = 1.50


class GeometryError(ValueError):
    """The selected donor cannot define a supported acetyl cap."""


def _checked(point: Point) -> Point:
    if len(point) != 3 or not all(isfinite(x) for x in point):
        raise GeometryError("expected three finite coordinates")
    return point


@dataclass(frozen=True, slots=True)
class DonorCap:
    carbonyl_c: Point
    carbonyl_o: Point
    methyl_c: Point


def construct_from_donor(*, c: Point, o: Point, ca: Point) -> DonorCap:
    """Copy Met C/O and project CH3 along Met C to CA, as in the archived pilot."""
    c, o, ca = map(_checked, (c, o, ca))
    length = dist(c, ca)
    if length <= 1e-8 or not isfinite(length):
        raise GeometryError("degenerate C-to-CA donor vector")
    if dist(c, o) <= 1e-8:
        raise GeometryError("degenerate C-to-O donor vector")
    p = tuple(
        x + METHYL_C_BOND_A * (y - x) / length for x, y in zip(c, ca, strict=True)
    )
    return DonorCap(c, o, _checked((p[0], p[1], p[2])))


@dataclass(frozen=True, slots=True)
class DonorAcetylation:
    """Unchanged mature rows, new cap atoms, and positional donor atom IDs."""

    retained: tuple[tuple[str, AtomRecord], ...]
    cap_atoms: tuple[AtomRecord, AtomRecord, AtomRecord]
    donor_atom_ids: tuple[str, str, str]


def _point(atom: AtomRecord) -> Point:
    return atom.x, atom.y, atom.z


def construct_donor_acetylation(
    selected_atoms: tuple[tuple[str, AtomRecord], ...],
    *,
    donor: ResidueKey,
    n_site: ResidueKey,
    polymer_neighbors: tuple[tuple[ResidueKey, ResidueKey], ...],
) -> DonorAcetylation:
    """Replace a selected leading MET with modeled ACE at the same residue key.

    The caller supplies the hash-bound selected witness and its audited directed
    polymer edges. The existing altloc and terminal checks apply to the output.
    """
    if donor == n_site or (donor, n_site) not in polymer_neighbors:
        raise GeometryError("missing audited donor-to-N-terminal peptide edge")
    if {atom.chain for _, atom in selected_atoms} != {donor.chain}:
        raise GeometryError("acetylation requires one audited chain")
    if len({atom_id for atom_id, _ in selected_atoms}) != len(selected_atoms):
        raise GeometryError("duplicate selected atom IDs")
    residues = tuple(dict.fromkeys(atom.residue for _, atom in selected_atoms))
    if residues[:2] != (donor, n_site):
        raise GeometryError("donor and acceptor must lead the selected chain")
    donor_rows = tuple(
        (atom_id, atom) for atom_id, atom in selected_atoms if atom.residue == donor
    )
    if {atom.resname for _, atom in donor_rows} != {"MET"}:
        raise GeometryError("selected donor must be MET")
    lookup = {atom.name: (atom_id, atom) for atom_id, atom in donor_rows}
    if len(lookup) != len(donor_rows):
        raise GeometryError("duplicate donor atom names")
    required = (("C", "C"), ("O", "O"), ("CA", "C"))
    if any(
        name not in lookup
        or lookup[name][1].element != element
        or not lookup[name][1].occupancy > 0
        for name, element in required
    ):
        raise GeometryError("missing or invalid donor backbone atom")
    c_id, c = lookup["C"]
    o_id, o = lookup["O"]
    ca_id, ca = lookup["CA"]
    nitrogen = tuple(
        atom
        for _, atom in selected_atoms
        if atom.residue == n_site and atom.name == "N"
    )
    if (
        len(nitrogen) != 1
        or nitrogen[0].element != "N"
        or not nitrogen[0].occupancy > 0
        or not 1.0 <= dist(_point(c), _point(nitrogen[0])) <= 2.5
    ):
        raise GeometryError("invalid donor-to-acceptor peptide endpoints")

    cap = construct_from_donor(c=_point(c), o=_point(o), ca=_point(ca))

    def modeled(name: str, element: str, xyz: Point) -> AtomRecord:
        return AtomRecord(
            chain=donor.chain,
            resseq=donor.resseq,
            icode=donor.icode,
            resname="ACE",
            name=name,
            element=element,
            x=xyz[0],
            y=xyz[1],
            z=xyz[2],
            bfactor=None,
        )

    return DonorAcetylation(
        retained=tuple(row for row in selected_atoms if row[1].residue != donor),
        cap_atoms=(
            modeled("C", "C", cap.carbonyl_c),
            modeled("O", "O", cap.carbonyl_o),
            modeled("CH3", "C", cap.methyl_c),
        ),
        donor_atom_ids=(c_id, o_id, ca_id),
    )
