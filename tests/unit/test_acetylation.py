from dataclasses import FrozenInstanceError
from math import dist, isclose
import pytest
from pyedel.prep.acetylation import GeometryError, Point, construct_from_donor


def test_copy_and_project():
    cap = construct_from_donor(c=(1.0, 2.0, 3.0), o=(1.0, 3.2, 3.0), ca=(3.0, 2.0, 3.0))
    assert cap.carbonyl_c == (1.0, 2.0, 3.0) and cap.carbonyl_o == (1.0, 3.2, 3.0)
    assert cap.methyl_c == (2.5, 2.0, 3.0)
    assert isclose(dist(cap.carbonyl_c, cap.methyl_c), 1.50)
    with pytest.raises(FrozenInstanceError):
        setattr(cap, "methyl_c", (0.0, 0.0, 0.0))


def test_rigid_equivariance():
    def move(p: Point) -> Point:
        return (-p[1] + 4, p[0] + 2, p[2] - 7)

    a = (1.0, 2.0, 3.0)
    b = (2.0, 3.0, 5.0)
    d = (4.0, 3.0, 2.0)
    cap = construct_from_donor(c=a, o=b, ca=d)
    moved = construct_from_donor(c=move(a), o=move(b), ca=move(d))
    assert dist(moved.methyl_c, move(cap.methyl_c)) < 1e-12
    assert moved.carbonyl_c == move(a) and moved.carbonyl_o == move(b)


@pytest.mark.parametrize(
    "c,o,ca",
    [
        ((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
        ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0)),
        ((0.0, 0.0, float("nan")), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
        ((0.0, 0.0, 0.0), (1.0, float("inf"), 0.0), (0.0, 1.0, 0.0)),
    ],
)
def test_invalid(c: Point, o: Point, ca: Point):
    with pytest.raises(GeometryError):
        construct_from_donor(c=c, o=o, ca=ca)


def test_selected_methionine_replacement():
    from pyedel.prep import AtomRecord, ResidueKey, construct_donor_acetylation

    donor = ResidueKey(chain="A", resseq=42)
    acceptor = ResidueKey(chain="A", resseq=43)

    def atom(site: ResidueKey, name: str, element: str, point: Point) -> AtomRecord:
        return AtomRecord(
            chain=site.chain,
            resseq=site.resseq,
            name=name,
            element=element,
            resname="MET" if site == donor else "CYS",
            x=point[0],
            y=point[1],
            z=point[2],
        )

    rows = (
        ("10", atom(donor, "C", "C", (0, 0, 0))),
        ("11", atom(donor, "O", "O", (0, 1, 0))),
        ("12", atom(donor, "CA", "C", (2, 0, 0))),
        ("13", atom(acceptor, "N", "N", (-1.33, 0, 0))),
    )
    kwargs = {"donor": donor, "n_site": acceptor}
    result = construct_donor_acetylation(
        rows,
        donor=donor,
        n_site=acceptor,
        polymer_neighbors=((donor, acceptor),),
    )
    assert result.retained == rows[3:]
    assert result.donor_atom_ids == ("10", "11", "12")
    assert tuple(a.name for a in result.cap_atoms) == ("C", "O", "CH3")
    assert all(a.residue == donor and a.bfactor is None for a in result.cap_atoms)
    with pytest.raises(GeometryError, match="missing audited"):
        construct_donor_acetylation(rows, polymer_neighbors=(), **kwargs)
    with pytest.raises(GeometryError, match="missing or invalid"):
        construct_donor_acetylation(
            rows[1:], polymer_neighbors=((donor, acceptor),), **kwargs
        )
