"""Validate Meeko's processed and padded terminal graphs against exported atoms."""

from math import dist, isfinite
from typing import Callable, Protocol, TypedDict, cast

from rdkit.Chem import rdMolInterchange
from rdkit.Chem.rdchem import Atom, Mol

from pyedel.prep.contracts import TerminalChemistry


class _Point(Protocol):
    x: float
    y: float
    z: float


class _SetupAtom(TypedDict):
    index: int
    is_ignore: bool
    atom_type: str
    coord: list[float]
    charge: float


class TerminalMonomer(TypedDict):
    atom_name: list[str]
    residue_template_key: str
    rdkit_mol: str
    padded_mol: str
    molsetup_mapidx: dict[str, int]
    molsetup: dict[str, list[_SetupAtom]]


def _molecule(payload: str) -> Mol:
    parse = cast(
        Callable[[str], tuple[Mol, ...]], getattr(rdMolInterchange, "JSONToMols")
    )
    (molecule,) = parse(payload)
    return molecule


def _graph_atom(monomer: TerminalMonomer, name: str) -> tuple[Mol, Atom, Mol, Atom]:
    processed = _molecule(monomer["rdkit_mol"])
    padded = _molecule(monomer["padded_mol"])
    index = monomer["atom_name"].index(name)
    (pad_index,) = (
        int(key) for key, value in monomer["molsetup_mapidx"].items() if value == index
    )
    return (
        processed,
        processed.GetAtomWithIdx(index),
        padded,
        padded.GetAtomWithIdx(pad_index),
    )


def _position(mol: Mol, atom: Atom) -> tuple[float, float, float]:
    get_position = cast(
        Callable[[int], _Point], getattr(mol.GetConformer(), "GetAtomPosition")
    )
    point = get_position(atom.GetIdx())
    return point.x, point.y, point.z


def _neighbors(atom: Atom) -> tuple[Atom, ...]:
    get_neighbors = cast(Callable[[], tuple[Atom, ...]], getattr(atom, "GetNeighbors"))
    return get_neighbors()


def _has_padding_link(
    monomer: TerminalMonomer,
    padded: Mol,
    center: Atom,
    element: int,
    partner: tuple[float, float, float],
) -> bool:
    return (
        sum(
            n.GetAtomicNum() == element
            and str(n.GetIdx()) not in monomer["molsetup_mapidx"]
            and abs(
                padded.GetBondBetweenAtoms(
                    center.GetIdx(), n.GetIdx()
                ).GetBondTypeAsDouble()
                - 1.0
            )
            == 0
            and dist(_position(padded, n), partner) <= 0.001
            for n in _neighbors(center)
        )
        == 1
    )


def validate_terminal_backend(
    declaration: TerminalChemistry,
    monomers: dict[str, TerminalMonomer],
    templates: dict[str, str],
    pdbqt: tuple[dict[str, object], ...],
) -> None:
    """Fail closed on native terminal identity, chemical graph or export mismatch."""
    sites = {declaration.n_site, declaration.c_site}
    cap = declaration.acetyl_cap
    if cap is not None:
        sites.add(cap)
    for site in sorted(sites, key=lambda key: key.label):
        monomer = monomers[site.label]
        if monomer["residue_template_key"] != templates[site.label]:
            raise ValueError(f"terminal backend template mismatch at {site.label}")
        atom_rows = tuple(
            a
            for a in pdbqt
            if (a["chain"], a["resseq"], a["icode"])
            == (site.chain, site.resseq, site.icode)
        )
        actual = {str(a["name"]): a for a in atom_rows}
        exported = tuple(a for a in monomer["molsetup"]["atoms"] if not a["is_ignore"])
        setup = {
            monomer["atom_name"][monomer["molsetup_mapidx"][str(a["index"])]]: a
            for a in exported
        }
        if (
            not setup
            or actual.keys() != setup.keys()
            or len(actual) != len(atom_rows)
            or len(setup) != len(exported)
        ):
            raise ValueError(
                f"terminal backend atom inventory mismatch at {site.label}"
            )
        for name, atom in actual.items():
            native = setup[name]
            coord = tuple(cast(float, atom[axis]) for axis in "xyz")
            charge = cast(float, atom["charge"])
            if (
                atom["atom_type"] != native["atom_type"]
                or not all(
                    map(isfinite, (*coord, *native["coord"], charge, native["charge"]))
                )
                or abs(charge - native["charge"]) > 0.0005
                or any(
                    abs(x - y) > 0.000501
                    for x, y in zip(coord, native["coord"], strict=True)
                )
            ):
                raise ValueError(
                    f"terminal backend PDBQT correspondence mismatch at {site.label}:{name}"
                )
    n = monomers[declaration.n_site.label]
    nm, na, np, npa = _graph_atom(n, "N")
    expected_charge, expected_h = (1, 3) if cap is None else (0, 1)
    if (
        na.GetAtomicNum() != 7
        or na.GetFormalCharge() != expected_charge
        or npa.GetFormalCharge() != expected_charge
        or sum(a.GetAtomicNum() == 1 for a in _neighbors(npa)) != expected_h
    ):
        raise ValueError("terminal backend N charge or hydrogen state mismatch")
    c = monomers[declaration.c_site.label]
    cm, ca, _, _ = _graph_atom(c, "C")
    oxygens = [cm.GetAtomWithIdx(c["atom_name"].index(name)) for name in ("O", "OXT")]
    if (
        ca.GetAtomicNum() != 6
        or ca.GetFormalCharge() != 0
        or any(
            a.GetAtomicNum() != 8 or a.GetTotalNumHs(includeNeighbors=True)
            for a in oxygens
        )
        or sorted(
            (
                a.GetFormalCharge(),
                cm.GetBondBetweenAtoms(a.GetIdx(), ca.GetIdx()).GetBondTypeAsDouble(),
            )
            for a in oxygens
        )
        != [(-1, 1.0), (0, 2.0)]
    ):
        raise ValueError("terminal backend free carboxylate state mismatch")
    if cap is not None:
        ace = monomers[cap.label]
        am, ac, ap, apa = _graph_atom(ace, "C")
        if (
            ac.GetAtomicNum() != 6
            or any(a.GetFormalCharge() != 0 for a in am.GetAtoms())
            or not _has_padding_link(ace, ap, apa, 7, _position(nm, na))
            or not _has_padding_link(n, np, npa, 6, _position(am, ac))
        ):
            raise ValueError("terminal backend reciprocal ACE–N linkage mismatch")
