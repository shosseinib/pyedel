"""Read hash-bound derivative coordinates with exact atom-site identities."""

import gzip
from pathlib import Path
from typing import Callable, Protocol, cast

import gemmi

from pyedel.prep.contracts import AtomRecord, QualifiedReceptorInput
from pyedel.prep.provenance import file_sha256


class _CategoryReader(Protocol):
    def get_mmcif_category(self, name: str, *, raw: bool) -> dict[str, list[str]]: ...


def read_qualified_atoms(
    path: Path, chain: str, qualified: QualifiedReceptorInput
) -> tuple[tuple[str, AtomRecord], ...]:
    for file, digest in (
        (Path(qualified.raw_path), qualified.raw_sha256),
        (Path(qualified.parent_path), qualified.parent_sha256),
        (path, qualified.derivative_sha256),
    ):
        if file_sha256(file) != digest:
            raise ValueError(f"qualified input SHA-256 mismatch: {file}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        parse = cast(Callable[[str], gemmi.cif.Document], gemmi.cif.read_string)
        block = cast(_CategoryReader, parse(handle.read()).sole_block())
    table = block.get_mmcif_category("_atom_site.", raw=True)

    def optional(value: str) -> str:
        return "" if value in (".", "?") else value

    output: list[tuple[str, AtomRecord]] = []
    for values in zip(*table.values(), strict=True):
        r = dict(zip(table, values, strict=True))
        if r["auth_asym_id"] != chain or r["pdbx_PDB_model_num"] != "1":
            continue
        if r["label_comp_id"] in {"HOH", "WAT", "DOD"}:
            continue
        atom_id = r["id"]
        b = r["B_iso_or_equiv"]
        if atom_id in qualified.unknown_b_atom_ids:
            # An explicit modeled metadata declaration can invalidate a
            # historical numeric placeholder on the immutable derivative.
            beta = None
        elif not optional(b):
            raise ValueError(f"undeclared unknown B factor for atom {atom_id}")
        else:
            beta = float(b)
        output.append(
            (
                atom_id,
                AtomRecord(
                    chain=chain,
                    resseq=int(r["auth_seq_id"]),
                    resname=r["auth_comp_id"],
                    name=r["auth_atom_id"],
                    element=r["type_symbol"],
                    icode=optional(r["pdbx_PDB_ins_code"]),
                    altloc=optional(r["label_alt_id"]),
                    occupancy=float(r["occupancy"]),
                    bfactor=beta,
                    x=float(r["Cartn_x"]),
                    y=float(r["Cartn_y"]),
                    z=float(r["Cartn_z"]),
                ),
            )
        )
    if not output or len({i for i, _ in output}) != len(output):
        raise ValueError("qualified derivative has empty or duplicate atom IDs")
    return tuple(output)
