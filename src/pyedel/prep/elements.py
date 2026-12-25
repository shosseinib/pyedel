"""AutoDock atom-type to element mapping shared by the preparation adapters."""

from __future__ import annotations


__all__ = ["AD4_TYPE_ELEMENT", "element_from_ad4_type"]


AD4_TYPE_ELEMENT: dict[str, str] = {
    "C": "C",
    "A": "C",
    "N": "N",
    "NA": "N",
    "OA": "O",
    "S": "S",
    "SA": "S",
    "P": "P",
    "HD": "H",
    "H": "H",
    "F": "F",
    "Cl": "Cl",
    "Br": "Br",
    "I": "I",
    "Mg": "Mg",
    "Mn": "Mn",
    "Fe": "Fe",
    "Zn": "Zn",
    "Ca": "Ca",
    "CG0": "C",
    "CG1": "C",
    "CG2": "C",
    "CG3": "C",
    "G0": "G",
    "G1": "G",
    "G2": "G",
    "G3": "G",
}


def element_from_ad4_type(atom_type: str, name: str) -> str:
    """Return the element for one AutoDock atom type.

    Raises:
        ValueError: for an unknown type, so an unassigned atom cannot pass.
    """
    try:
        return AD4_TYPE_ELEMENT[atom_type]
    except KeyError as error:
        raise ValueError(
            f"unsupported AutoDock atom type {atom_type!r} for {name}"
        ) from error
