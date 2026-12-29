"""Host AtomArray bond identity and provenance shared by framework readers."""

from functools import cache
from itertools import product

import biotite.structure as struc
import numpy as np

from tmol_core.chemical import _metal_table

INFERRED_POLYMER_BOND = "_tmol_inferred_polymer_bond"
FORMAL_CHARGE_SPECIFIED = "tmol_formal_charge_specified"
METAL_ORIGIN = "tmol_metal_origin"
EXPLICIT_TERMINI = "tmol_explicit_termini"  # lower=1, upper=2
PROTONATION_VARIANT = "tmol_protonation_variant"  # per atom, -1 if unset

_COORD = struc.BondType.COORDINATION


def _case_variants(table) -> frozenset[str]:
    return frozenset(
        "".join(combo)
        for ion in table["ions"]
        for combo in product(*((c.lower(), c.upper()) for c in str(ion["element"])))
    )


@cache
def _default_metal_symbols() -> frozenset[str]:
    return _case_variants(_metal_table())


def _canonical_indices(length, valid_atom_mask, valid_atom_inds):
    out = np.full(length, -1, dtype=np.int64)
    out[valid_atom_mask] = valid_atom_inds
    return out


def template_array(structure):
    """The single AtomArray whose bond table describes every model."""
    return structure[0] if isinstance(structure, struc.AtomArrayStack) else structure


def is_metal(structure, table=None) -> np.ndarray:
    """Per atom, whether its element is one the metal table coordinates."""
    metals = _default_metal_symbols() if table is None else _case_variants(table)
    elems = structure.element
    elem_list = elems.tolist() if isinstance(elems, np.ndarray) else elems
    return np.fromiter(
        map(metals.__contains__, elem_list), dtype=bool, count=len(elem_list)
    )


def metal_coordination_bond_mask(structure):
    """Which bond rows are metal coordination: typed COORDINATION (CIF metalc), or from
    a metal to another residue (PDB CONECT)."""
    bonds = structure.bonds.as_array()
    if not len(bonds):
        return bonds, np.zeros(0, dtype=bool)
    template = template_array(structure)
    coordination = bonds[:, 2] == _COORD
    metal_atom = is_metal(template)
    if not metal_atom.any():
        return bonds, coordination
    touches_metal = metal_atom[bonds[:, 0]] | metal_atom[bonds[:, 1]]
    if not touches_metal.any():
        return bonds, coordination
    starts = struc.get_residue_starts(template)
    idx = np.flatnonzero(touches_metal)
    crosses = np.searchsorted(starts, bonds[idx, 0], side="right") != np.searchsorted(
        starts, bonds[idx, 1], side="right"
    )
    coordination[idx[crosses]] = True
    return bonds, coordination


def with_metal_coordination_typed(structure):
    """Type every metal coordination bond COORDINATION, however it was read."""
    if structure.bonds is None or not is_metal(template_array(structure)).any():
        return structure
    bonds, coordination = metal_coordination_bond_mask(structure)
    untyped = coordination & (bonds[:, 2] != _COORD)
    if not untyped.any():
        return structure
    structure = structure.copy()
    bonds = bonds.copy()
    bonds[untyped, 2] = _COORD
    structure.bonds = struc.BondList(template_array(structure).array_length(), bonds)
    return structure


def metal_coordination_from_biotite(
    array, atom_res_inds, valid_atom_mask, valid_atom_inds
):
    """(metal, -1, donor, donor atom) for each declared metal bond."""
    if array.bonds is None:
        return np.zeros((0, 4), dtype=np.int64)
    bonds = array.bonds.as_array()
    declared = bonds[bonds[:, 2] == _COORD]
    if not len(declared):
        return np.zeros((0, 4), dtype=np.int64)
    canonical = _canonical_indices(
        array.array_length(), valid_atom_mask, valid_atom_inds
    )
    metal_atom = is_metal(array)
    rows = set()
    for a1, a2, _ in declared:
        if metal_atom[a2] and not metal_atom[a1]:
            a1, a2 = a2, a1
        if not metal_atom[a1] or metal_atom[a2]:
            continue
        metal, donor, donor_atom = (
            int(atom_res_inds[a1]),
            int(atom_res_inds[a2]),
            int(canonical[a2]),
        )
        if metal != donor and donor_atom >= 0:
            rows.add((metal, -1, donor, donor_atom))
    del canonical, metal_atom
    rows = sorted(rows)
    return np.array(rows, dtype=np.int64).reshape(-1, 4)


def covalent_bonds_from_biotite(
    array, co, atom_res_inds, restype_for_res, valid_atom_mask, valid_atom_inds
):
    """Declared cross-residue bonds, including nonsequential polymer links."""
    if array.bonds is None:
        return np.zeros((0, 4), dtype=np.int64), None, np.zeros(0, dtype=bool)
    canonical = _canonical_indices(
        array.array_length(), valid_atom_mask, valid_atom_inds
    )
    cys_classes = frozenset(co.cys_inds.cys_co_aa_inds)
    sg_atoms = co.cys_inds.sg_by_class
    tags = (
        array.get_annotation(INFERRED_POLYMER_BOND)
        if INFERRED_POLYMER_BOND in array.get_annotation_categories()
        else None
    )
    found, disulfides = [], []
    bonds = array.bonds.as_array()
    if len(bonds):
        cross = (bonds[:, 2] != _COORD) & (
            atom_res_inds[bonds[:, 0]] != atom_res_inds[bonds[:, 1]]
        )
        cross_pairs = bonds[cross, :2].tolist()
        del cross
    else:
        cross_pairs = []
    del bonds
    for a1, a2 in cross_pairs:
        r1, r2 = int(atom_res_inds[a1]), int(atom_res_inds[a2])
        c1, c2 = int(canonical[a1]), int(canonical[a2])
        if c1 < 0 or c2 < 0:
            continue
        rt1, rt2 = restype_for_res[r1], restype_for_res[r2]
        if (
            rt1 in cys_classes
            and rt2 in cys_classes
            and c1 == sg_atoms[rt1]
            and c2 == sg_atoms[rt2]
        ):
            disulfides.append((r1, r2) if r1 <= r2 else (r2, r1))
            continue
        if r1 > r2:
            r1, c1, r2, c2 = r2, c2, r1, c1
        inferred = tags is not None and bool(tags[a1]) and tags[a1] == tags[a2]
        found.append((r1, c1, r2, c2, inferred))
    del cross_pairs, canonical
    out = np.array(sorted(set(found)), dtype=np.int64).reshape(-1, 5)
    del found
    dslf = np.array(sorted(set(disulfides)), dtype=np.int64).reshape(-1, 2)
    del disulfides
    return out[:, :4], dslf, out[:, 4].astype(bool)
