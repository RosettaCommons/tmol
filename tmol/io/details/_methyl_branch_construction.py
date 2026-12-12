"""Equivalent methyl naming before native atom completion."""

import attr
import biotite.structure as struc
import numpy as np
import torch

from tmol.chemical._bond_orders import _chemical_bond_orders
from tmol.io._methyl_branches import (
    _MIN_IDEAL_NORMALIZED_VOLUME,
    _normalized_methyl_volume,
    _ORIENTATION_ROUNDOFF_BOUND,
)

_SOURCE_EQUIVALENT = "tmol_equivalent_methyls"
_DEFINITIONS = {
    "VAL": ("CB", "CA", "CG1", "CG2", "HB"),
    "LEU": ("CG", "CB", "CD1", "CD2", "HG"),
}


def _annotate_methyl_source_equivalence(structure):
    """Keep source chemistry exclusions through atom filtering and conversion.

    Missing bonds in a name-only PDB input leave the native residue graph
    authoritative. Explicit graphs, isotope labels and stated H/charge states
    must agree with the canonical methyl neighborhood.
    """
    if _SOURCE_EQUIVALENT in structure.get_annotation_categories():
        return structure
    structure = structure.copy()
    allowed = np.zeros(structure.array_length(), dtype=bool)
    categories = structure.get_annotation_categories()
    adjacency = None
    orders = {}
    if structure.bonds is not None:
        adjacency = [set() for _ in range(structure.array_length())]
        for a, b, order in structure.bonds.as_array():
            a, b = int(a), int(b)
            adjacency[a].add(b)
            adjacency[b].add(a)
            orders[frozenset((a, b))] = int(order)
    starts = struc.get_residue_starts(structure, add_exclusive_stop=True)
    for start, stop in zip(starts[:-1], starts[1:]):
        residue = str(structure.res_name[start])
        if residue not in _DEFINITIONS:
            continue
        ids = {str(structure.atom_name[i]): i for i in range(start, stop)}
        names = _DEFINITIONS[residue]
        if len(ids) != stop - start or any(n not in ids for n in names[:4]):
            continue
        # Any isotopic/elemental substitution in this residue is outside the
        # equivalent-methyl policy, even if an unsupported atom is later dropped.
        if any(
            np.any(structure.get_annotation(k)[start:stop] != 0)
            for k in ("isotope", "isotope_number", "mass_number")
            if k in categories
        ) or np.any(np.isin(structure.element[start:stop], ["D", "T"])):
            continue
        center, inward, left, right = (ids[n] for n in names[:4])
        if any(
            structure.element[i].upper() != "C" for i in (center, inward, left, right)
        ):
            continue
        valid = True
        for atom, heavy, nh in (
            (center, {inward, left, right}, 1),
            (left, {center}, 3),
            (right, {center}, 3),
        ):
            if adjacency is None:
                neighbors = set()
                hydrogens = set()
            else:
                neighbors = adjacency[atom]
                hydrogens = {
                    i for i in neighbors if structure.element[i].upper() == "H"
                }
                if neighbors - hydrogens != heavy or len(hydrogens) not in (0, nh):
                    valid = False
                if any(adjacency[i] != {atom} for i in hydrogens):
                    valid = False
                if any(orders[frozenset((atom, i))] != 1 for i in neighbors):
                    valid = False
            for k in ("charge", "formal_charge"):
                if k in categories and np.any(
                    structure.get_annotation(k)[[atom, *hydrogens]] != 0
                ):
                    valid = False
            if "nhyd" in categories and not hydrogens:
                if structure.get_annotation("nhyd")[atom] != nh:
                    valid = False
        allowed[start:stop] = valid
    structure.set_annotation(_SOURCE_EQUIVALENT, allowed)
    return structure


def _methyl_type_tables(pbt):
    """Qualify the actual selected residue types, including terminal variants."""
    if hasattr(pbt, "_methyl_type_tables"):
        return pbt._methyl_type_tables
    elements = {at.name: at.element for at in pbt.chem_db.atom_types}
    definitions = np.zeros((pbt.n_types, 4), dtype=np.int64)
    signs = np.zeros(pbt.n_types, dtype=np.int64)
    swaps = np.tile(np.arange(pbt.max_n_atoms), (pbt.n_types, 1))
    for type_id, bt in enumerate(pbt.active_block_types):
        if bt.base_name not in _DEFINITIONS or bt.io_equiv_class != bt.base_name:
            continue
        names = _DEFINITIONS[bt.base_name]
        if any(name not in bt.atom_to_idx for name in names):
            continue
        center, inward, left, right, h = (int(bt.atom_to_idx[name]) for name in names)
        atom_elements = [elements[a.atom_type].upper() for a in bt.atoms]
        if [atom_elements[i] for i in (center, inward, left, right, h)] != [
            "C",
            "C",
            "C",
            "C",
            "H",
        ]:
            continue
        neighbors = [set() for _ in bt.atoms]
        orders = {}
        for pair, order in _chemical_bond_orders(bt, pbt.chem_db).items():
            a, b = (int(bt.atom_to_idx[name]) for name in pair)
            neighbors[a].add(b)
            neighbors[b].add(a)
            orders[frozenset((a, b))] = order
        if neighbors[center] != {inward, left, right, h} or neighbors[h] != {center}:
            continue
        child_h = []
        valid = True
        for branch in (left, right):
            children = neighbors[branch] - {center}
            if len(children) != 3 or any(
                atom_elements[j] != "H" or neighbors[j] != {branch} for j in children
            ):
                valid = False
                break
            child_h.append(sorted(children, key=lambda i: bt.atoms[i].name))
        if not valid:
            continue
        relevant_edges = (
            [(center, j) for j in (inward, left, right, h)]
            + [(left, j) for j in child_h[0]]
            + [(right, j) for j in child_h[1]]
        )
        if any(orders[frozenset(e)] != "SINGLE" for e in relevant_edges):
            continue
        lhs = [left, *child_h[0]]
        rhs = [right, *child_h[1]]
        if any(
            attr.evolve(bt.atoms[a], name="") != attr.evolve(bt.atoms[b], name="")
            for a, b in zip(lhs, rhs)
        ):
            continue
        if any(
            c.atom in {bt.atoms[i].name for i in (center, left, right)}
            for c in bt.connections
        ):
            continue
        icoor_indices = [int(bt.icoors_index[name]) for name in names[:4]]
        ideal = torch.as_tensor(
            np.asarray(bt.ideal_coords)[icoor_indices],
            dtype=torch.float64,
            device="cpu",
        )
        volume = float(_normalized_methyl_volume(ideal))
        if abs(volume) < _MIN_IDEAL_NORMALIZED_VOLUME:
            raise ValueError("Native ideal branch convention is degenerate")
        definitions[type_id] = (center, inward, left, right)
        signs[type_id] = 1 if volume > 0 else -1
        swaps[type_id, lhs] = rhs
        swaps[type_id, rhs] = lhs
    result = tuple(
        torch.as_tensor(a, device=pbt.device) for a in (definitions, signs, swaps)
    )
    pbt._methyl_type_tables = result
    return result


def _normalize_methyl_block_coords(pbt, block_types, coords, missing, allowed=None):
    """Gather complete methyl groups and return destination-to-source indices."""
    definitions, desired, swaps = _methyl_type_tables(pbt)
    types = block_types.clamp_min(0)
    rows = definitions[types]
    eligible = (block_types >= 0) & (desired[types] != 0)
    if allowed is not None:
        eligible = eligible & allowed
    # A missing defining atom remains the missing-atom builder's responsibility.
    eligible = eligible & ~torch.gather(missing, 2, rows).any(dim=-1)
    pi, bi = torch.nonzero(eligible, as_tuple=True)
    if not len(pi):
        return coords, None
    defining = coords[pi[:, None], bi[:, None], rows[pi, bi]]
    volume = _normalized_methyl_volume(defining.detach().to(torch.float64))
    if bool((volume.abs() <= _ORIENTATION_ROUNDOFF_BOUND).any()):
        raise ValueError(
            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
        )
    swap = volume * desired[types[pi, bi]] < 0
    pi, bi = pi[swap], bi[swap]
    if not len(pi):
        return coords, None
    permutation = (
        torch.arange(coords.shape[2], device=coords.device)
        .expand(coords.shape[:3])
        .clone()
    )
    permutation[pi, bi] = swaps[types[pi, bi]]
    return (
        torch.gather(coords, 2, permutation[..., None].expand_as(coords)),
        permutation,
    )
