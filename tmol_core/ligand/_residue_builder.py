"""Build tmol RawResidueType definitions from RDKit molecules."""

import logging

import numpy as np
from rdkit import Chem

from tmol_core.chemical import (
    Atom,
    ChemicalProperties,
    Icoor,
    PolymerProperties,
    ProtonationProperties,
    RawResidueType,
)
from tmol_core.chemical.icoor_tree import (
    _build_atom_tree,
    _find_root_atom,
    _icoor_geometry_from_coords,
)
from tmol_core.ligand._atom_typing import (
    AMIDE_BOND_PROP,
    AtomTypeAssignment,
    RosettaTypingState,
)
from tmol_core.ligand._chemistry_tables import AMIDE_N_TYPES, PLANAR_N_TYPES
from tmol_core.ligand._chi_topology import _build_chi_topology
from tmol_core.ligand._graph_utils import _rdkit_bond_type_name

logger = logging.getLogger(__name__)

# Rosetta convention: rings larger than 8 atoms are treated as non-cyclic for is_in_ring.
_MAX_RING_SIZE_TREATED_AS_RING = 8
_MAX_FRAGMENT_JOIN_DISTANCE = 25.0
_NON_POLYMER = PolymerProperties(False, None, None, None, "NA", ())
_NEUTRAL_PROTONATION = ProtonationProperties((), "neutral", 7)


def _fragment_joins(
    mol: Chem.Mol,
    coords: np.ndarray,
    is_heavy: list[bool],
    root: int,
    unusable: set[int],
    res_name: str,
) -> list[tuple[int, int]]:
    """Atom-tree edges from the root's fragment to each unbonded fragment of mol."""
    fragments = [set(f) for f in Chem.GetMolFrags(mol)]
    placed = next(f for f in fragments if root in f)
    pending = [f for f in fragments if f is not placed and f - unusable]

    def candidates(atoms):
        return np.array(sorted(i for i in atoms if is_heavy[i] and i not in unusable))

    joins = []
    while pending:
        here, best = candidates(placed), None
        for fragment in pending:
            there = candidates(fragment)
            if not len(there):
                names = " ".join(mol.GetAtomWithIdx(i).GetSymbol() for i in fragment)
                raise ValueError(
                    f"{res_name}: an unbonded fragment ({names}) has no heavy atom "
                    "to place it from. State its bonds or give it its own residue."
                )
            d = np.linalg.norm(coords[here][:, None] - coords[there][None], axis=-1)
            i, j = np.unravel_index(np.argmin(d), d.shape)
            if best is None or d[i, j] < best[0]:
                best = (float(d[i, j]), int(here[i]), int(there[j]), fragment)
        dist, a, b, fragment = best
        if not np.isfinite(dist) or dist > _MAX_FRAGMENT_JOIN_DISTANCE:
            raise ValueError(
                f"{res_name}: unbonded fragment separation ({dist:.2f} Å) exceeds "
                f"single-residue limit ({_MAX_FRAGMENT_JOIN_DISTANCE:.0f} Å). "
                "Split salts or unbonded components into separate residues."
            )
        joins.append((a, b))
        placed |= fragment
        pending.remove(fragment)
    return joins


def _is_planar_resonance_bond(
    atom_a: Chem.Atom, atom_b: Chem.Atom, type_a: str, type_b: str
) -> bool:
    """True iff this N-C bond is the planar amide or guanidinium resonance bond."""
    if type_a in PLANAR_N_TYPES and atom_b.GetAtomicNum() == 6:
        n_atom, c_atom, n_type = atom_a, atom_b, type_a
    elif type_b in PLANAR_N_TYPES and atom_a.GetAtomicNum() == 6:
        n_atom, c_atom, n_type = atom_b, atom_a, type_b
    else:
        return False
    nid = n_atom.GetIdx()
    if n_type in AMIDE_N_TYPES:
        return any(
            b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(c_atom).GetAtomicNum() == 8
            for b in c_atom.GetBonds()
            if b.GetOtherAtomIdx(c_atom.GetIdx()) != nid
        )
    return (
        sum(
            nbr.GetIdx() != nid and nbr.GetAtomicNum() == 7
            for nbr in c_atom.GetNeighbors()
        )
        >= 2
    )


def _build_residue_type(  # noqa: C901
    mol: Chem.Mol,
    res_name: str,
    atom_types: list[AtomTypeAssignment],
    atom_aliases: tuple = (),
    *,
    typing_state: RosettaTypingState,
    assign_ring_chis: bool = False,
    generate_heavy_chi_samples: bool = False,
    original_single_bonds: frozenset[frozenset[str]] | None = None,
    frame_excluded_atoms: frozenset[str] = frozenset(),
    protonation: ProtonationProperties | None = None,
) -> RawResidueType:
    """Build a complete RawResidueType from a 3D RDKit Mol."""
    dropped = [at for at in atom_types if at.element == "*"]
    keep_indices = None
    if dropped:
        logger.warning(
            "%s: dropping %d atom(s) with unknown element: %s",
            res_name,
            len(dropped),
            ", ".join(at.atom_name for at in dropped),
        )
        atom_types = [at for at in atom_types if at.element != "*"]
        keep_indices = {at.index for at in atom_types}

    n_mol = mol.GetNumAtoms()
    idx_to_name = {at.index: at.atom_name for at in atom_types}
    atom_names = [idx_to_name.get(i) for i in range(n_mol)]
    atype_by_idx = {at.index: at.atom_type for at in atom_types}

    def _charge(idx: int) -> int | None:
        a = mol.GetAtomWithIdx(idx)
        q = int(a.GetFormalCharge())
        return q if q or a.GetNumRadicalElectrons() else None

    atoms = tuple(
        Atom(at.atom_name, at.atom_type, formal_charge=_charge(at.index))
        for at in atom_types
    )

    small_rings = None
    bonds = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if atom_names[a] is None or atom_names[b] is None:
            continue
        b_type = (
            "AROMATIC" if bond.HasProp(AMIDE_BOND_PROP) else _rdkit_bond_type_name(bond)
        )
        if b_type == "SINGLE" and _is_planar_resonance_bond(
            mol.GetAtomWithIdx(a),
            mol.GetAtomWithIdx(b),
            atype_by_idx.get(a, ""),
            atype_by_idx.get(b, ""),
        ):
            b_type = "AROMATIC"
        if bond.IsInRing():
            if small_rings is None:
                small_rings = [
                    set(r)
                    for r in mol.GetRingInfo().AtomRings()
                    if len(r) <= _MAX_RING_SIZE_TREATED_AS_RING
                ]
            in_ring = any(a in r and b in r for r in small_rings)
        else:
            in_ring = False
        bonds.append((atom_names[a], atom_names[b], b_type, in_ring))
    del small_rings

    coords = (
        np.array(mol.GetConformer().GetPositions(), dtype=float)
        if mol.GetNumConformers()
        else np.zeros((n_mol, 3), dtype=float)
    )
    dropped_indices = set(range(n_mol)) - keep_indices if keep_indices else set()
    frame_excluded = {
        i for i, name in enumerate(atom_names) if name in frame_excluded_atoms
    }
    mol_bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()]
    is_heavy = [a.GetAtomicNum() != 1 for a in mol.GetAtoms()]
    unusable = dropped_indices | frame_excluded
    nbr_idx = _find_root_atom(coords, mol_bonds, is_heavy, unusable)
    joins = _fragment_joins(mol, coords, is_heavy, nbr_idx, unusable, res_name)
    order, parent, grandparents = _build_atom_tree(
        n_mol, mol_bonds + joins, is_heavy, nbr_idx, frame_excluded
    )
    if keep_indices is not None:
        order = [i for i in order if i in keep_indices]

    valid_set = set(order)
    for idx in order:
        p = parent[idx] = parent[idx] if parent[idx] in valid_set else idx
        gp, ggp = grandparents[idx]
        gp = gp if gp in valid_set else p
        grandparents[idx] = (gp, ggp if ggp in valid_set else gp)

    icoors = tuple(
        Icoor(
            atom_names[idx],
            phi,
            theta,
            d,
            atom_names[parent[idx]],
            atom_names[grandparents[idx][0]],
            atom_names[grandparents[idx][1]],
        )
        for idx, (d, theta, phi) in zip(
            order,
            _icoor_geometry_from_coords(coords, order, parent, grandparents).tolist(),
        )
    )
    torsions, chi_samples = _build_chi_topology(
        mol,
        order,
        parent,
        grandparents,
        atom_names,
        typing_state,
        atype_by_idx=atype_by_idx,
        original_single_bonds=original_single_bonds,
        assign_ring_chis=assign_ring_chis,
        generate_heavy_chi_samples=generate_heavy_chi_samples,
        logger=logger,
    )
    properties = ChemicalProperties(
        False, _NON_POLYMER, (), (), protonation or _NEUTRAL_PROTONATION, ()
    )
    # ':' separates patch names in a type name; input name lives in name3 and io_equiv_class.
    type_name = res_name.replace(":", "_")
    return RawResidueType(
        name=type_name,
        base_name=type_name,
        name3=res_name,
        io_equiv_class=res_name,
        atoms=atoms,
        atom_aliases=atom_aliases,
        bonds=tuple(bonds),
        connections=(),
        torsions=torsions,
        icoors=icoors,
        properties=properties,
        chi_samples=chi_samples,
        default_jump_connection_atom=atom_names[nbr_idx],
        hydrogens_regenerated=True,
    )
