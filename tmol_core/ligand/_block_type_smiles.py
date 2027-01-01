"""SMILES for a residue type, or for one residue of a PoseStack."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from rdkit import Chem

from tmol_core.chemical import _site_connections
from tmol_core.chemical.bond_orders import _chemical_bond_orders
from tmol_core.chemical.ideal_coords import _build_ideal_coords
from tmol_core.chemical.patching import PatchedChemicalDatabase
from tmol_core.chemical.restypes import BondType, RefinedResidueType
from tmol_core.ligand._rdkit_mol import _assign_stereochemistry_from_3d
from tmol_core.runtime import backend_for_array

if TYPE_CHECKING:
    from tmol_core.pose.pose_stack import PoseStack

_PERIODIC_TABLE = Chem.GetPeriodicTable()
_RDKIT_ORDER = {
    n: getattr(Chem.BondType, n) for n in ("SINGLE", "DOUBLE", "TRIPLE", "AROMATIC")
}


def _bond_valence(bonds) -> int:
    return round(sum(b.GetBondTypeAsDouble() for b in bonds))


def _lewis_charge(atom: Chem.Atom) -> int:
    """Formal charge of an atom with explicit hydrogens, from its valence."""
    bonds = atom.GetBonds()
    if any(b.GetBondType() == Chem.BondType.AROMATIC for b in bonds):
        return 0
    z = atom.GetAtomicNum()
    valence = _bond_valence(bonds)
    allowed = [v for v in _PERIODIC_TABLE.GetValenceList(z) if v >= 0]
    if not allowed or valence in allowed:
        return 0
    lower = [v for v in allowed if v < valence]
    if not lower:
        return valence - min(allowed)
    excess = valence - max(lower)
    return -excess if _PERIODIC_TABLE.GetNOuterElecs(z) < 4 else excess


def _recombine_charges(mol: Chem.RWMol, declared: set[int] | None = None) -> None:
    """Turn X+ - Y- into X=Y where X allows the higher valence (P+ - O- -> P=O)."""
    declared = declared or set()
    for atom in mol.GetAtoms():
        if atom.GetFormalCharge() != 1 or atom.GetIdx() in declared:
            continue
        bonds = atom.GetBonds()
        if _bond_valence(bonds) + 1 not in _PERIODIC_TABLE.GetValenceList(
            atom.GetAtomicNum()
        ):
            continue
        for bond in bonds:
            other = bond.GetOtherAtom(atom)
            if (
                other.GetFormalCharge() == -1
                and other.GetIdx() not in declared
                and bond.GetBondType() == Chem.BondType.SINGLE
            ):
                bond.SetBondType(Chem.BondType.DOUBLE)
                atom.SetFormalCharge(0)
                other.SetFormalCharge(0)
                break


def _sanitize(mol: Chem.RWMol) -> Chem.Mol:
    """Sanitize; if kekulization fails, charge one aromatic N (+1 if deg 3, else -1)."""
    try:
        Chem.SanitizeMol(mol)
        return mol
    except Chem.KekulizeException:
        pass
    for atom in mol.GetAtoms():
        if not atom.GetIsAromatic() or atom.GetAtomicNum() != 7:
            continue
        trial = Chem.RWMol(mol)
        trial.GetAtomWithIdx(atom.GetIdx()).SetFormalCharge(
            1 if atom.GetDegree() == 3 else -1
        )
        try:
            Chem.SanitizeMol(trial)
            return trial
        except Chem.KekulizeException:
            continue
    Chem.SanitizeMol(mol)
    return mol


def _clear_resonance_stereo(mol: Chem.Mol) -> None:
    """Unset chiral tags on centers with duplicate terminal heavy-atom neighbors."""
    for atom in mol.GetAtoms():
        if atom.GetChiralTag() == Chem.ChiralType.CHI_UNSPECIFIED:
            continue
        terminal = [
            n.GetAtomicNum()
            for n in atom.GetNeighbors()
            if n.GetDegree() == 1 and n.GetAtomicNum() > 1
        ]
        if len(terminal) != len(set(terminal)):
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)


def _is_element(symbol: str) -> bool:
    try:
        return _PERIODIC_TABLE.GetAtomicNumber(symbol) > 0
    except RuntimeError:
        return False


def _mol_from_block_type(
    block_type,
    chem_db,
    attachments=(),
    atom_map=False,
    hydrogens=True,
    omit=frozenset(),
):
    """Build an RDKit molecule for a residue type's real atoms (less ``omit``)."""
    el_for_type = {at.name: at.element for at in chem_db.atom_types}
    virtual = set(block_type.properties.virtual)

    mol, index, source = Chem.RWMol(), {}, []
    for i, atom in enumerate(block_type.atoms):
        el = el_for_type[atom.atom_type]
        if atom.name in virtual or atom.name in omit or not _is_element(el):
            continue
        rd_atom = Chem.Atom(el)
        rd_atom.SetNoImplicit(True)
        if atom_map and (hydrogens or rd_atom.GetAtomicNum() != 1):
            rd_atom.SetAtomMapNum(i + 1)
        index[atom.name] = mol.AddAtom(rd_atom)
        source.append(i)

    for (a, b), order in _chemical_bond_orders(block_type, chem_db).items():
        if a not in index or b not in index:
            continue
        ia, ib = index[a], index[b]
        mol.AddBond(ia, ib, _RDKIT_ORDER[order])
        if order == "AROMATIC":
            mol.GetBondBetweenAtoms(ia, ib).SetIsAromatic(True)
            for idx in (ia, ib):
                mol.GetAtomWithIdx(idx).SetIsAromatic(True)

    for conn in attachments:
        dummy = mol.AddAtom(Chem.Atom(0))
        order = BondType(int(block_type.connection_bond_types[conn])).name
        mol.AddBond(
            index[block_type.connections[conn].atom],
            dummy,
            _RDKIT_ORDER["SINGLE" if order == "AROMATIC" else order],
        )

    declared_indices: set[int] = set()
    for idx, atom in enumerate(mol.GetAtoms()):
        if atom.GetAtomicNum() <= 0:
            continue
        declared = block_type.atoms[source[idx]].formal_charge
        if declared is not None:
            declared_indices.add(idx)
        atom.SetFormalCharge(_lewis_charge(atom) if declared is None else declared)
    _recombine_charges(mol, declared_indices)
    return _sanitize(mol), source


def _smiles(block_type, chem_db, atom_coords, attachments, hydrogens, atom_map):
    mol, source = _mol_from_block_type(
        block_type,
        chem_db,
        attachments=[c for c, _ in attachments],
        atom_map=atom_map,
        hydrogens=hydrogens,
    )
    conf = Chem.Conformer(mol.GetNumAtoms())
    conf.Set3D(True)
    for i, xyz in enumerate(
        [atom_coords[k] for k in source] + [xyz for _, xyz in attachments]
    ):
        conf.SetAtomPosition(i, [float(x) for x in xyz])
    mol.AddConformer(conf, assignId=True)
    _assign_stereochemistry_from_3d(mol)
    _clear_resonance_stereo(mol)

    if not hydrogens:
        mol = Chem.RemoveHs(mol)
    smiles = Chem.MolToSmiles(mol)
    if not smiles:
        raise ValueError(f"{block_type.name} has no real atoms")
    return smiles


def smiles_from_block_type(
    block_type: RefinedResidueType,
    chem_db: PatchedChemicalDatabase,
    *,
    hydrogens: bool = False,
    atom_map: bool = False,
) -> str:
    """Canonical SMILES of a residue type with ideal-geometry stereochemistry."""
    ideal = _build_ideal_coords(block_type)
    metal = set(_site_connections(block_type))
    ic_idx = block_type.icoors_index
    attachments = [
        (c, np.full(3, np.nan) if (ic := ic_idx.get(conn.name)) is None else ideal[ic])
        for c, conn in enumerate(block_type.connections)
        if conn.name not in metal
    ]
    return _smiles(
        block_type,
        chem_db,
        ideal[block_type.at_to_icoor_ind],
        attachments,
        hydrogens,
        atom_map,
    )


def smiles_from_pose_stack(
    pose_stack: PoseStack,
    pose_ind: int,
    block_ind: int,
    *,
    hydrogens: bool = False,
    atom_map: bool = False,
) -> str:
    """Canonical SMILES of one residue of a PoseStack, with 3D stereochemistry."""
    to_np = backend_for_array(pose_stack.coords).to_numpy
    pbt = pose_stack.packed_block_types
    bt = pose_stack.block_type(pose_ind, block_ind)
    coords = to_np(pose_stack.coords[pose_ind])
    offsets = to_np(pose_stack.block_coord_offset[pose_ind]).tolist()
    bt_inds = to_np(pose_stack.block_type_ind[pose_ind]).tolist()
    partners = to_np(pose_stack.inter_residue_connections[pose_ind, block_ind]).tolist()
    offset = offsets[block_ind]

    own_sites = set(_site_connections(bt))
    attachments = []
    for c, conn in enumerate(bt.connections):
        if conn.name in own_sites:
            continue
        p, p_conn = partners[c]
        if p < 0:
            attachments.append((c, np.full(3, np.nan)))
            continue
        p_bt = pbt.active_block_types[bt_inds[p]]
        if p_bt.connections[p_conn].name in _site_connections(p_bt):
            continue
        attachments.append(
            (c, coords[offsets[p] + p_bt.ordered_connection_atoms[p_conn]])
        )

    return _smiles(
        bt,
        pbt.chem_db,
        coords[offset : offset + bt.n_atoms],
        attachments,
        hydrogens,
        atom_map,
    )
