"""Prepare reference coordinates and correct known conformer defects."""

from __future__ import annotations

import logging
import math

import numpy as np
from rdkit import Chem

logger = logging.getLogger(__name__)

# Bond orders that make an atom sp2; ideal substituent half-angle is 60 deg.
_SP2_BONDS = (Chem.BondType.DOUBLE, Chem.BondType.AROMATIC)
_SP2_HALF_ANGLE = math.radians(60.0)


def _restore_input_geometry(mol, atom_types, source, *, keep_hydrogens):
    """Map a trusted reference onto the regenerated chemistry by atom name."""
    coords = dict(zip(source.atom_name, source.coord))
    conf = mol.GetConformer()
    for atom in atom_types:
        if atom.element != "H" or keep_hydrogens:
            if atom.atom_name not in coords:
                raise ValueError(f"No input coordinates for atom {atom.atom_name}")
            conf.SetAtomPosition(atom.index, coords[atom.atom_name].tolist())
    if keep_hydrogens:
        return
    # Rebuilt H coordinates stay aligned because RemoveHs preserves heavy-atom order.
    rebuilt = Chem.AddHs(Chem.RemoveHs(mol), addCoords=True)
    positions = rebuilt.GetConformer()
    for atom, parent in zip(
        (a for a in mol.GetAtoms() if a.GetAtomicNum() != 1),
        (a for a in rebuilt.GetAtoms() if a.GetAtomicNum() != 1),
        strict=True,
    ):
        existing_h = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        rebuilt_h = [n.GetIdx() for n in parent.GetNeighbors() if n.GetAtomicNum() == 1]
        for h, new_h in zip(existing_h, rebuilt_h, strict=True):
            conf.SetAtomPosition(h, positions.GetAtomPosition(new_h))


def _unit(v):
    n = float(np.linalg.norm(v))
    return None if n < 1e-6 else v / n


def _planarize_conjugated_nh2(mol: Chem.Mol) -> list[str]:  # noqa: C901
    """Make -NH2 groups conjugated to an sp2 center planar, preserving side and N-H lengths."""
    conf = mol.GetConformer()
    fixed: list[str] = []
    cos_h, sin_h = math.cos(_SP2_HALF_ANGLE), math.sin(_SP2_HALF_ANGLE)

    def pos(atom):
        return np.array(conf.GetAtomPosition(atom.GetIdx()), dtype=float)

    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 7:
            continue
        hs = [n for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
        heavy = [n for n in atom.GetNeighbors() if n.GetAtomicNum() != 1]
        if len(hs) != 2 or len(heavy) != 1:
            continue
        nbr = heavy[0]
        if not any(b.GetBondType() in _SP2_BONDS for b in nbr.GetBonds()):
            continue
        refs = [
            n
            for n in nbr.GetNeighbors()
            if n.GetIdx() != atom.GetIdx() and n.GetAtomicNum() != 1
        ]
        if len(refs) < 2:
            continue
        n_xyz, a_xyz = pos(atom), pos(nbr)
        normal = _unit(np.cross(pos(refs[0]) - a_xyz, pos(refs[1]) - a_xyz))
        bisector = None if normal is None else _unit(n_xyz - a_xyz)
        in_plane = None if bisector is None else _unit(np.cross(normal, bisector))
        if in_plane is None:
            continue
        offsets = [pos(h) - n_xyz for h in hs]
        sides = [1.0 if float(np.dot(v, in_plane)) >= 0.0 else -1.0 for v in offsets]
        if sides[0] == sides[1]:
            sides = [1.0, -1.0]
        vs = [_unit(v) for v in (a_xyz - n_xyz, *offsets)]
        if any(v is None for v in vs):
            before = None
        else:
            before = 0.0
            for i in range(3):
                for j in range(i + 1, 3):
                    dot = max(-1.0, min(1.0, float(np.dot(vs[i], vs[j]))))
                    before += math.degrees(math.acos(dot))
        for h, v, side in zip(hs, offsets, sides):
            new = n_xyz + float(np.linalg.norm(v)) * (
                cos_h * bisector + side * sin_h * in_plane
            )
            conf.SetAtomPosition(h.GetIdx(), new.tolist())
        if before is not None and before < 355.0:
            fixed.append(
                f"planarized conjugated NH2 on atom {atom.GetIdx()} "
                f"(angle sum {before:.1f} -> 360.0 deg)"
            )
    return fixed


_CORRECTIONS = (_planarize_conjugated_nh2,)


def _correct_generated_geometry(mol: Chem.Mol) -> list[str]:
    """Repair known defects in the generated conformer, in place."""
    if mol.GetNumConformers() == 0:
        return []
    applied: list[str] = []
    for correction in _CORRECTIONS:
        try:
            applied.extend(correction(mol))
        except Exception as err:  # noqa: BLE001  a correction must never break prep
            logger.warning(
                "geometry correction %s failed: %s", correction.__name__, err
            )
    return applied
