"""Assign Rosetta generic_potential atom types and names to RDKit ligand atoms."""

from collections.abc import Collection
from dataclasses import dataclass, field
import logging
import math
from typing import NamedTuple

import numpy as np
from rdkit import Chem

from tmol_core.ligand._chemistry_tables import AMIDE_N_TYPES, _get_polar_classes

logger = logging.getLogger(__name__)

# Rosetta hybridization convention (matches mol2genparams)
HYB_SP, HYB_SP2, HYB_SP3, HYB_AMIDE, HYB_AROMATIC = 1, 2, 3, 8, 9
_PLANAR_N_HYBS = (HYB_SP2, HYB_AMIDE, HYB_AROMATIC)
_CONJUGATING_ATOM_CLASSES = frozenset(
    "CD CD1 CD2 CR CDp CRp Nad Nin Nim Ngu1 Ngu2 NG2 NG21 NG22 Nad3 Ofu OG2 Ssl SG2".split()
)
_HYB_MAP = {Chem.HybridizationType.SP: HYB_SP, Chem.HybridizationType.SP2: HYB_SP2}
_H_TYPE_BY_Z = {7: "HN", 8: "HO", 16: "HS"}
_HALOGEN_BASE_BY_Z = {9: "F", 17: "Cl", 35: "Br", 53: "I"}
AMIDE_BOND_PROP = "tmol_rosetta_amide"


class AtomTypeAssignment(NamedTuple):
    """Atom-type result for a single atom: name, type, element, and index."""

    atom_name: str
    atom_type: str
    element: str
    index: int


_NeighborCounts = tuple[int, int, int, int, int, int]
_Assignments = list[AtomTypeAssignment]


@dataclass
class RosettaTypingState:
    """Precomputed state consumed by Rosetta-style classifiers."""

    source_subtype_by_idx: dict[int, str]
    hyb_by_idx: dict[int, int]
    atms_aro: set[int] = field(default_factory=set)
    atms_strained: set[int] = field(default_factory=set)
    rings: list[tuple[int, ...]] = field(default_factory=list)
    ring_membership_by_idx: dict[int, set[int]] = field(default_factory=dict)
    neighbor_counts_by_idx: dict[int, _NeighborCounts] = field(default_factory=dict)


_State = RosettaTypingState | None
_SUBTYPE_HYB_MAP = {
    s: int(c)
    for row in (
        "9 ar ca na",
        "2 aro 2 pl3 cat co2 o c c2 cc cd ce cf cp cx cz n nb nc nd ne nf no n2 s4",
        "1 1 c1 ch cg n1",
        "3 3 4 c3 cy n3 n4 n.4 os oh s ss sh",
        "8 am",
        "5 o2 s.o2 s6 sy",
        "0 nh",
    )
    for c, *subs in (row.split(),)
    for s in subs
}
SPECIAL_BIARYL_PAIRS = frozenset(
    (c, nb)
    for row in (
        "CDp OG2 Oal Oad Nad Nam2 NG2 Nin CR",
        "NG21 CR CRp CD CDp CSp CS CS1 CS2 SG5",
        "Nad CDp",
        "CD1 CD1 CD CR",
        "CD CD CD1 CR F Cl Br I",
    )
    for c, *nbs in (row.split(),)
    for nb in nbs
)
_RD = Chem.rdchem
_KEK_ERR = (_RD.KekulizeException, _RD.AtomKekulizeException)
_SAN_ERR = (*_KEK_ERR, _RD.AtomValenceException)
_SOPS = Chem.SANITIZE_ALL ^ Chem.SANITIZE_KEKULIZE ^ Chem.SANITIZE_SETAROMATICITY


def _sanitize_tolerant(mol: Chem.Mol) -> None:
    """Run ``Chem.SanitizeMol`` with a Kekulé/valence-tolerant fallback."""
    from tmol_core.ligand import _rdkit_mol as _rm

    if _rm._source_carried_kekule(mol) or _rm._source_has_aromatic_annotations(mol):
        for norm in (False, True):
            if norm:
                _rm._normalize_non_ring_aromatic_bonds(mol)
            try:
                Chem.SanitizeMol(mol, sanitizeOps=_SOPS)
                return
            except _SAN_ERR:
                pass
    try:
        Chem.SanitizeMol(mol)
    except _SAN_ERR:
        _rm._normalize_non_ring_aromatic_bonds(mol)
        Chem.SanitizeMol(mol, sanitizeOps=_SOPS ^ Chem.SANITIZE_PROPERTIES)


def _hyb_of(atom: Chem.Atom, subtype: str) -> int:
    if (hyb := _SUBTYPE_HYB_MAP.get(subtype.lower())) is not None:
        return hyb
    if atom.GetIsAromatic():
        return HYB_AROMATIC
    return _HYB_MAP.get(atom.GetHybridization(), HYB_SP3)


def _assign_missing_hybridization(  # noqa: C901
    mol: Chem.Mol, hyb_by_idx: dict[int, int], atms_aro: set[int]
) -> None:
    """Port Rosetta assign_hybridization_if_missing for hyb==0 cases."""
    conf = mol.GetConformer() if mol.GetNumConformers() > 0 else None
    for atom in mol.GetAtoms():
        if hyb_by_idx.get(idx := atom.GetIdx()) != 0:
            continue
        nbrs = atom.GetNeighbors()
        nonaro = [n.GetAtomicNum() for n in nbrs if n.GetIdx() not in atms_aro]
        if atom.GetAtomicNum() == 7 and len(nonaro) < len(nbrs):
            hyb_by_idx[idx] = (
                HYB_SP2 if nonaro.count(1) in (2, len(nonaro)) else HYB_SP3
            )
        elif len(neigh := [n.GetIdx() for n in nbrs[:3]]) < 3:
            hyb_by_idx[idx] = HYB_SP2
        else:
            imp = 180.0
            if conf is not None:
                pts = [tuple(conf.GetAtomPosition(k)) for k in (*neigh, idx)]
                if np.isfinite(p := np.asarray(pts, float)).all():
                    b0, b1, b2 = p[0] - p[1], p[2] - p[1], p[3] - p[2]
                    b1n = float(np.linalg.norm(b1))
                    if b1n >= 1e-8 and math.isfinite(b1n):
                        b1u = b1 / b1n
                        v, w = np.cross(b0, b1u), np.cross(b2, b1u)
                        nv, nw = float(np.linalg.norm(v)), float(np.linalg.norm(w))
                        if all(v >= 1e-8 and math.isfinite(v) for v in (nv, nw)):
                            v, w = v / nv, w / nw
                            c = max(-1.0, min(1.0, float(np.dot(v, w))))
                            s = float(np.dot(np.cross(v, w), b1u))
                            imp = abs(math.degrees(math.atan2(s, c)))
            hyb_by_idx[idx] = HYB_SP2 if imp < 10.0 else HYB_SP3


def _build_rosetta_typing_state(mol: Chem.Mol) -> RosettaTypingState:
    """Construct Rosetta-like typing state consumed by all classifiers."""
    from tmol_core.ligand._rdkit_mol import _source_subtype

    state, zs = RosettaTypingState({}, {}), []
    hyb = state.hyb_by_idx
    for atom in mol.GetAtoms():
        idx = atom.GetIdx()
        zs.append(atom.GetAtomicNum())
        state.source_subtype_by_idx[idx] = sub = _source_subtype(atom)
        hyb[idx] = _hyb_of(atom, sub)
        state.neighbor_counts_by_idx[idx] = _neighbor_counts(atom)
    # Use SSSR AtomRings to avoid over-marking fused/bridged systems.
    state.rings = list(mol.GetRingInfo().AtomRings())
    for rid, ring in enumerate(state.rings):
        for idx in ring:
            state.ring_membership_by_idx.setdefault(idx, set()).add(rid)
        if len(ring) <= 4:
            state.atms_strained.update(ring)

    def _aro(ring: tuple[int, ...]) -> bool:
        if (n := len(ring)) <= 4:
            return False
        if n == 6:
            return all(hyb[i] != HYB_SP3 for i in ring)
        if n == 5:
            het = all(hyb[i] != HYB_SP3 or zs[i] in (8, 16) for i in ring)
            return het or sum(hyb[i] == HYB_SP2 and zs[i] == 7 for i in ring) == 2
        if mol.GetNumConformers() == 0:
            return False
        conf = mol.GetConformer()
        xyz = np.asarray([tuple(conf.GetAtomPosition(i)) for i in ring], float)
        xyz -= xyz.mean(axis=0)
        return float(np.linalg.eigvalsh(np.cov(xyz, rowvar=False)).min()) <= 1e-2

    state.atms_aro = {i for r in state.rings if _aro(r) for i in r}
    if 0 in hyb.values():
        _assign_missing_hybridization(mol, hyb, state.atms_aro)
        state.atms_aro = {i for r in state.rings if _aro(r) for i in r}
    return state


def _st(atom: Chem.Atom, state: _State) -> RosettaTypingState:
    return _build_rosetta_typing_state(atom.GetOwningMol()) if state is None else state


def _neighbor_counts(atom: Chem.Atom, state: _State = None) -> _NeighborCounts:
    """Return (nC, nH, nO, nN, nS, ntot) for neighbors of atom."""
    if state is not None and (idx := atom.GetIdx()) in state.neighbor_counts_by_idx:
        return state.neighbor_counts_by_idx[idx]
    ns = [n.GetAtomicNum() for n in atom.GetNeighbors()]
    return (*map(ns.count, (6, 1, 8, 7, 16)), len(ns))


def _get_hyb(atom: Chem.Atom, state: _State = None) -> int:
    """Return Rosetta hybridization, defaulting unknown RDKit types to sp3."""
    if state is not None and (idx := atom.GetIdx()) in state.hyb_by_idx:
        return state.hyb_by_idx[idx]
    from tmol_core.ligand._rdkit_mol import _source_subtype

    return _hyb_of(atom, _source_subtype(atom))


def _cnt_nbr(nbrs, z: int, hybs: tuple[int, ...], state: _State) -> int:
    return sum(n.GetAtomicNum() == z and _get_hyb(n, state) in hybs for n in nbrs)


def _has_sp2_oxygen_neighbor(atom: Chem.Atom, state: _State = None) -> bool:
    """Rosetta amide proxy: carbon attached to any O(sp2) neighbor."""
    return _cnt_nbr(atom.GetNeighbors(), 8, (2,), state) > 0


def _classify_H(atom: Chem.Atom, mol: Chem.Mol, state: _State = None) -> str:
    state = _st(atom, state)
    if (nbr := next(iter(atom.GetNeighbors()), None)) is None:
        return "HG"
    if (z := nbr.GetAtomicNum()) == 6:
        return "HR" if _get_hyb(nbr, state) == 9 else "HC"
    return _H_TYPE_BY_Z.get(z, "HG")


def _classify_C(atom: Chem.Atom, mol: Chem.Mol, state: _State = None) -> str:
    state, deg, idx = _st(atom, state), atom.GetDegree(), atom.GetIdx()
    hyb, sub = _get_hyb(atom, state), state.source_subtype_by_idx.get(idx, "")
    if sub == "ar" or (not sub and hyb == HYB_AROMATIC):
        return "CR"
    nH = _neighbor_counts(atom, state)[1]
    if atom.GetChiralTag() != Chem.ChiralType.CHI_UNSPECIFIED or deg == 4:
        if idx in state.atms_strained:
            return "CSQ"
        if nH == 4:
            msg = "Methane needs an explicit parameter set: the Rosetta generic potential has no CS4 atom type"
            raise ValueError(msg)
        pre = "CS"
    elif deg == 3:
        pre = "CD"
    else:
        return "CT" if deg <= 2 else "CS"
    return f"{pre}{nH}" if nH > 0 else pre


def _sp2_n(nH: int) -> str:
    return ("NG2", "NG21", "NG22")[min(nH, 2)] if nH >= 0 else "NG22"


def _classify_N_sp2(atom: Chem.Atom, nC: int, nH: int, state: _State = None) -> str:
    state, idx = _st(atom, state), atom.GetIdx()
    is_amide = is_guan = False
    nCaro = 0
    for c in atom.GetNeighbors():
        if c.GetAtomicNum() != 6 or _get_hyb(c, state) not in (2, 9):
            continue
        nCaro += 1
        others = [o for o in c.GetNeighbors() if o.GetIdx() != idx]
        is_amide |= _cnt_nbr(others, 8, (2,), state) == 1
        is_guan |= _cnt_nbr(others, 7, _PLANAR_N_HYBS, state) == 2
    if is_amide:
        return "Nad3" if nC == 3 else "Nad" if nH >= 1 else "NG2"
    if is_guan:
        return {1: "Ngu1", 2: "Ngu2"}.get(nH, "NG2")
    if nCaro and nC == 3:
        return "Nad3"
    if nCaro and nC == 2 and (nH == 0 or (nH == 1 and idx in state.atms_aro)):
        return "Nim" if nH == 0 else "Nin"
    return _sp2_n(nH)


def _classify_N(
    atom: Chem.Atom, mol: Chem.Mol, state: _State = None
) -> str:  # noqa: C901
    state = _st(atom, state)
    hyb = _get_hyb(atom, state)
    nC, nH, nO, nN, _, ntot = _neighbor_counts(atom, state)
    if hyb == 1:
        return "NG1"
    if (hyb == 2 and ntot == 4 and 1 <= nH <= 3) or (hyb == 8 and nC == 3 and nH == 1):
        return "Nam" if hyb == 2 and nH == 3 else "Nam2"
    if hyb == 3:
        return "NG3" if nH == 0 else "Nam2" if ntot <= 3 else "Nam"
    if nC + nH < ntot:
        if hyb not in _PLANAR_N_HYBS or nO >= 2:
            return "NG2"
        if nH == 0 and nN >= 1:
            return "Nad3"
        if nH == 1:
            for n in atom.GetNeighbors():
                if n.GetAtomicNum() == 6 and _get_hyb(n, state) == 2:
                    if _has_sp2_oxygen_neighbor(n, state):
                        return "Nad"
        return _sp2_n(nH)
    if hyb == 8:
        return "Nad3" if nC == 3 or nH == 0 else "Nad"
    if hyb == 2:
        return _classify_N_sp2(atom, nC, nH, state)
    if hyb == 9:
        tbl = {(3, 2, 1): "Nin", (3, 3, 0): "Nad3", (2, 2, 0): "Nim"}
        return tbl.get((ntot, nC, nH), _sp2_n(nH))
    return "NG2"


def _classify_O_no_carbon(
    atom: Chem.Atom, hyb: int, nH: int, nN: int, ntot: int, state: _State = None
) -> str:
    state = _st(atom, state)
    if hyb == 3:
        if nH < 1:
            return "OG3"
        has_p = ntot == 2 and any(n.GetAtomicNum() == 15 for n in atom.GetNeighbors())
        return "Ohx" if has_p else "OG31"
    if hyb == 2:
        if (
            nH >= 1
            and nN >= 1
            and ntot == 2
            and _cnt_nbr(atom.GetNeighbors(), 7, (2,), state) == 1
        ):
            return "OG31"
        return "Ont" if nN == 1 and ntot == 1 else "OG2"
    return "OG2"


def _classify_O_sp2(atom: Chem.Atom, nC: int, state: _State = None) -> str:
    state = _st(atom, state)
    if nC == 2:
        return "Ofu"
    bond = next(iter(atom.GetBonds()), None)
    if bond is None or (c_nbr := bond.GetOtherAtom(atom)).GetAtomicNum() != 6:
        return "OG2"
    nC_j, nH_j, nO_j, nN_j, _, _ = _neighbor_counts(c_nbr, state)
    if nN_j >= 1:
        return "Oad"
    if nC_j == 2 or nC_j + nH_j == 2:
        return "Oal"
    if nO_j == 2:
        for nbr in c_nbr.GetNeighbors():
            if nbr.GetIdx() != atom.GetIdx() and nbr.GetAtomicNum() == 8:
                return {2: "Oal", 1: "Oat"}.get(nbr.GetDegree(), "OG2")
    return "OG2"


def _classify_O(atom: Chem.Atom, mol: Chem.Mol, state: _State = None) -> str:
    state, idx = _st(atom, state), atom.GetIdx()
    hyb = _get_hyb(atom, state)
    nC, nH, _, nN, _, ntot = _neighbor_counts(atom, state)
    if nC == 0:
        return _classify_O_no_carbon(atom, hyb, nH, nN, ntot, state)
    if ntot > 2:
        return "OG2"
    if (sub := state.source_subtype_by_idx.get(idx, "")) == "2":
        return _classify_O_sp2(atom, nC, state)
    if ntot == 2 and nH >= 1 and nC == 1:
        c_idx = next(n for n in atom.GetNeighbors() if n.GetAtomicNum() == 6).GetIdx()
        if c_idx in state.atms_aro:
            return "Ohx"
    if sub == "3" or hyb == 3:
        if nH >= 1:
            return "Ohx"
        if ntot == 2 and nC == 2:
            return "Ofu" if idx in state.atms_aro else "Oet"
        return "OG3"
    return _classify_O_sp2(atom, nC, state) if hyb in (2, 9) else "OG2"


def _classify_S(atom: Chem.Atom, mol: Chem.Mol, state: _State = None) -> str:
    state = _st(atom, state)
    nC, nH, _, _, nS, ntot = _neighbor_counts(atom, state)
    if ntot == 2 and nC == 1 and nH == 1:
        return "Sth"
    if ntot == 2 and nC + nS == 2:
        return "SR" if atom.GetIdx() in state.atms_aro else "Ssl"
    return "SG2" if ntot == 1 else "SG5" if _get_hyb(atom, state) == 5 else "SG3"


def _classify_P(atom: Chem.Atom, mol: Chem.Mol, state: _State = None) -> str:
    return "PG5" if _get_hyb(atom, _st(atom, state)) == 5 else "PG3"


def _classify_halogen(atom: Chem.Atom, mol: Chem.Mol, state: _State = None) -> str:
    state, base = _st(atom, state), _HALOGEN_BASE_BY_Z[atom.GetAtomicNum()]
    nbrs = atom.GetNeighbors() if atom.GetDegree() == 1 else ()
    aro = any(n.GetAtomicNum() == 6 and n.GetIdx() in state.atms_aro for n in nbrs)
    return base + "R" if aro else base


def _modify_polar_c(
    assignments: _Assignments, mol: Chem.Mol, state: _State = None
) -> _Assignments:
    """Retype polar-adjacent carbons and sulfur oxygens from the original classes."""
    by_idx = {a.index: a.atom_type for a in assignments}
    polar, out = _get_polar_classes(), []
    for a in assignments:
        at = a.atom_type
        if (pre := at[:2]) in ("CS", "CD", "CR", "CT"):
            atom = mol.GetAtomWithIdx(a.index)
            nbrs = atom.GetNeighbors()
            if (
                atom.GetAtomicNum() == 6
                and sum(n.GetAtomicNum() != 1 for n in nbrs) > 1
            ):
                if any(by_idx.get(n.GetIdx()) in polar for n in nbrs):
                    a = a._replace(atom_type=pre + "p")
        elif at in ("OG2", "OG3"):
            if (
                state.neighbor_counts_by_idx[a.index][4]
                if state is not None
                else _neighbor_counts(mol.GetAtomWithIdx(a.index))[4]
            ):
                a = a._replace(atom_type="OS" + at[-1])
        out.append(a)
    return out


def _correct_ring_nitrogen(
    assignments: _Assignments, mol: Chem.Mol, state: _State = None
) -> _Assignments:
    """Override nitrogen type to Nim for sp2/aromatic N in 5/6-membered rings."""
    state = state or _build_rosetta_typing_state(mol)
    out = list(assignments)
    if not (rings := state.rings or mol.GetRingInfo().AtomRings()):
        return out
    pos = {a.index: i for i, a in enumerate(out)}
    for idx in dict.fromkeys(i for r in rings if len(r) in (5, 6) for i in r):
        if idx in pos:
            atom = mol.GetAtomWithIdx(idx)
            if atom.GetAtomicNum() == 7 and _get_hyb(atom, state) in _PLANAR_N_HYBS:
                _, nH, _, nN, _, ntot = _neighbor_counts(atom, state)
                if ntot < 3 and nH == 0 and nN >= 1:
                    out[pos[idx]] = out[pos[idx]]._replace(atom_type="Nim")
    return out


def _single_bonds(mol: Chem.Mol):
    bt = Chem.BondType.SINGLE
    return (
        (b, b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if not b.GetIsAromatic() and b.GetBondType() == bt
    )


def _correct_amide_bond_orders(assignments: _Assignments, mol: Chem.Mol) -> None:
    """Promote CDp–amide N bonds and tag for Rosetta order 4 on output."""
    by_idx = {a.index: a.atom_type for a in assignments}
    if "CDp" not in by_idx.values() or AMIDE_N_TYPES.isdisjoint(by_idx.values()):
        return
    for bond, i, j in _single_bonds(mol):
        pair = (by_idx.get(i), by_idx.get(j))
        if "CDp" in pair and not AMIDE_N_TYPES.isdisjoint(pair):
            bond.SetBondType(Chem.BondType.DOUBLE)
            bond.SetIsAromatic(False)
            bond.SetBoolProp(AMIDE_BOND_PROP, True)


def _find_special_biaryl_pivots(
    mol: Chem.Mol,
    atype_by_idx: dict[int, str],
    aromatic_atoms: Collection[int],
    ring_membership: dict[int, set[int]],
    retained_atoms: Collection[int] | None = None,
) -> set[frozenset[int]]:
    """Find ring-to-group pivots that must remain rotatable."""
    pivots: set[frozenset[int]] = set()
    for a1 in aromatic_atoms:
        r1 = ring_membership.get(a1, set())
        for nb2 in mol.GetAtomWithIdx(a1).GetNeighbors():
            a2 = nb2.GetIdx()
            if retained_atoms is not None and a2 not in retained_atoms:
                continue
            if r1 & ring_membership.get(a2, set()):
                continue
            a2c, bi = atype_by_idx.get(a2), SPECIAL_BIARYL_PAIRS
            others = [n for n in nb2.GetNeighbors() if n.GetIdx() != a1]
            hit = any((a2c, atype_by_idx.get(n.GetIdx())) in bi for n in others)
            if hit and any(n.GetDegree() > 1 for n in others):
                pivots.add(frozenset((a1, a2)))
    return pivots


def _correct_conjugated_single_bond_orders(  # noqa: C901
    assignments: _Assignments, mol: Chem.Mol, state: RosettaTypingState
) -> None:
    """Promote conjugated single bonds to Rosetta params order 2."""
    by_idx = {a.index: a.atom_type for a in assignments}
    mem, aro, rings = state.ring_membership_by_idx, state.atms_aro, state.rings
    pivots = _find_special_biaryl_pivots(mol, by_idx, aro, mem)
    puck = {i for i, r in enumerate(rings) if not aro.issuperset(r)}
    conj = _CONJUGATING_ATOM_CLASSES
    for bond, i, j in _single_bonds(mol):
        if by_idx.get(i) not in conj or by_idx.get(j) not in conj:
            continue
        ends = (bond.GetBeginAtom(), bond.GetEndAtom())
        if any(a.GetAtomicNum() == 1 or _get_hyb(a, state) == HYB_SP3 for a in ends):
            continue
        ri, rj = mem.get(i, set()), mem.get(j, set())
        if shared := ri & rj:
            sizes = (len(rings[k]) for k in shared if k < len(rings))
            if shared & puck or 6 < min(sizes, default=100) < 100:
                continue
        elif (i in aro or j in aro) and ((ri and rj) or frozenset((i, j)) in pivots):
            if (i in aro) == (j in aro):
                continue
            ri_i, bi_i = (i, j) if i in aro else (j, i)
            ra, ba = mol.GetAtomWithIdx(ri_i), mol.GetAtomWithIdx(bi_i)
            ok = (
                ra.GetAtomicNum() == 6
                and ba.GetAtomicNum() == 7
                and bool(_neighbor_counts(ba, state)[1])
                and any(
                    n.GetIdx() in aro
                    and n.GetAtomicNum() == 7
                    and _get_hyb(n, state) != HYB_SP3
                    and (mem.get(ri_i, set()) & mem.get(n.GetIdx(), set()))
                    for n in ra.GetNeighbors()
                )
            )
            if not ok:
                continue
        bond.SetBondType(Chem.BondType.DOUBLE)
        bond.SetIsAromatic(False)


_ELEMENT_CLASSIFIERS = {
    1: _classify_H,
    6: _classify_C,
    7: _classify_N,
    8: _classify_O,
    15: _classify_P,
    16: _classify_S,
    **dict.fromkeys(_HALOGEN_BASE_BY_Z, _classify_halogen),
}
ELEMENT_SYMBOLS = {
    z: Chem.GetPeriodicTable().GetElementSymbol(z) for z in _ELEMENT_CLASSIFIERS
}


def _assign_tmol_atom_types(  # noqa: C901
    mol: Chem.Mol, return_state: bool = False
) -> _Assignments | tuple[_Assignments, RosettaTypingState]:
    """Assign Rosetta generic_potential atom types to each atom in ``mol``."""
    from tmol_core.ligand._rdkit_mol import _source_carried_kekule

    if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
        mol = Chem.AddHs(mol, addCoords=mol.GetNumConformers() > 0)
    _sanitize_tolerant(mol)
    if _source_carried_kekule(mol):
        try:
            Chem.Kekulize(mol, clearAromaticFlags=True)
        except _KEK_ERR:
            pass
    Chem.GetSSSR(mol)
    if mol.GetNumConformers() > 0:
        Chem.AssignStereochemistryFrom3D(mol)
    else:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    state = _build_rosetta_typing_state(mol)
    assignments: _Assignments = []
    h_atoms: list[tuple[int, int, str]] = []
    counts: dict[str, int] = {}
    for atom in mol.GetAtoms():
        idx, z = atom.GetIdx(), atom.GetAtomicNum()
        if (fn := _ELEMENT_CLASSIFIERS.get(z)) is None:
            sym = Chem.GetPeriodicTable().GetElementSymbol(z)
            sup = ", ".join(sorted(ELEMENT_SYMBOLS.values()))
            raise ValueError(
                f"No atom types for element {sym} (Z={z}) on atom {idx}; tmol types {sup}"
            )
        atype = fn(atom, mol, state)
        if z == 1:
            nbrs = atom.GetNeighbors()
            h_atoms.append((idx, nbrs[0].GetIdx() if nbrs else -1, atype))
        else:
            el = ELEMENT_SYMBOLS[z]
            counts[el] = counts.get(el, 0) + 1
            assignments.append(AtomTypeAssignment(f"{el}{counts[el]}", atype, el, idx))
    heavy_el = {a.index: a.element for a in assignments}
    for hi, hvi, ht in h_atoms:
        pre = "H" + heavy_el.get(hvi, "")
        counts[pre] = counts.get(pre, 0) + 1
        assignments.append(AtomTypeAssignment(f"{pre}{counts[pre]}", ht, "H", hi))
    assignments = _modify_polar_c(assignments, mol, state)
    _correct_amide_bond_orders(assignments, mol)
    assignments = _correct_ring_nitrogen(assignments, mol, state)
    _correct_conjugated_single_bond_orders(assignments, mol, state)
    return (assignments, state) if return_state else assignments
