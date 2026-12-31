"""Embed MMFF or covalent-radius distance bounds, then refine with 4D chiral
annealing and 3D stress minimization. The backend handles cleanup and charges.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from itertools import combinations, product
from types import MappingProxyType
from typing import Optional

import numpy as np
from networkx.utils import UnionFind
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.linalg import eigh as _scipy_eigh
from scipy.sparse.csgraph import floyd_warshall

from tmol_core.ligand._atom_typing import _assign_tmol_atom_types

RDLogger.DisableLog("rdApp.*")
logger = logging.getLogger(__name__)

W_EXACT, W_BOUND, W_PLANE, W_CHIRAL = 50.0, 2.0, 10.0, 30.0
CHIRAL_MARGIN, REFINE_ITERS, STAGE_A_ITERS, N_RESTART = 4.0, 200, 15, 5
STAGE_A_ANNEAL = (0.0, 0.5, 5.0, 50.0)

_ELECTRONEGATIVITY = dict(
    zip(
        (1, 6, 7, 8, 9, 15, 16, 17, 35, 53),
        (2.20, 2.55, 3.04, 3.44, 3.98, 2.19, 2.58, 3.16, 2.96, 2.66),
    )
)
_BOND_ORDER_SHORTENING = {1.0: 0.0, 1.5: 0.13, 2.0: 0.18, 3.0: 0.32}
_HYB, _CT = Chem.HybridizationType, Chem.ChiralType
_HYB_ANGLE = {_HYB.SP: 180.0, _HYB.SP2: 120.0, _HYB.SP3: 109.5}
_UNSET = object()
_Matching = tuple[tuple[int, int], ...]
_OH1_PAIRING: _Matching = ((0, 5), (1, 3), (2, 4))


def _site_rows(text: str) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(map(int, r)) for r in text.split())


_TB_SITES = _site_rows(
    "01234 01324 01243 01342 01423 01432 04123 04132 10234 10243 "
    "10324 10342 10423 10432 12034 12043 12304 12340 12403 12430"
)
_OH_SITES = _site_rows(
    "012345 014325 012354 012435 012534 012453 012543 013245 013254 014235 "
    "015234 014253 015243 013425 013524 015324 014523 015423 013452 013542 "
    "014352 015342 014532 015432 023451 023541 024351 025341 024531 025431"
)
_OH_OTHER = {
    tuple(sorted(tuple(sorted((r[i], r[j]))) for i, j in _OH1_PAIRING))
    for r in _OH_SITES
}
_OCTAHEDRAL_MATCHINGS: tuple[_Matching, ...] = (
    _OH1_PAIRING,
    *sorted(_OH_OTHER - {_OH1_PAIRING}),
)
_TB_INV = tuple(tuple(r.index(i) for i in range(5)) for r in _TB_SITES)
_COORD_SPECS = MappingProxyType(
    {
        _CT.CHI_TRIGONALBIPYRAMIDAL: (_TB_INV, "trigonal-bipyramidal"),
        _CT.CHI_OCTAHEDRAL: (_OH_SITES, "octahedral"),
    }
)


def _ordered_neighbors(atom: Chem.Atom, tag) -> tuple[int, ...] | None:
    orders, geom = _COORD_SPECS[tag]
    if atom.GetDegree() != len(orders[0]) or atom.GetChiralTag() != tag:
        return None
    if not atom.HasProp("_chiralPermutation") or not (
        perm := atom.GetIntProp("_chiralPermutation")
    ):
        return None
    if not 1 <= perm <= len(orders):
        raise ValueError(f"Invalid {geom} stereo permutation {perm}")
    nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
    return tuple(nbrs[i] for i in orders[perm - 1])


def _embed_ligand(
    rd: Chem.Mol,
    smiles: str,
    *,
    seed: Optional[int] = None,
    execution=None,
    mmff_props=_UNSET,
):
    """Return distance-geometry coordinates for rd in an (n, 3) array."""
    if execution is None:
        from tmol_core.ligand import _numpy_conformer
        from tmol_core.ligand.execution import current_conformer_execution

        execution = current_conformer_execution()
        if execution is None:
            execution = _numpy_conformer
    targets = _geometry_targets(
        rd, _double_bond_stereo(smiles, rd), mmff_props=mmff_props
    )
    L0, U0 = _bounds_matrix(targets, execution=execution)
    L, U = _smooth_bounds(L0, U0)
    chirals = targets["chirals"]
    inputs = (L0, U0, L, U, targets["planar_sets"], chirals)
    prepare = getattr(execution, "prepare_parameters", None)
    p = None if prepare is None else prepare(*inputs)
    extra = {} if p is None else {"parameters": p}
    seeds = [int(s) for s in np.random.SeedSequence(seed).generate_state(N_RESTART)]
    if not chirals:
        return execution.stress_refine(_metric_embed(L, U, seeds[0]), *inputs, **extra)
    ch = np.array(chirals, float).reshape(-1, 5)
    c, signs, best = ch[:, :4].astype(int), np.sign(ch[:, 4]), (-1, None)
    for s in seeds:
        X = execution.chiral_anneal(_metric_embed(L, U, s), *inputs, s, **extra)
        a0 = X[c[:, 0]]
        v = np.einsum(
            "ij,ij->i", X[c[:, 1]] - a0, np.cross(X[c[:, 2]] - a0, X[c[:, 3]] - a0)
        )
        if (n_ok := int(np.sum(np.sign(v) == signs))) > best[0]:
            best = (n_ok, X)
        if n_ok == len(ch):
            break
    return execution.stress_refine(best[1], *inputs, **extra)


def _ideal_13_distance(r12: float, r23: float, theta0_deg: float) -> float:
    return math.sqrt(
        r12 * r12 + r23 * r23 - 2 * r12 * r23 * math.cos(math.radians(theta0_deg))
    )


def _chiral_volume_targets(rd: Chem.Mol):
    """Signed chiral-volume targets (c0,c1,c2,c3,sign), read off rd."""
    tag4, out = {_CT.CHI_TETRAHEDRAL_CW: 1.0, _CT.CHI_TETRAHEDRAL_CCW: -1.0}, []
    for a in rd.GetAtoms():
        tag = a.GetChiralTag()
        if tag == _CT.CHI_TRIGONALBIPYRAMIDAL and (tb := _ordered_neighbors(a, tag)):
            out.extend(
                (*q, s)
                for q, s in zip(combinations(tb, 4), (-1.0, -1.0, 1.0, -1.0, -1.0))
            )
        elif tag == _CT.CHI_OCTAHEDRAL and (oh := _ordered_neighbors(a, tag)):
            out.extend(
                (oh[0], oh[i], oh[j], oh[5], -1.0)
                for i, j in ((1, 2), (2, 3), (3, 4), (4, 1))
            )
        elif tag in tag4:
            nb = [x.GetIdx() for x in a.GetNeighbors()]
            if len(nb) == 4:
                out.append((*nb, tag4[tag]))
            elif len(nb) == 3 and a.GetSymbol() == "S":
                out.append((a.GetIdx(), *nb, -tag4[tag]))
    return out


def _octahedral_angles(
    rd: Chem.Mol, atom: Chem.Atom, neighbors: list[int]
) -> list[tuple[int, int, int, float]]:
    """Ideal 90/180 deg octahedral angles; avoid trans across <=4-bond chelates."""
    v = atom.GetIdx()
    sites = _ordered_neighbors(atom, _CT.CHI_OCTAHEDRAL)
    if sites is not None:
        trans = _OCTAHEDRAL_MATCHINGS[0]
    else:
        # AtomWorks can initialize optional ML backends on import. Only this
        # untagged metal geometry needs its element table.
        from atomworks.constants import METAL_ELEMENTS

        canon = Chem.CanonicalRankAtoms(rd, breakTies=False)
        ties = Chem.CanonicalRankAtoms(rd, breakTies=True)
        sites = tuple(sorted(neighbors, key=lambda idx: (canon[idx], ties[idx])))
        nb_set = set(neighbors)
        blocked = {v} | {
            a.GetIdx() for a in rd.GetAtoms() if a.GetSymbol().upper() in METAL_ELEMENTS
        }
        short: dict[tuple[int, int], int] = {}
        for start in neighbors:
            visited, queue = blocked | {start}, deque([(start, 0)])
            while queue:
                node, dist = queue.popleft()
                nd = dist + 1
                for nbr in rd.GetAtomWithIdx(node).GetNeighbors():
                    nxt = nbr.GetIdx()
                    if nxt in nb_set and nxt != start:
                        pair = (start, nxt) if start < nxt else (nxt, start)
                        short[pair] = min(short.get(pair, nd), nd)
                    if nxt not in visited:
                        visited.add(nxt)
                        if nd < 4:
                            queue.append((nxt, nd))

        def cost(m: _Matching):
            n_short = pen = 0
            pairs = []
            for p, q in m:
                u, w = sites[p], sites[q]
                if (d := short.get((u, w) if u < w else (w, u))) is not None:
                    n_short, pen = n_short + 1, pen + 5 - d
                cu, cw = canon[u], canon[w]
                pairs.append((cu, cw) if cu < cw else (cw, cu))
            return (n_short, pen, tuple(sorted(pairs)))

        trans = min(_OCTAHEDRAL_MATCHINGS, key=cost)
    return [
        (sites[i], v, sites[j], 180.0 if (i, j) in trans else 90.0)
        for i, j in combinations(range(len(sites)), 2)
    ]


def _bonds_angles(rd, elements, props=_UNSET):  # noqa: C901
    pt = Chem.GetPeriodicTable() if props is _UNSET else None
    bonds, angles = [], []
    for b in rd.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        if props is _UNSET:
            sh = _BOND_ORDER_SHORTENING.get(b.GetBondTypeAsDouble(), 0.0)
            d = pt.GetRcovalent(elements[i]) + pt.GetRcovalent(elements[j]) - sh
        elif p := props.GetMMFFBondStretchParams(rd, i, j):
            d = p[2]
        else:
            continue
        bonds.append((i, j, d))
    for atom in rd.GetAtoms():
        if (deg := atom.GetDegree()) < 2:
            continue
        v, nb = atom.GetIdx(), [x.GetIdx() for x in atom.GetNeighbors()]
        if deg == 6:
            angles.extend(_octahedral_angles(rd, atom, nb))
        elif deg == 5:
            if (
                tb := _ordered_neighbors(atom, _CT.CHI_TRIGONALBIPYRAMIDAL)
            ) is not None:
                ax, eq = (tb[0], tb[4]), tb[1:4]
            else:
                nb = sorted(nb, key=lambda k: -_ELECTRONEGATIVITY.get(elements[k], 2.5))
                ax, eq = nb[:2], nb[2:]
            angles.append((ax[0], v, ax[1], 180.0))
            angles.extend((x, v, y, 90.0) for x, y in product(ax, eq))
            angles.extend((a, v, b, 120.0) for a, b in combinations(eq, 2))
        elif props is not _UNSET:
            angles.extend(
                (a, v, b, p[2])
                for a, b in combinations(nb, 2)
                if (p := props.GetMMFFAngleBendParams(rd, a, v, b)) and p[2] > 0
            )
        elif deg <= 4:
            th = _HYB_ANGLE.get(atom.GetHybridization(), 109.5)
            angles.extend((a, v, b, th) for a, b in combinations(nb, 2))
    return bonds, angles


def _mmff_bonds_angles(rd: Chem.Mol, props, elements=None):
    els = [a.GetAtomicNum() for a in rd.GetAtoms()] if elements is None else elements
    return _bonds_angles(rd, els, props)


def _planar_systems(rd: Chem.Mol, bonds):
    """Fused planar atom sets and their first-shell-neighbor extensions."""
    connected, planar = UnionFind(), set()
    seeds = [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in rd.GetBonds()
        if b.GetIsAromatic()
    ]
    for ring in rd.GetRingInfo().AtomRings():
        if len(ring) <= 7 and all(
            (at := rd.GetAtomWithIdx(a)).GetIsAromatic()
            or at.GetHybridization() == _HYB.SP2
            for a in ring
        ):
            seeds.append(ring)
    for grp in seeds:
        connected.union(*grp)
        planar.update(grp)
    groups: dict[int, list] = {}
    for a in planar:
        groups.setdefault(connected[a], []).append(a)
    comps = [tuple(sorted(v)) for v in groups.values() if len(v) >= 3]
    nbr = [set() for _ in range(rd.GetNumAtoms())]
    for i, j, _ in bonds:
        nbr[i].add(j)
        nbr[j].add(i)
    return comps, [tuple(sorted(set(c).union(*(nbr[a] for a in c)))) for c in comps]


def _prefix_matches(candidate: Chem.Mol, target: Chem.Mol) -> bool:
    if candidate.GetNumAtoms() > target.GetNumAtoms():
        return False
    same_el = all(
        a.GetAtomicNum() == b.GetAtomicNum()
        for a, b in zip(candidate.GetAtoms(), target.GetAtoms())
    )
    return same_el and all(
        target.GetBondBetweenAtoms(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) is not None
        for b in candidate.GetBonds()
    )


def _substituents(mol: Chem.Mol, center: int, other: int) -> list[int]:
    return [
        n.GetIdx()
        for n in mol.GetAtomWithIdx(center).GetNeighbors()
        if n.GetIdx() != other
    ]


def _double_bond_stereo(smiles: str, rd: Chem.Mol) -> dict:  # noqa: C901
    """Cis/trans the SMILES declares mapped into ``rd``'s atom order."""
    if (src := Chem.MolFromSmiles(smiles, sanitize=False)) is None:
        return {}
    Chem.SetBondStereoFromDirections(src)
    if _prefix_matches(src, rd):
        s2r = {k: k for k in range(src.GetNumAtoms())}
    elif any(a.GetAtomicNum() == 1 for a in src.GetAtoms()):
        for a in src.GetAtoms():
            a.SetIntProp("_src_idx", a.GetIdx())
        stripped = Chem.Mol(src)
        try:
            Chem.SanitizeMol(stripped)
            stripped = Chem.RemoveHs(stripped)
        except Exception:
            return {}
        if not _prefix_matches(stripped, rd):
            return {}
        s2r = {a.GetIntProp("_src_idx"): a.GetIdx() for a in stripped.GetAtoms()}
    else:
        return {}

    def resolve(end: int, other: int, ref: int) -> tuple[int | None, bool]:
        if ref in s2r:
            return s2r[ref], False
        mapped = [s2r[k] for k in _substituents(src, end, other) if k in s2r]
        if len(mapped) == 1:
            return mapped[0], True
        subs = _substituents(rd, s2r[end], s2r[other])
        return (subs[0] if len(subs) == 1 else None), False

    cis_tag, trans_tag = Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS
    out, get_bond = {}, rd.GetBondBetweenAtoms
    for bond in src.GetBonds():
        st = bond.GetStereo()
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if st not in (cis_tag, trans_tag) or i not in s2r or j not in s2r:
            continue
        ri, rj = s2r[i], s2r[j]
        if get_bond(ri, rj) is None:
            continue
        a, d = bond.GetStereoAtoms()
        ra, fa = resolve(i, j, a)
        rd_, fd = resolve(j, i, d)
        if None not in (ra, rd_) and None not in (get_bond(ri, ra), get_bond(rj, rd_)):
            out[(ri, rj)] = (ra, rd_, (st == cis_tag) ^ fa ^ fd)
    return out


def _double_bond_torsions(rd: Chem.Mol, stereo: dict):  # noqa: C901
    ring_info, atom_rings, bond_rings = rd.GetRingInfo(), None, None

    def bulk(x, center):
        at = rd.GetAtomWithIdx(x)
        heavy = sum(
            n.GetIdx() != center and n.GetAtomicNum() > 1 for n in at.GetNeighbors()
        )
        return (at.GetAtomicNum() > 1, heavy, at.GetAtomicNum(), -x)

    out = []
    for bond in rd.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic():
            continue
        if atom_rings is None:
            atom_rings, bond_rings = ring_info.AtomRings(), ring_info.BondRings()
        cont = [r for r, bs in zip(atom_rings, bond_rings) if bond.GetIdx() in bs]
        if any(len(r) <= 7 for r in cont):
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        left, right = _substituents(rd, i, j), _substituents(rd, j, i)
        if len(left) not in (1, 2) or len(right) not in (1, 2):
            continue
        if (i, j) in stereo:
            ra, rd_, rcis = stereo[(i, j)]
        elif (j, i) in stereo:
            rd_, ra, rcis = stereo[(j, i)]
        else:
            ring, rp = min(cont, key=len, default=()), None
            if 3 <= len(ring) <= 9 and i in ring and j in ring:
                pos, nr = ring.index(i), len(ring)
                for s in (1, -1):
                    if ring[(pos + s) % nr] == j:
                        rp = (ring[(pos - s) % nr], ring[(pos + 2 * s) % nr])
                        break
            if rp is not None and rp[0] in left and rp[1] in right:
                ra, rd_, rcis = *rp, True
            else:
                ra = max(left, key=lambda x: bulk(x, i))
                rd_, rcis = max(right, key=lambda x: bulk(x, j)), False
        if ra in left and rd_ in right:
            out.extend(
                (a, i, j, d, rcis ^ (a != ra) ^ (d != rd_))
                for a, d in product(left, right)
            )
    return out


def _geometry_targets(
    rd: Chem.Mol, double_bond_stereo: Optional[dict] = None, *, mmff_props=_UNSET
) -> dict:
    els = [a.GetAtomicNum() for a in rd.GetAtoms()]
    props = (
        AllChem.MMFFGetMoleculeProperties(rd, mmffVariant="MMFF94")
        if mmff_props is _UNSET
        else mmff_props
    )
    bonds, angles = _bonds_angles(rd, els, _UNSET if props is None else props)
    comps, sets = _planar_systems(rd, bonds)
    dbonds = _double_bond_torsions(rd, double_bond_stereo or {})
    flat: dict[tuple, set] = {}
    for a, i, j, d, _ in dbonds:
        flat.setdefault((i, j), {i, j}).update((a, d))
    typed = Chem.Mol(rd)
    try:
        _assign_tmol_atom_types(typed)
    except ValueError:
        typed = None
    if typed is not None:
        bt_s, bt_d = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
        for b in rd.GetBonds():
            if (
                b.GetBondType() == bt_s
                and typed.GetBondWithIdx(b.GetIdx()).GetBondType() == bt_d
            ):
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                flat.setdefault((i, j), {i, j}).update(
                    n.GetIdx()
                    for x in (i, j)
                    for n in rd.GetAtomWithIdx(x).GetNeighbors()
                )
    sets.extend(tuple(sorted(x)) for x in flat.values())
    pt = Chem.GetPeriodicTable()
    return {
        "n": rd.GetNumAtoms(),
        "elements": els,
        "vdw": [pt.GetRvdw(z) for z in els],
        "bonds": bonds,
        "angles": angles,
        "planar_components": comps,
        "planar_sets": sets,
        "chirals": _chiral_volume_targets(rd),
        "double_bonds": dbonds,
    }


def _bounds_matrix(targets: dict, *, execution):  # noqa: C901
    n, vdw = targets["n"], np.array(targets["vdw"], float)
    L, U = vdw[:, None] + vdw[None, :], np.full((n, n), 1e5)
    L[np.diag_indices(n)] = U[np.diag_indices(n)] = 0.0
    exact = np.zeros((n, n), bool)

    def fix(i, j, d):
        L[i, j] = L[j, i] = U[i, j] = U[j, i] = d
        exact[i, j] = exact[j, i] = True

    r0, ang = {}, {}
    for i, j, d in targets["bonds"]:
        r0[(i, j)] = r0[(j, i)] = d
        fix(i, j, d)
    for i, v, j, th0 in targets["angles"]:
        ang[min(i, j), v, max(i, j)] = th0
        if not exact[i, j]:
            fix(i, j, _ideal_13_distance(r0[(i, v)], r0[(v, j)], th0))
    for comp in targets["planar_components"]:
        idx, m = {a: k for k, a in enumerate(comp)}, len(comp)
        tp = [
            (idx[a], idx[b], r0[a, b]) for a, b in combinations(comp, 2) if (a, b) in r0
        ]
        tp.extend(
            (idx[lo], idx[hi], _ideal_13_distance(r0[lo, v], r0[v, hi], th0))
            for (lo, v, hi), th0 in ang.items()
            if lo in idx and hi in idx and v in idx and (lo, v) in r0 and (v, hi) in r0
        )
        if len(tp) < m:
            continue
        Lc, Uc = np.zeros((m, m)), np.full((m, m), 1e5)
        np.fill_diagonal(Uc, 0.0)
        for i, j, t in tp:
            Lc[i, j] = Lc[j, i] = Uc[i, j] = Uc[j, i] = t
        Lc, Uc = _smooth_bounds(Lc, Uc)
        Dm, Jc = 0.5 * (Lc + Uc), np.eye(m) - 1.0 / m
        w, V = np.linalg.eigh(-0.5 * (Jc @ (Dm**2) @ Jc))
        o = np.argsort(w)[::-1][:2]
        Yc = execution.planar_refine(
            V[:, o] * np.sqrt(np.clip(w[o], 0.0, None)), tp, 150
        )
        for k, j in combinations(range(m), 2):
            fix(comp[k], comp[j], float(np.linalg.norm(Yc[k] - Yc[j])))
    for a, i, j, d, is_cis in targets.get("double_bonds", ()):
        ka, kd = (min(a, j), i, max(a, j)), (min(i, d), j, max(i, d))
        if not exact[a, d] and ka in ang and kd in ang:
            rai, rij, rjd = r0[a, i], r0[i, j], r0[j, d]
            t1, t2 = math.radians(ang[ka]), math.radians(ang[kd])
            dx = rij - rjd * math.cos(t2) - rai * math.cos(t1)
            dy = rjd * math.sin(t2) * (1.0 if is_cis else -1.0) - rai * math.sin(t1)
            fix(a, d, math.hypot(dx, dy))
    return np.minimum(L, U), U


def _smooth_lower(L, U, lower_passes: int) -> None:
    # With nonnegative U, no update can exceed the initial maximum of L.
    # Thus only columns j with U[k,j] < max(L) can improve a nonnegative L.
    if not np.signbit(L).any() and np.isfinite(L).all():
        near = U < L.max()
        np.fill_diagonal(near, False)
        if np.count_nonzero(near) < near.size // 4 and np.array_equal(L, L.T):
            neighbors = [np.flatnonzero(row) for row in near]
            for _ in range(lower_passes):
                changed = False
                for k, js in enumerate(neighbors):
                    # Symmetry makes the j=k update a no-op. Snapshot this
                    # pivot before either write, including overlapping pairs.
                    cand = L[k] - U[k, js, None]
                    rows = L[js]
                    if np.any(cand > rows):
                        L[js] = np.maximum(rows, cand)
                        L[:, js] = np.maximum(L[:, js], cand.T)
                        changed = True
                if not changed:
                    break
            return
    _smooth_lower_dense(L, U, lower_passes)


def _smooth_lower_dense(L, U, lower_passes: int) -> None:
    cand = np.empty(L.shape, dtype=np.result_type(L, U))
    for _ in range(lower_passes):
        for k in range(len(U)):
            np.subtract(L[:, k, None], U[k, None, :], out=cand)
            np.maximum(L, cand, out=L)
            np.maximum(L, cand.T, out=L)


def _smooth_bounds(L, U, lower_passes: int = 2):
    L, U = L.copy(), U.copy()
    if (
        len(U) >= 64
        and U.dtype == np.float64
        and L.dtype == np.float64
        and not U.diagonal().any()
        and np.count_nonzero(U == 0.0) == len(U)
        and not np.signbit(U).any()
        and np.isfinite(U).all()
    ):
        # Every pair already costs at most cap, so a path containing an edge
        # of weight cap cannot improve it. Mask explicitly to preserve tiny
        # positive edges. csgraph treats real zero edges as missing.
        cap = U.max()
        U = floyd_warshall(np.ma.array(U, mask=U == cap), directed=True, overwrite=True)
        np.minimum(U, cap, out=U)
        if lower_passes:
            _smooth_lower(L, U, lower_passes)
    else:
        tmp = np.empty_like(U)
        for k in range(len(U)):
            np.add(U[:, k, None], U[None, k, :], out=tmp)
            np.minimum(U, tmp, out=U)
        if lower_passes:
            _smooth_lower_dense(L, U, lower_passes)
    np.fill_diagonal(L, 0.0)
    np.minimum(L, U, out=L)
    return L, U


def _metric_embed(L, U, seed: int) -> np.ndarray:
    n = len(L)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    D, iu = np.zeros((n, n)), np.triu_indices(n, 1)
    D[iu] = rng.uniform(L[iu], U[iu])
    D2 = (D + D.T) ** 2
    rm = D2.mean(axis=1)
    G = -0.5 * (D2 - rm[:, None] - rm[None, :] + rm.mean())
    k = min(3, n)
    w, V = _scipy_eigh(G, subset_by_index=[n - k, n - 1], check_finite=False)
    coords = V[:, ::-1] * np.sqrt(np.clip(w[::-1], 0.0, None))
    return np.pad(coords, ((0, 0), (0, 3 - n))) if n < 3 else coords
