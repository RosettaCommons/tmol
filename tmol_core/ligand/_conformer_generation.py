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
from atomworks.constants import METAL_ELEMENTS
from networkx.utils import UnionFind
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from scipy.linalg import eigh as _scipy_eigh

from tmol_core.ligand._atom_typing import _assign_tmol_atom_types

RDLogger.DisableLog("rdApp.*")

logger = logging.getLogger(__name__)


# Stress-refine weights: exact (bond/angle/ring) distances tethered hard; bracket
# and vdW bounds are softer hinges (there are O(N^2) of them).
W_EXACT = 50.0
W_BOUND = 2.0
W_PLANE = 10.0
W_CHIRAL = 30.0
CHIRAL_MARGIN = 4.0  # target |chiral volume|; drives centers firmly pyramidal so
# the force-field cleanup cannot flip a near-planar stereocenter.
REFINE_ITERS = 200
STAGE_A_ITERS = 15  # LBFGS iters per 4D anneal level
STAGE_A_ANNEAL = (0.0, 0.5, 5.0, 50.0)  # 4th-dimension penalty ramp
N_RESTART = 5  # max random stage-A restarts; stop on all chiral signs correct

_ELECTRONEGATIVITY = dict(
    zip(
        (1, 6, 7, 8, 9, 15, 16, 17, 35, 53),
        (2.20, 2.55, 3.04, 3.44, 3.98, 2.19, 2.58, 3.16, 2.96, 2.66),
    )
)
_BOND_ORDER_SHORTENING = {1.0: 0.0, 1.5: 0.13, 2.0: 0.18, 3.0: 0.32}
_HYB = Chem.HybridizationType
_HYB_ANGLE = {_HYB.SP: 180.0, _HYB.SP2: 120.0, _HYB.SP3: 109.5}
_TB_SITES = tuple(
    tuple(map(int, r))
    for r in (
        "01234 01324 01243 01342 01423 01432 04123 04132 10234 10243 "
        "10324 10342 10423 10432 12034 12043 12304 12340 12403 12430"
    ).split()
)
_OH_SITES = tuple(
    tuple(map(int, r))
    for r in (
        "012345 014325 012354 012435 012534 012453 012543 013245 013254 014235 "
        "015234 014253 015243 013425 013524 015324 014523 015423 013452 013542 "
        "014352 015342 014532 015432 023451 023541 024351 025341 024531 025431"
    ).split()
)
_UNSET = object()
_Matching = tuple[tuple[int, int], ...]
_OH1_PAIRING: _Matching = ((0, 5), (1, 3), (2, 4))
_OCTAHEDRAL_MATCHINGS: tuple[_Matching, ...] = (
    _OH1_PAIRING,
    *sorted(
        {
            tuple(sorted(tuple(sorted((r[i], r[j]))) for i, j in _OH1_PAIRING))
            for r in _OH_SITES
        }
        - {_OH1_PAIRING}
    ),
)
_COORD_SPECS = MappingProxyType(
    {
        Chem.ChiralType.CHI_TRIGONALBIPYRAMIDAL: (
            tuple(tuple(r.index(i) for i in range(5)) for r in _TB_SITES),
            "trigonal-bipyramidal",
        ),
        Chem.ChiralType.CHI_OCTAHEDRAL: (_OH_SITES, "octahedral"),
    }
)


def _ordered_neighbors(atom: Chem.Atom, tag) -> tuple[int, ...] | None:
    orders, geometry = _COORD_SPECS[tag]
    if (
        atom.GetDegree() != len(orders[0])
        or atom.GetChiralTag() != tag
        or not atom.HasProp("_chiralPermutation")
        or not (perm := atom.GetIntProp("_chiralPermutation"))
    ):
        return None
    if not 1 <= perm <= len(orders):
        raise ValueError(f"Invalid {geometry} stereo permutation {perm}")
    nbrs = [n.GetIdx() for n in atom.GetNeighbors()]
    return tuple(nbrs[idx] for idx in orders[perm - 1])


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
        from tmol_core.ligand.execution import current_conformer_execution

        if (execution := current_conformer_execution()) is None:
            from tmol_core.ligand import _numpy_conformer

            execution = _numpy_conformer
    targets = _geometry_targets(
        rd, _double_bond_stereo(smiles, rd), mmff_props=mmff_props
    )
    L0, U0 = _bounds_matrix(targets, execution=execution)
    L, U = _smooth_bounds(L0, U0)
    inputs = (L0, U0, L, U, targets["planar_sets"], (chirals := targets["chirals"]))
    prepare = getattr(execution, "prepare_parameters", None)
    extra = (
        {"parameters": p}
        if prepare is not None and (p := prepare(*inputs)) is not None
        else {}
    )
    seeds = np.random.SeedSequence(seed).generate_state(N_RESTART)
    if not chirals:
        return execution.stress_refine(
            _metric_embed(L, U, int(seeds[0])), *inputs, **extra
        )
    ch = np.array(chirals, float).reshape(-1, 5)
    c, signs, best = ch[:, :4].astype(int), np.sign(ch[:, 4]), (-1, None)
    for s in map(int, seeds):
        X = execution.chiral_anneal(_metric_embed(L, U, s), *inputs, s, **extra)
        v = np.einsum(
            "ij,ij->i",
            X[c[:, 1]] - X[c[:, 0]],
            np.cross(X[c[:, 2]] - X[c[:, 0]], X[c[:, 3]] - X[c[:, 0]]),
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
    ct = Chem.ChiralType
    tag4 = {ct.CHI_TETRAHEDRAL_CW: 1.0, ct.CHI_TETRAHEDRAL_CCW: -1.0}
    out = []
    for a in rd.GetAtoms():
        tag = a.GetChiralTag()
        if tag == ct.CHI_TRIGONALBIPYRAMIDAL and (tb := _ordered_neighbors(a, tag)):
            out.extend(
                (*q, s)
                for q, s in zip(combinations(tb, 4), (-1.0, -1.0, 1.0, -1.0, -1.0))
            )
        elif tag == ct.CHI_OCTAHEDRAL and (oh := _ordered_neighbors(a, tag)):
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
    """Ideal 90/180 deg octahedral angles, honoring declared OH1..OH30 stereo and
    avoiding trans pairings across short (<=4 bond) chelate bridges otherwise."""
    v = atom.GetIdx()
    sites = _ordered_neighbors(atom, Chem.ChiralType.CHI_OCTAHEDRAL)
    if sites is not None:
        trans_sites = _OCTAHEDRAL_MATCHINGS[0]
    else:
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
                nxt_d = dist + 1
                for nbr in rd.GetAtomWithIdx(node).GetNeighbors():
                    nxt = nbr.GetIdx()
                    if nxt in nb_set and nxt != start:
                        pair = (min(start, nxt), max(start, nxt))
                        short[pair] = min(short.get(pair, nxt_d), nxt_d)
                    if nxt not in visited:
                        visited.add(nxt)
                        if nxt_d < 4:
                            queue.append((nxt, nxt_d))
            del visited, queue
        del nb_set, blocked

        def cost(matching: _Matching) -> tuple[int, int, _Matching]:
            n_short = penalty = 0
            canon_pairs = []
            for p, q in matching:
                u, w = sites[p], sites[q]
                if (d := short.get((u, w) if u < w else (w, u))) is not None:
                    n_short += 1
                    penalty += 5 - d
                cu, cw = canon[u], canon[w]
                canon_pairs.append((cu, cw) if cu < cw else (cw, cu))
            canon_pairs.sort()
            return (n_short, penalty, tuple(canon_pairs))

        trans_sites = min(_OCTAHEDRAL_MATCHINGS, key=cost)
    return [
        (sites[i], v, sites[j], 180.0 if (i, j) in trans_sites else 90.0)
        for i, j in combinations(range(len(sites)), 2)
    ]


def _bonds_angles(rd, elements, props=_UNSET):  # noqa: C901
    pt = Chem.GetPeriodicTable() if props is _UNSET else None
    bonds = []
    for bond in rd.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if props is _UNSET:
            length = (
                pt.GetRcovalent(elements[i])
                + pt.GetRcovalent(elements[j])
                - _BOND_ORDER_SHORTENING.get(bond.GetBondTypeAsDouble(), 0.0)
            )
        elif params := props.GetMMFFBondStretchParams(rd, i, j):
            length = params[2]
        else:
            continue
        bonds.append((i, j, length))

    angles = []
    for atom in rd.GetAtoms():
        if (deg := atom.GetDegree()) < 2:
            continue
        v, nb = atom.GetIdx(), [x.GetIdx() for x in atom.GetNeighbors()]
        if deg == 6:
            angles.extend(_octahedral_angles(rd, atom, nb))
        elif deg == 5:
            if (
                tb := _ordered_neighbors(atom, Chem.ChiralType.CHI_TRIGONALBIPYRAMIDAL)
            ) is not None:
                axial, eq = (tb[0], tb[4]), tb[1:4]
            else:
                ordered = sorted(
                    nb, key=lambda k: -_ELECTRONEGATIVITY.get(elements[k], 2.5)
                )
                axial, eq = ordered[:2], ordered[2:]
            angles.extend(
                [
                    (axial[0], v, axial[1], 180.0),
                    *((x, v, y, 90.0) for x, y in product(axial, eq)),
                    *((a, v, b, 120.0) for a, b in combinations(eq, 2)),
                ]
            )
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
    return _bonds_angles(
        rd,
        [a.GetAtomicNum() for a in rd.GetAtoms()] if elements is None else elements,
        props,
    )


def _planar_systems(rd: Chem.Mol, bonds):  # noqa: C901
    """Fused planar atom sets: joined by an aromatic bond or a small (<=7) all-sp2
    ring. Returns (components, components extended with first-shell neighbors)."""
    connected, planar = UnionFind(), set()
    for b in rd.GetBonds():
        if b.GetIsAromatic():
            pair = (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            connected.union(*pair)
            planar.update(pair)
    for ring in rd.GetRingInfo().AtomRings():
        if len(ring) <= 7 and all(
            (at := rd.GetAtomWithIdx(a)).GetIsAromatic()
            or at.GetHybridization() == _HYB.SP2
            for a in ring
        ):
            connected.union(*ring)
            planar.update(ring)
    groups: dict[int, list] = {}
    for a in planar:
        groups.setdefault(connected[a], []).append(a)
    components = [tuple(sorted(v)) for v in groups.values() if len(v) >= 3]
    nbr = [set() for _ in range(rd.GetNumAtoms())]
    for i, j, _ in bonds:
        nbr[i].add(j)
        nbr[j].add(i)
    return components, [
        tuple(sorted(set(c).union(*(nbr[a] for a in c)))) for c in components
    ]


def _prefix_matches(candidate: Chem.Mol, target: Chem.Mol) -> bool:
    return (
        candidate.GetNumAtoms() <= target.GetNumAtoms()
        and all(
            a.GetAtomicNum() == b.GetAtomicNum()
            for a, b in zip(candidate.GetAtoms(), target.GetAtoms())
        )
        and all(
            target.GetBondBetweenAtoms(b.GetBeginAtomIdx(), b.GetEndAtomIdx())
            is not None
            for b in candidate.GetBonds()
        )
    )


def _substituents(mol: Chem.Mol, center: int, other: int) -> list[int]:
    return [
        n.GetIdx()
        for n in mol.GetAtomWithIdx(center).GetNeighbors()
        if n.GetIdx() != other
    ]


def _double_bond_stereo(smiles: str, rd: Chem.Mol) -> dict:  # noqa: C901
    """Cis/trans the SMILES declares mapped into ``rd``'s atom order."""
    if (source := Chem.MolFromSmiles(smiles, sanitize=False)) is None:
        return {}
    Chem.SetBondStereoFromDirections(source)
    if _prefix_matches(source, rd):
        src_to_rd = {k: k for k in range(source.GetNumAtoms())}
    elif any(a.GetAtomicNum() == 1 for a in source.GetAtoms()):
        for atom in source.GetAtoms():
            atom.SetIntProp("_src_idx", atom.GetIdx())
        stripped = Chem.Mol(source)
        try:
            Chem.SanitizeMol(stripped)
            stripped = Chem.RemoveHs(stripped)
        except Exception:
            return {}
        if not _prefix_matches(stripped, rd):
            return {}
        src_to_rd = {a.GetIntProp("_src_idx"): a.GetIdx() for a in stripped.GetAtoms()}
    else:
        return {}

    def resolve(end: int, other: int, ref: int) -> tuple[int | None, bool]:
        if ref in src_to_rd:
            return src_to_rd[ref], False
        mapped = [
            src_to_rd[k] for k in _substituents(source, end, other) if k in src_to_rd
        ]
        if len(mapped) == 1:
            return mapped[0], True
        subs = _substituents(rd, src_to_rd[end], src_to_rd[other])
        return (subs[0] if len(subs) == 1 else None), False

    out = {}
    for bond in source.GetBonds():
        stereo = bond.GetStereo()
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (
            stereo not in (Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS)
            or i not in src_to_rd
            or j not in src_to_rd
            or rd.GetBondBetweenAtoms(rd_i := src_to_rd[i], rd_j := src_to_rd[j])
            is None
        ):
            continue
        a, d = bond.GetStereoAtoms()
        rd_a, flip_a = resolve(i, j, a)
        rd_d, flip_d = resolve(j, i, d)
        if None not in (rd_a, rd_d) and None not in (
            rd.GetBondBetweenAtoms(rd_i, rd_a),
            rd.GetBondBetweenAtoms(rd_j, rd_d),
        ):
            out[(rd_i, rd_j)] = (
                rd_a,
                rd_d,
                (stereo == Chem.BondStereo.STEREOCIS) ^ flip_a ^ flip_d,
            )
    return out


def _double_bond_torsions(rd: Chem.Mol, stereo: dict):  # noqa: C901
    ring_info = rd.GetRingInfo()
    atom_rings = bond_rings = None

    def bulk(x, center):
        atom = rd.GetAtomWithIdx(x)
        heavy = sum(
            n.GetIdx() != center and n.GetAtomicNum() > 1 for n in atom.GetNeighbors()
        )
        return (atom.GetAtomicNum() > 1, heavy, atom.GetAtomicNum(), -x)

    out = []
    for bond in rd.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic():
            continue
        if atom_rings is None:
            atom_rings, bond_rings = ring_info.AtomRings(), ring_info.BondRings()
        containing = [r for r, bs in zip(atom_rings, bond_rings) if bond.GetIdx() in bs]
        if any(len(r) <= 7 for r in containing):
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        left, right = _substituents(rd, i, j), _substituents(rd, j, i)
        if len(left) not in (1, 2) or len(right) not in (1, 2):
            continue
        if (i, j) in stereo:
            ref_a, ref_d, ref_cis = stereo[(i, j)]
        elif (j, i) in stereo:
            ref_d, ref_a, ref_cis = stereo[(j, i)]
        else:
            ring = min(containing, key=len, default=())
            ring_pair = None
            if 3 <= len(ring) <= 9 and i in ring and j in ring:
                pos, n_r = ring.index(i), len(ring)
                ring_pair = next(
                    (
                        (ring[(pos - s) % n_r], ring[(pos + 2 * s) % n_r])
                        for s in (1, -1)
                        if ring[(pos + s) % n_r] == j
                    ),
                    None,
                )
            if ring_pair is not None and ring_pair[0] in left and ring_pair[1] in right:
                ref_a, ref_d, ref_cis = *ring_pair, True
            else:
                ref_a, ref_d, ref_cis = (
                    max(left, key=lambda x: bulk(x, i)),
                    max(right, key=lambda x: bulk(x, j)),
                    False,
                )
        if ref_a in left and ref_d in right:
            out.extend(
                (a, i, j, d, ref_cis ^ (a != ref_a) ^ (d != ref_d))
                for a, d in product(left, right)
            )
    return out


def _geometry_targets(
    rd: Chem.Mol, double_bond_stereo: Optional[dict] = None, *, mmff_props=_UNSET
) -> dict:
    elements = [a.GetAtomicNum() for a in rd.GetAtoms()]
    props = (
        AllChem.MMFFGetMoleculeProperties(rd, mmffVariant="MMFF94")
        if mmff_props is _UNSET
        else mmff_props
    )
    bonds, angles = _bonds_angles(rd, elements, props if props is not None else _UNSET)
    components, sets = _planar_systems(rd, bonds)
    double_bonds = _double_bond_torsions(rd, double_bond_stereo or {})
    flat: dict[tuple, set] = {}
    for a, i, j, d, _ in double_bonds:
        flat.setdefault((i, j), {i, j}).update((a, d))
    typed_mol = Chem.Mol(rd)
    try:
        _assign_tmol_atom_types(typed_mol)
    except ValueError:
        typed_mol = None
    if typed_mol is not None:
        for b in rd.GetBonds():
            if (
                b.GetBondType() == Chem.BondType.SINGLE
                and typed_mol.GetBondWithIdx(b.GetIdx()).GetBondType()
                == Chem.BondType.DOUBLE
            ):
                i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
                flat.setdefault((i, j), {i, j}).update(
                    n.GetIdx()
                    for x in (i, j)
                    for n in rd.GetAtomWithIdx(x).GetNeighbors()
                )
    sets.extend(tuple(sorted(x)) for x in flat.values())
    pt = Chem.GetPeriodicTable()
    return dict(
        n=rd.GetNumAtoms(),
        elements=elements,
        vdw=[pt.GetRvdw(z) for z in elements],
        bonds=bonds,
        angles=angles,
        planar_components=components,
        planar_sets=sets,
        chirals=_chiral_volume_targets(rd),
        double_bonds=double_bonds,
    )


def _bounds_matrix(targets: dict, *, execution):  # noqa: C901
    n = targets["n"]
    vdw = np.array(targets["vdw"], float)
    L = vdw[:, None] + vdw[None, :]
    U = np.full((n, n), 1e5)
    np.fill_diagonal(L, 0.0)
    np.fill_diagonal(U, 0.0)
    exact = np.zeros((n, n), bool)

    def fix(i, j, d):
        L[i, j] = L[j, i] = U[i, j] = U[j, i] = d
        exact[i, j] = exact[j, i] = True

    r0 = {}
    for i, j, d in targets["bonds"]:
        r0[(i, j)] = r0[(j, i)] = d
        fix(i, j, d)
    ang = {}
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
        key_a, key_d = (min(a, j), i, max(a, j)), (min(i, d), j, max(i, d))
        if not exact[a, d] and key_a in ang and key_d in ang:
            r_ai, r_ij, r_jd = r0[a, i], r0[i, j], r0[j, d]
            t1, t2 = math.radians(ang[key_a]), math.radians(ang[key_d])
            ax, ay = r_ai * math.cos(t1), r_ai * math.sin(t1)
            dx = r_ij - r_jd * math.cos(t2)
            dy = r_jd * math.sin(t2) * (1.0 if is_cis else -1.0)
            fix(a, d, math.hypot(dx - ax, dy - ay))
    return np.minimum(L, U), U


def _smooth_bounds(L, U, lower_passes: int = 2):
    L, U = L.copy(), U.copy()
    for k in range(len(U)):
        np.minimum(U, U[:, k, None] + U[None, k, :], out=U)
    for _ in range(lower_passes):
        for k in range(len(U)):
            cand = L[:, k, None] - U[k, None, :]
            np.maximum(L, cand, out=L)
            np.maximum(L, cand.T, out=L)
    np.fill_diagonal(L, 0.0)
    np.minimum(L, U, out=L)
    return L, U


def _metric_embed(L, U, seed: int) -> np.ndarray:
    n = len(L)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float64)
    rng = np.random.default_rng(seed)
    D = np.zeros((n, n))
    iu = np.triu_indices(n, 1)
    D[iu] = rng.uniform(L[iu], U[iu])
    D = D + D.T
    D2 = D * D
    row_mean = D2.mean(axis=1)
    G = -0.5 * (D2 - row_mean[:, None] - row_mean[None, :] + row_mean.mean())
    k = min(3, n)
    w, V = _scipy_eigh(G, subset_by_index=[n - k, n - 1], check_finite=False)
    coords = V[:, ::-1] * np.sqrt(np.clip(w[::-1], 0.0, None))
    return np.pad(coords, ((0, 0), (0, 3 - n))) if n < 3 else coords
