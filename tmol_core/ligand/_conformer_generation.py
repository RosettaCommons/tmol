"""Distance-geometry 3D coordinate generation for ligands.

Pipeline: MMFF ideal geometry (RDKit, read-only) -> distance-bounds matrix ->
metric-matrix embedding -> an execution-adapter stress refine (4D chiral
annealing with random restarts, then a full-weight 3D pass). MMFF-untypeable
but modelable ligands
(e.g. pentavalent phosphoranes) fall back to covalent-radius / hybridization
ideals with explicit trigonal-bipyramidal constraints.

The entry point :func:`_embed_ligand` returns coordinates only; the ligand backend
parses the SMILES, runs the force-field cleanup, and assigns charges.
"""

from __future__ import annotations

import logging
import math
from collections import deque
from typing import Optional

import numpy as np
from atomworks.constants import METAL_ELEMENTS
from rdkit import (
    Chem,
    RDLogger,
)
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

_ELECTRONEGATIVITY = {
    1: 2.20,
    6: 2.55,
    7: 3.04,
    8: 3.44,
    9: 3.98,
    15: 2.19,
    16: 2.58,
    17: 3.16,
    35: 2.96,
    53: 2.66,
}
_BOND_ORDER_SHORTENING = {1.0: 0.0, 1.5: 0.13, 2.0: 0.18, 3.0: 0.32}
_HYB_ANGLE = {
    Chem.HybridizationType.SP: 180.0,
    Chem.HybridizationType.SP2: 120.0,
    Chem.HybridizationType.SP3: 109.5,
}

# OpenSMILES TB1..TB20: each neighbor's site in (axial, eq0, eq1, eq2, axial).
# Equatorial sites run counterclockwise looking down from the first axial site.
_TB_SITES = (
    (0, 1, 2, 3, 4),
    (0, 1, 3, 2, 4),
    (0, 1, 2, 4, 3),
    (0, 1, 3, 4, 2),
    (0, 1, 4, 2, 3),
    (0, 1, 4, 3, 2),
    (0, 4, 1, 2, 3),
    (0, 4, 1, 3, 2),
    (1, 0, 2, 3, 4),
    (1, 0, 2, 4, 3),
    (1, 0, 3, 2, 4),
    (1, 0, 3, 4, 2),
    (1, 0, 4, 2, 3),
    (1, 0, 4, 3, 2),
    (1, 2, 0, 3, 4),
    (1, 2, 0, 4, 3),
    (1, 2, 3, 0, 4),
    (1, 2, 3, 4, 0),
    (1, 2, 4, 0, 3),
    (1, 2, 4, 3, 0),
)


# OpenSMILES OH1..OH30: neighbor index placed at each site in
# (ax1, eq0, eq1, eq2, eq3, ax2) order where equatorial sites run
# counterclockwise looking down from ax1 and trans pairs are (0, 5), (1, 3), (2, 4).
_OH_SITES = (
    (0, 1, 2, 3, 4, 5),
    (0, 1, 4, 3, 2, 5),
    (0, 1, 2, 3, 5, 4),
    (0, 1, 2, 4, 3, 5),
    (0, 1, 2, 5, 3, 4),
    (0, 1, 2, 4, 5, 3),
    (0, 1, 2, 5, 4, 3),
    (0, 1, 3, 2, 4, 5),
    (0, 1, 3, 2, 5, 4),
    (0, 1, 4, 2, 3, 5),
    (0, 1, 5, 2, 3, 4),
    (0, 1, 4, 2, 5, 3),
    (0, 1, 5, 2, 4, 3),
    (0, 1, 3, 4, 2, 5),
    (0, 1, 3, 5, 2, 4),
    (0, 1, 5, 3, 2, 4),
    (0, 1, 4, 5, 2, 3),
    (0, 1, 5, 4, 2, 3),
    (0, 1, 3, 4, 5, 2),
    (0, 1, 3, 5, 4, 2),
    (0, 1, 4, 3, 5, 2),
    (0, 1, 5, 3, 4, 2),
    (0, 1, 4, 5, 3, 2),
    (0, 1, 5, 4, 3, 2),
    (0, 2, 3, 4, 5, 1),
    (0, 2, 3, 5, 4, 1),
    (0, 2, 4, 3, 5, 1),
    (0, 2, 5, 3, 4, 1),
    (0, 2, 4, 5, 3, 1),
    (0, 2, 5, 4, 3, 1),
)

_UNSET = object()


def _all_perfect_matchings_6() -> tuple[tuple[tuple[int, int], ...], ...]:
    """All 15 pairings of 6 octahedral sites, starting with the canonical OH1 pairing."""
    canonical = ((0, 5), (1, 3), (2, 4))
    matchings = [canonical]

    def _gen(items: tuple[int, ...]):
        if not items:
            yield ()
            return
        first = items[0]
        for idx in range(1, len(items)):
            pair = (first, items[idx])
            rest = items[1:idx] + items[idx + 1 :]
            for tail in _gen(rest):
                yield (pair,) + tail

    for matching in _gen((0, 1, 2, 3, 4, 5)):
        if matching != canonical:
            matchings.append(matching)
    return tuple(matchings)


_OCTAHEDRAL_MATCHINGS = _all_perfect_matchings_6()


def _tb_neighbors(atom: Chem.Atom) -> tuple[int, ...] | None:
    """Five declared TB neighbors in axial/equatorial/equatorial/equatorial/axial order."""
    if (
        atom.GetDegree() != 5
        or atom.GetChiralTag() != Chem.ChiralType.CHI_TRIGONALBIPYRAMIDAL
    ):
        return None
    permutation = (
        atom.GetIntProp("_chiralPermutation")
        if atom.HasProp("_chiralPermutation")
        else 0
    )
    if permutation == 0:
        return None
    if not 1 <= permutation <= len(_TB_SITES):
        raise ValueError(
            f"Invalid trigonal-bipyramidal stereo permutation {permutation}"
        )
    neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
    sites = _TB_SITES[permutation - 1]
    return tuple(neighbors[sites.index(site)] for site in range(5))


def _oh_neighbors(atom: Chem.Atom) -> tuple[int, ...] | None:
    """Six declared octahedral neighbors in (ax1, eq0, eq1, eq2, eq3, ax2) order."""
    if atom.GetDegree() != 6 or atom.GetChiralTag() != Chem.ChiralType.CHI_OCTAHEDRAL:
        return None
    permutation = (
        atom.GetIntProp("_chiralPermutation")
        if atom.HasProp("_chiralPermutation")
        else 0
    )
    if permutation == 0:
        return None
    if not 1 <= permutation <= len(_OH_SITES):
        raise ValueError(f"Invalid octahedral stereo permutation {permutation}")
    neighbors = [n.GetIdx() for n in atom.GetNeighbors()]
    return tuple(neighbors[idx] for idx in _OH_SITES[permutation - 1])


def _embed_ligand(
    rd: Chem.Mol,
    smiles: str,
    *,
    seed: Optional[int] = None,
    execution=None,
    mmff_props=_UNSET,
):
    """Return distance-geometry coordinates for rd in an (n, 3) array.

    rd carries hydrogens and stereo tags in the final atom order; smiles shares
    that order and supplies the double-bond stereo rd may have lost.
    """
    if execution is None:
        from tmol_core.ligand.execution import current_conformer_execution

        execution = current_conformer_execution()
    if execution is None:
        from tmol_core.ligand import _numpy_conformer

        execution = _numpy_conformer
    targets = _geometry_targets(
        rd, _double_bond_stereo(smiles, rd), mmff_props=mmff_props
    )
    return _embed_coordinates(targets, seed=seed, execution=execution)


# Geometry targets (ideal distances / angles / chirality)
def _ideal_13_distance(r12: float, r23: float, theta0_deg: float) -> float:
    t = math.radians(theta0_deg)
    return math.sqrt(r12 * r12 + r23 * r23 - 2 * r12 * r23 * math.cos(t))


def _chiral_volume_targets(rd: Chem.Mol):
    """Signed chiral-volume targets (c0,c1,c2,c3,sign), read off rd."""
    stable3 = {"S"}
    tag4 = {
        Chem.ChiralType.CHI_TETRAHEDRAL_CW: 1.0,
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW: -1.0,
    }
    tag3 = {
        Chem.ChiralType.CHI_TETRAHEDRAL_CW: -1.0,
        Chem.ChiralType.CHI_TETRAHEDRAL_CCW: 1.0,
    }
    out = []
    for a in rd.GetAtoms():
        tb = _tb_neighbors(a)
        if tb is not None:
            # All five tetrahedra constrain the handedness of the full coordination shell.
            for indices, sign in (
                ((0, 1, 2, 3), -1.0),
                ((0, 1, 2, 4), -1.0),
                ((0, 1, 3, 4), 1.0),
                ((0, 2, 3, 4), -1.0),
                ((1, 2, 3, 4), -1.0),
            ):
                out.append(tuple(tb[i] for i in indices) + (sign,))
            continue
        oh = _oh_neighbors(a)
        if oh is not None:
            # Four cyclic axial-equatorial tetrahedra fix the octahedral enantiomer.
            for indices in ((0, 1, 2, 5), (0, 2, 3, 5), (0, 3, 4, 5), (0, 4, 1, 5)):
                out.append(tuple(oh[i] for i in indices) + (-1.0,))
            continue
        tag = a.GetChiralTag()
        if tag not in tag4:
            continue
        nb = [x.GetIdx() for x in a.GetNeighbors()]
        if len(nb) == 4:
            out.append(tuple(nb) + (tag4[tag],))
        elif len(nb) == 3 and a.GetSymbol() in stable3:
            out.append((a.GetIdx(),) + tuple(nb) + (tag3[tag],))
    return out


def _short_noncenter_distances(
    rd: Chem.Mol, center: int, neighbors: list[int], max_depth: int = 4
) -> dict[tuple[int, int], int]:
    """Shortest graph path length <= max_depth between neighbors excluding metals."""
    neighbor_set = set(neighbors)
    blocked = {center} | {
        atom.GetIdx()
        for atom in rd.GetAtoms()
        if atom.GetSymbol().upper() in METAL_ELEMENTS
    }
    short: dict[tuple[int, int], int] = {}
    for start in neighbors:
        visited = blocked | {start}
        queue: deque[tuple[int, int]] = deque([(start, 0)])
        while queue:
            node, dist = queue.popleft()
            if dist >= max_depth:
                continue
            next_dist = dist + 1
            for nbr in rd.GetAtomWithIdx(node).GetNeighbors():
                nxt = nbr.GetIdx()
                if nxt in neighbor_set and nxt != start:
                    pair = (min(start, nxt), max(start, nxt))
                    prev = short.get(pair)
                    if prev is None or next_dist < prev:
                        short[pair] = next_dist
                if nxt in visited:
                    continue
                visited.add(nxt)
                if next_dist < max_depth:
                    queue.append((nxt, next_dist))
    return short


def _octahedral_angles(
    rd: Chem.Mol, atom: Chem.Atom, neighbors: list[int]
) -> list[tuple[int, int, int, float]]:
    """Ideal 90/180 deg octahedral angles, honoring declared OH1..OH30 stereo and
    avoiding trans pairings across short (<=4 bond) chelate bridges otherwise."""
    v = atom.GetIdx()
    oh = _oh_neighbors(atom)
    if oh is not None:
        sites = oh
        trans_pairs = {
            (min(sites[0], sites[5]), max(sites[0], sites[5])),
            (min(sites[1], sites[3]), max(sites[1], sites[3])),
            (min(sites[2], sites[4]), max(sites[2], sites[4])),
        }
    else:
        canonical_ranks = Chem.CanonicalRankAtoms(rd, breakTies=False)
        tie_ranks = Chem.CanonicalRankAtoms(rd, breakTies=True)
        sites = tuple(
            sorted(neighbors, key=lambda idx: (canonical_ranks[idx], tie_ranks[idx]))
        )
        short = _short_noncenter_distances(rd, v, neighbors, max_depth=4)

        def _matching_cost(
            matching: tuple[tuple[int, int], ...],
        ) -> tuple[int, int, tuple[tuple[int, int], ...]]:
            n_short = 0
            penalty = 0
            pair_ranks = []
            for p, q in matching:
                u, w = sites[p], sites[q]
                d = short.get((min(u, w), max(u, w)))
                if d is not None:
                    n_short += 1
                    penalty += 5 - d
                ru, rw = canonical_ranks[u], canonical_ranks[w]
                pair_ranks.append((min(ru, rw), max(ru, rw)))
            return (n_short, penalty, tuple(sorted(pair_ranks)))

        best_matching = min(_OCTAHEDRAL_MATCHINGS, key=_matching_cost)
        trans_pairs = {
            (min(sites[p], sites[q]), max(sites[p], sites[q])) for p, q in best_matching
        }
    angles = []
    for m in range(len(sites)):
        for o in range(m + 1, len(sites)):
            pair = (min(sites[m], sites[o]), max(sites[m], sites[o]))
            angles.append(
                (sites[m], v, sites[o], 180.0 if pair in trans_pairs else 90.0)
            )
    return angles


def _tb_angles(
    atom: Chem.Atom, neighbors: list[int], elements: list[int]
) -> list[tuple[int, int, int, float]]:
    """Ideal trigonal-bipyramidal angles, honoring declared TB1..TB20 stereo."""
    v = atom.GetIdx()
    tb = _tb_neighbors(atom)
    if tb is not None:
        axial, equatorial = (tb[0], tb[4]), tb[1:4]
    else:
        ordered = sorted(
            neighbors, key=lambda k: -_ELECTRONEGATIVITY.get(elements[k], 2.5)
        )
        axial, equatorial = ordered[:2], ordered[2:]
    angles = [(axial[0], v, axial[1], 180.0)]
    for x in axial:
        for y in equatorial:
            angles.append((x, v, y, 90.0))
    for m in range(len(equatorial)):
        for o in range(m + 1, len(equatorial)):
            angles.append((equatorial[m], v, equatorial[o], 120.0))
    return angles


def _mmff_bonds_angles(rd: Chem.Mol, props, elements=None):
    if elements is None:
        elements = [a.GetAtomicNum() for a in rd.GetAtoms()]
    bonds = []
    for b in rd.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        p = props.GetMMFFBondStretchParams(rd, i, j)
        if p:
            bonds.append((i, j, p[2]))
    angles = []
    for a in rd.GetAtoms():
        v = a.GetIdx()
        nb = [x.GetIdx() for x in a.GetNeighbors()]
        if len(nb) == 6:
            angles.extend(_octahedral_angles(rd, a, nb))
        elif len(nb) == 5:
            angles.extend(_tb_angles(a, nb, elements))
        else:
            for m in range(len(nb)):
                for o in range(m + 1, len(nb)):
                    p = props.GetMMFFAngleBendParams(rd, nb[m], v, nb[o])
                    if p and p[2] > 0:
                        angles.append((nb[m], v, nb[o], p[2]))
    return bonds, angles


def _fallback_bonds_angles(rd: Chem.Mol, elements):
    """MMFF-free ideals: covalent-radius bonds, hybridization angles. Degree-5
    centers retain declared trigonal-bipyramidal stereo, otherwise choosing the
    most electronegative substituents axial. Degree-6 centers use octahedral
    angles, retaining declared octahedral stereo when present."""
    pt = Chem.GetPeriodicTable()
    bonds = []
    for b in rd.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        r0 = (
            pt.GetRcovalent(elements[i])
            + pt.GetRcovalent(elements[j])
            - _BOND_ORDER_SHORTENING.get(b.GetBondTypeAsDouble(), 0.0)
        )
        bonds.append((i, j, r0))
    angles = []
    for a in rd.GetAtoms():
        v = a.GetIdx()
        nb = [x.GetIdx() for x in a.GetNeighbors()]
        if len(nb) == 6:  # octahedral
            angles.extend(_octahedral_angles(rd, a, nb))
        elif len(nb) == 5:  # trigonal bipyramidal
            angles.extend(_tb_angles(a, nb, elements))
        elif len(nb) < 5:
            th = _HYB_ANGLE.get(a.GetHybridization(), 109.5)
            for m in range(len(nb)):
                for o in range(m + 1, len(nb)):
                    angles.append((nb[m], v, nb[o], th))
    return bonds, angles


def _planar_systems(rd: Chem.Mol, bonds):  # noqa: C901
    """Fused planar atom sets: joined by an aromatic bond or a small (<=7) all-sp2
    ring. Returns (components, components extended with first-shell neighbors)."""
    n = rd.GetNumAtoms()
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    sp2 = Chem.HybridizationType.SP2
    planar = set()
    for b in rd.GetBonds():
        if b.GetIsAromatic():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            union(i, j)
            planar.update((i, j))
    for ring in rd.GetRingInfo().AtomRings():
        if len(ring) <= 7 and all(
            rd.GetAtomWithIdx(a).GetIsAromatic()
            or rd.GetAtomWithIdx(a).GetHybridization() == sp2
            for a in ring
        ):
            for a in ring:
                union(a, ring[0])
                planar.add(a)
    groups: dict[int, list] = {}
    for a in planar:
        groups.setdefault(find(a), []).append(a)
    components = [tuple(sorted(v)) for v in groups.values() if len(v) >= 3]
    nbr: dict[int, set] = {}
    for i, j, _ in bonds:
        nbr.setdefault(i, set()).add(j)
        nbr.setdefault(j, set()).add(i)
    sets = [
        tuple(sorted(set(c) | {b for a in c for b in nbr.get(a, ())}))
        for c in components
    ]
    return components, sets


def _prefix_matches(candidate: Chem.Mol, target: Chem.Mol) -> bool:
    """Whether candidate's atoms and bond connectivity match target's prefix."""
    n_cand = candidate.GetNumAtoms()
    if n_cand > target.GetNumAtoms():
        return False
    if any(
        candidate.GetAtomWithIdx(k).GetAtomicNum()
        != target.GetAtomWithIdx(k).GetAtomicNum()
        for k in range(n_cand)
    ):
        return False
    return all(
        target.GetBondBetweenAtoms(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) is not None
        for b in candidate.GetBonds()
    )


def _double_bond_stereo(smiles: str, rd: Chem.Mol) -> dict:  # noqa: C901
    """Cis/trans the SMILES declares mapped into ``rd``'s atom order:
    {(i, j): (a, d, is_cis)}, a on i and d on j."""
    source = Chem.MolFromSmiles(smiles, sanitize=False)
    if source is None:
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
        src_to_rd = {
            stripped.GetAtomWithIdx(k).GetIntProp("_src_idx"): k
            for k in range(stripped.GetNumAtoms())
        }
    else:
        return {}

    def _resolve_ref(
        src_end: int,
        src_other: int,
        src_ref: int,
        rd_end: int,
        rd_other: int,
    ) -> tuple[int | None, bool]:
        if src_ref in src_to_rd:
            return src_to_rd[src_ref], False
        mapped_others = [
            src_to_rd[n.GetIdx()]
            for n in source.GetAtomWithIdx(src_end).GetNeighbors()
            if n.GetIdx() not in (src_other, src_ref) and n.GetIdx() in src_to_rd
        ]
        if len(mapped_others) == 1:
            return mapped_others[0], True
        rd_subs = [
            n.GetIdx()
            for n in rd.GetAtomWithIdx(rd_end).GetNeighbors()
            if n.GetIdx() != rd_other
        ]
        if len(rd_subs) == 1:
            return rd_subs[0], False
        return None, False

    out = {}
    for bond in source.GetBonds():
        stereo = bond.GetStereo()
        if stereo not in (Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS):
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if i not in src_to_rd or j not in src_to_rd:
            continue
        rd_i, rd_j = src_to_rd[i], src_to_rd[j]
        if rd.GetBondBetweenAtoms(rd_i, rd_j) is None:
            continue
        a, d = bond.GetStereoAtoms()
        rd_a, flip_a = _resolve_ref(i, j, a, rd_i, rd_j)
        rd_d, flip_d = _resolve_ref(j, i, d, rd_j, rd_i)
        if (
            rd_a is None
            or rd_d is None
            or rd.GetBondBetweenAtoms(rd_i, rd_a) is None
            or rd.GetBondBetweenAtoms(rd_j, rd_d) is None
        ):
            continue
        out[(rd_i, rd_j)] = (
            rd_a,
            rd_d,
            (stereo == Chem.BondStereo.STEREOCIS) ^ flip_a ^ flip_d,
        )
    return out


def _ring_bond_neighbors(
    ring: tuple[int, ...], i: int, j: int
) -> tuple[int, int] | None:
    """Return the ring neighbor of i and ring neighbor of j in cycle order."""
    length = len(ring)
    if length < 3:
        return None
    try:
        pos_i = ring.index(i)
        pos_j = ring.index(j)
    except ValueError:
        return None
    if (pos_i + 1) % length == pos_j:
        return ring[(pos_i - 1) % length], ring[(pos_j + 1) % length]
    if (pos_j + 1) % length == pos_i:
        return ring[(pos_i + 1) % length], ring[(pos_j - 1) % length]
    return None


def _double_bond_torsions(rd: Chem.Mol, stereo: dict):  # noqa: C901
    """(a, i, j, d, is_cis) per substituent pair across a double bond outside rings of
    up to 7 atoms; unspecified endocyclic bonds in medium rings (<=9) place ring
    neighbors cis, while other unspecified bonds put each side's bulkiest substituent
    trans."""
    ring_info = rd.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    bond_rings = ring_info.BondRings()

    def bulk(x, center):
        atom = rd.GetAtomWithIdx(x)
        heavy = sum(
            1
            for n in atom.GetNeighbors()
            if n.GetIdx() != center and n.GetAtomicNum() > 1
        )
        return (atom.GetAtomicNum() > 1, heavy, atom.GetAtomicNum(), -x)

    out = []
    for bond in rd.GetBonds():
        if bond.GetBondType() != Chem.BondType.DOUBLE or bond.GetIsAromatic():
            continue
        bond_idx = bond.GetIdx()
        containing = [
            atom_rings[r_idx]
            for r_idx, b_ring in enumerate(bond_rings)
            if bond_idx in b_ring
        ]
        if any(len(r) <= 7 for r in containing):
            continue
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        left = [
            n.GetIdx() for n in rd.GetAtomWithIdx(i).GetNeighbors() if n.GetIdx() != j
        ]
        right = [
            n.GetIdx() for n in rd.GetAtomWithIdx(j).GetNeighbors() if n.GetIdx() != i
        ]
        if not left or not right or len(left) > 2 or len(right) > 2:
            continue
        if (i, j) in stereo:
            ref_a, ref_d, ref_cis = stereo[(i, j)]
        elif (j, i) in stereo:
            ref_d, ref_a, ref_cis = stereo[(j, i)]
        else:
            smallest_ring = min(containing, key=len, default=None)
            ring_pair = (
                _ring_bond_neighbors(smallest_ring, i, j)
                if smallest_ring is not None and len(smallest_ring) <= 9
                else None
            )
            if ring_pair is not None and ring_pair[0] in left and ring_pair[1] in right:
                ref_a, ref_d = ring_pair
                ref_cis = True
            else:
                ref_a = max(left, key=lambda x: bulk(x, i))
                ref_d = max(right, key=lambda x: bulk(x, j))
                ref_cis = False
        if ref_a not in left or ref_d not in right:
            continue
        for a in left:
            for d in right:
                out.append((a, i, j, d, ref_cis ^ (a != ref_a) ^ (d != ref_d)))
    return out


def _conjugated_single_bonds(rd: Chem.Mol):
    """(i, j) for the single bonds ligand typing promotes to double (conjugated, amide)."""
    mol = Chem.Mol(rd)
    try:
        _assign_tmol_atom_types(mol)
    except ValueError:
        return []
    return [
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in rd.GetBonds()
        if b.GetBondType() == Chem.BondType.SINGLE
        and mol.GetBondWithIdx(b.GetIdx()).GetBondType() == Chem.BondType.DOUBLE
    ]


def _planar_14_distance(r_ai, r_ij, r_jd, theta_aij, theta_ijd, is_cis):
    """Distance a-d across the bond i-j at dihedral 0 (cis) or 180 (trans), degrees."""
    t1, t2 = math.radians(theta_aij), math.radians(theta_ijd)
    ax, ay = r_ai * math.cos(t1), r_ai * math.sin(t1)
    dx = r_ij - r_jd * math.cos(t2)
    dy = r_jd * math.sin(t2) * (1.0 if is_cis else -1.0)
    return math.hypot(dx - ax, dy - ay)


def _geometry_targets(
    rd: Chem.Mol, double_bond_stereo: Optional[dict] = None, *, mmff_props=_UNSET
) -> dict:
    elements = [a.GetAtomicNum() for a in rd.GetAtoms()]
    props = (
        AllChem.MMFFGetMoleculeProperties(rd, mmffVariant="MMFF94")
        if mmff_props is _UNSET
        else mmff_props
    )
    if props is not None:
        bonds, angles = _mmff_bonds_angles(rd, props, elements)
    else:
        bonds, angles = _fallback_bonds_angles(rd, elements)
    components, sets = _planar_systems(rd, bonds)
    double_bonds = _double_bond_torsions(rd, double_bond_stereo or {})
    # each double bond, and each single bond typing marks conjugated, is flat with
    # its substituents
    flat: dict[tuple, set] = {}
    for a, i, j, d, _ in double_bonds:
        flat.setdefault((i, j), {i, j}).update((a, d))
    for i, j in _conjugated_single_bonds(rd):
        flat.setdefault((i, j), {i, j}).update(
            n.GetIdx() for x in (i, j) for n in rd.GetAtomWithIdx(x).GetNeighbors()
        )
    sets = sets + [tuple(sorted(x)) for x in flat.values()]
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


# Distance-bounds matrix + smoothing + embedding
def _planar_component_distances(atoms, r0, ang, max_iters: int = 150, *, execution):
    """Given one planar ring system, compute the exact distance between
    _every_ pair of its atoms assuming it's perfectly flat.

    Do this using the same trick as the whole molecule (embed + min)
    but in 2D."""
    idx = {a: k for k, a in enumerate(atoms)}
    m = len(atoms)
    aset = set(atoms)
    tp = []
    for a in atoms:
        for b in atoms:
            if a < b and (a, b) in r0:
                tp.append((idx[a], idx[b], r0[(a, b)]))
    for (lo, v, hi), th0 in ang.items():
        if lo in aset and hi in aset and v in aset and (lo, v) in r0 and (v, hi) in r0:
            tp.append(
                (idx[lo], idx[hi], _ideal_13_distance(r0[(lo, v)], r0[(v, hi)], th0))
            )
    if len(tp) < m:
        return None
    Lc = np.zeros((m, m))
    Uc = np.full((m, m), 1e5)
    np.fill_diagonal(Uc, 0.0)
    for i, j, t in tp:
        Lc[i, j] = Lc[j, i] = Uc[i, j] = Uc[j, i] = t
    Lc, Uc = _smooth_bounds(Lc, Uc)
    Dm = 0.5 * (Lc + Uc)
    Jc = np.eye(m) - 1.0 / m
    w, V = np.linalg.eigh(-0.5 * (Jc @ (Dm**2) @ Jc))
    o = np.argsort(w)[::-1]
    Y0 = V[:, o[:2]] * np.sqrt(np.clip(w[o[:2]], 0.0, None))
    Yc = execution.planar_refine(Y0, tp, max_iters)
    return {
        (atoms[k], atoms[atom_j]): float(np.linalg.norm(Yc[k] - Yc[atom_j]))
        for k in range(m)
        for atom_j in range(k + 1, m)
    }


def _bounds_matrix(targets: dict, *, execution):
    """Build the distance bounds matrix:
    * 1-2 and 1-3 atom distances exact given ideal geometry
    * planar pairs in same ring system exact given 2D embedding
    * 1-4 pairs across an acyclic double bond exact, planar at its cis/trans
    * lower bounded given VDW radii for all others"""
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
    ang = {}
    for i, v, j, th0 in targets["angles"]:
        ang[(min(i, j), v, max(i, j))] = th0
    for i, j, d in targets["bonds"]:
        fix(i, j, d)
    for i, v, j, th0 in targets["angles"]:
        if not exact[i, j]:
            fix(i, j, _ideal_13_distance(r0[(i, v)], r0[(v, j)], th0))
    for comp in targets["planar_components"]:
        dists = _planar_component_distances(comp, r0, ang, execution=execution)
        if dists:
            for (i, j), d in dists.items():
                fix(i, j, d)
    for a, i, j, d, is_cis in targets.get("double_bonds", ()):
        key_a, key_d = (min(a, j), i, max(a, j)), (min(i, d), j, max(i, d))
        if exact[a, d] or key_a not in ang or key_d not in ang:
            continue
        fix(
            a,
            d,
            _planar_14_distance(
                r0[(a, i)], r0[(i, j)], r0[(j, d)], ang[key_a], ang[key_d], is_cis
            ),
        )
    L = np.minimum(L, U)
    return L, U


def _smooth_bounds(L, U, lower_passes: int = 2):
    """Triangle-inequality smoothing:
    * upper bound via Floyd-Warshall shortest path,
    * lower bound via the inverse triangle inequality."""
    n = len(U)
    U = U.copy()
    L = L.copy()
    for k in range(n):
        U = np.minimum(U, U[:, k, None] + U[None, k, :])
    for _ in range(lower_passes):
        for k in range(n):
            cand = L[:, k, None] - U[k, None, :]
            L = np.maximum(L, cand)
            L = np.maximum(L, cand.T)
    np.fill_diagonal(L, 0.0)
    L = np.minimum(L, U)
    return L, U


def _metric_embed(L, U, seed: int) -> np.ndarray:
    """The main embedding:
    - randomly sample distances in [L, U],
    - double-center to Gram mtx
    - eigendecomposition to get coordinates."""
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


def _chiral_ok(X: np.ndarray, chirals):
    """
    Check stereochemical agreement to target.

    returns (n_matching, n_total) chiral centers."""
    ch = np.array(chirals, float).reshape(-1, 5)
    if len(ch) == 0:
        return (0, 0)
    c = ch[:, :4].astype(int)
    v = np.einsum(
        "ij,ij->i",
        X[c[:, 1]] - X[c[:, 0]],
        np.cross(X[c[:, 2]] - X[c[:, 0]], X[c[:, 3]] - X[c[:, 0]]),
    )
    return (int(np.sum(np.sign(v) == np.sign(ch[:, 4]))), len(ch))


def _embed_coordinates(
    targets: dict, *, seed: Optional[int] = None, execution=None
) -> np.ndarray:
    """Outermost embedding loop:
    - run stage 1 from random conditions until chirals are all correct
      (at most N_RESTART times)
    - run stage 2
    - return final embedding
    """
    if execution is None:
        from tmol_core.ligand import _numpy_conformer

        execution = _numpy_conformer
    L0, U0 = _bounds_matrix(targets, execution=execution)
    L, U = _smooth_bounds(L0, U0)
    components = targets["planar_sets"]
    chirals = targets["chirals"]
    prepare = getattr(execution, "prepare_parameters", None)
    prepared = (
        prepare(L0, U0, L, U, components, chirals) if prepare is not None else None
    )
    seeds = np.random.SeedSequence(seed).generate_state(N_RESTART)
    if chirals:
        best = None
        for s in seeds:
            if prepared is not None:
                X = execution.chiral_anneal(
                    _metric_embed(L, U, int(s)),
                    L0,
                    U0,
                    L,
                    U,
                    components,
                    chirals,
                    int(s),
                    parameters=prepared,
                )
            else:
                X = execution.chiral_anneal(
                    _metric_embed(L, U, int(s)),
                    L0,
                    U0,
                    L,
                    U,
                    components,
                    chirals,
                    int(s),
                )
            n_ok, n_total = _chiral_ok(X, chirals)
            if best is None or n_ok > best[0]:
                best = (n_ok, X)
            if n_ok == n_total:
                break
        X0 = best[1]
    else:
        X0 = _metric_embed(L, U, int(seeds[0]))
    if prepared is not None:
        return execution.stress_refine(
            X0, L0, U0, L, U, components, chirals, parameters=prepared
        )
    return execution.stress_refine(X0, L0, U0, L, U, components, chirals)
