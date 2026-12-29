"""Repairs for source files with incomplete coordinates, charges or bond orders.
An input-cleanup policy for the formats TMol reads, not general bond perception."""

import logging
from itertools import combinations

import biotite.structure as struc
import networkx as nx
import numpy as np
from atomworks.constants import HYDROGEN_LIKE_SYMBOLS
from rdkit import Chem

from tmol_core.chemical.icoor_tree import _vertex_angle

logger = logging.getLogger(__name__)

# C-O <= 1.36 A indicates double/delocalized rather than hydroxyl; planar sp2 sum >= 355 deg.
_CARBOXYL_CO_MAX = 1.36
_SP2_ANGLE_SUM_MIN = 355.0

_DELOCALIZED_VALENCE = {"P": 5, "S": 6, "C": 4, "N": 4}
_DELOCALIZED_ANION = {"O": -1, "S": -1, "N": 0}
_NEUTRAL_VALENCE = {"N": 3, "O": 2, "P": 5, "S": 6, "C": 4}
_OXYACID_CENTER_VALENCES = {"C": (4,), "P": (3, 5), "S": (2, 4, 6)}
_INTEGER_BOND_ORDER = {
    int(struc.BondType.SINGLE): 1,
    int(struc.BondType.DOUBLE): 2,
    int(struc.BondType.TRIPLE): 3,
}


def _bond_pair(bond: Chem.Bond) -> frozenset[int]:
    return frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))


def _fit_missing_coordinates(graph, missing, ideal, observed):
    """Fit each missing fragment to nearby atoms, leaving supplied positions alone."""
    if not missing <= ideal.keys():
        return None
    placed = {}
    for group in nx.connected_components(graph.subgraph(missing)):
        fitted = _fit_fragment(graph, group, ideal, observed)
        if fitted is None:
            return None
        placed.update(fitted)
    return placed


def _fit_fragment(graph, group, ideal, observed):
    """Expand by bond distance until the anchors determine a proper rotation."""
    attachments = nx.node_boundary(graph, group)
    available = ideal.keys() & observed.keys()
    if not attachments <= available:
        return None
    anchors = []
    for layer in nx.bfs_layers(graph, group):
        anchors.extend(sorted(available.intersection(layer)))
        if len(anchors) < 3:
            continue
        source = np.array([ideal[n] for n in anchors])
        target = np.array([observed[n] for n in anchors])
        if not np.isfinite(target).all():
            return None
        # Pin a single attachment so observed geometry differences do not stretch the bond.
        src, dst = (
            (source[0], target[0])
            if len(attachments) == 1
            else (source.mean(0), target.mean(0))
        )
        u, s, vt = np.linalg.svd((source - src).T @ (target - dst))
        if s[1] <= s[0] * np.finfo(s.dtype).eps:
            continue
        rotation = vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
        return {n: (ideal[n] - src) @ rotation.T + dst for n in group}
    return None


def _delocalized_neighbors(center, delocalized_bonds):
    """Neighbors sharing a delocalized bond with ``center`` only, ring or not (3GE7)."""
    cid = center.GetIdx()
    neighbors = []
    for atom in center.GetNeighbors():
        aid = atom.GetIdx()
        if frozenset((cid, aid)) not in delocalized_bonds:
            continue
        if any(
            _bond_pair(b) in delocalized_bonds and b.GetOtherAtomIdx(aid) != cid
            for b in atom.GetBonds()
        ):
            return []
        neighbors.append(atom)
    return neighbors


def _localize(center, neighbors, n_double, conf, charge, charges, synthesized):
    """Write ``n_double`` X=Y plus single bonds, charging the unprotonated remainder."""
    cid = center.GetIdx()
    if conf is not None:
        origin = np.asarray(conf.GetAtomPosition(cid))
        neighbors = sorted(
            neighbors,
            key=lambda a: float(
                np.linalg.norm(np.asarray(conf.GetAtomPosition(a.GetIdx())) - origin)
            ),
        )
    center.SetIsAromatic(False)

    def demanded_charge(atom, order):
        neutral = _NEUTRAL_VALENCE.get(atom.GetSymbol())
        if neutral is None:
            return 0
        aid = atom.GetIdx()
        used = order + sum(
            b.GetBondTypeAsDouble()
            for b in atom.GetBonds()
            if b.GetOtherAtomIdx(aid) != cid
            and b.GetBondType() != Chem.BondType.AROMATIC
        )
        return int(used - neutral)

    def wants_double(atom):
        need = demanded_charge(atom, 2)
        declared = charges.get(atom.GetIdx())
        return (need <= 0) if declared is None else (declared == need)

    # Uncharged guanidinium has no neutral option, so geometry decides.
    undeclared = [a for a in neighbors if a.GetIdx() not in charges]
    eligible = [a for a in neighbors if wants_double(a)] or undeclared or neighbors
    doubled = {a.GetIdx() for a in eligible[: min(n_double, len(eligible))]}

    mol = center.GetOwningMol()
    for atom in neighbors:
        aid = atom.GetIdx()
        bond = mol.GetBondBetweenAtoms(cid, aid)
        bond.SetIsAromatic(False)
        atom.SetIsAromatic(False)
        double = aid in doubled
        bond.SetBondType(Chem.BondType.DOUBLE if double else Chem.BondType.SINGLE)
        if aid in charges:
            continue
        nbrs = atom.GetNeighbors()
        if any(n.GetAtomicNum() == 1 for n in nbrs):
            assigned = demanded_charge(atom, 2 if double else 1)
        elif double or sum(1 for n in nbrs if n.GetAtomicNum() != 1) > 1:
            assigned = 0
        else:
            assigned = charge
        atom.SetFormalCharge(assigned)
        synthesized[aid] = assigned

    if cid not in charges:
        center.UpdatePropertyCache(strict=False)
        used = (
            sum(b.GetBondTypeAsDouble() for b in center.GetBonds())
            + center.GetTotalNumHs()
        )
        neutral = _NEUTRAL_VALENCE.get(center.GetSymbol())
        assigned = int(used - neutral) if neutral is not None else 0
        center.SetFormalCharge(assigned)
        if assigned:
            synthesized[cid] = assigned


def _infer_oxyacid_bonds(mol, charges, delocalized_bonds, synthesized=None):
    """Localize delocalized bonds (carboxylate, phosphonate, sulfonate, nitro, amidine)."""
    synthesized = {} if synthesized is None else synthesized
    mol.UpdatePropertyCache(strict=False)
    if not delocalized_bonds:
        return
    conf = mol.GetConformer() if mol.GetNumConformers() else None
    for center in mol.GetAtoms():
        neighbors = _delocalized_neighbors(center, delocalized_bonds)
        if len(neighbors) < 2 or len({a.GetSymbol() for a in neighbors}) != 1:
            continue
        anion = _DELOCALIZED_ANION.get(neighbors[0].GetSymbol())
        valence = _DELOCALIZED_VALENCE.get(center.GetSymbol())
        if anion is None or valence is None:
            continue
        spent = sum(
            b.GetBondTypeAsDouble()
            for b in center.GetBonds()
            if _bond_pair(b) not in delocalized_bonds
        )
        n_double = int(valence - spent - len(neighbors))
        if 0 < n_double <= len(neighbors):
            _localize(center, neighbors, n_double, conf, anion, charges, synthesized)
    mol.UpdatePropertyCache(strict=False)


def _infer_carboxylate_bonds(rw: Chem.RWMol, conf: Chem.Conformer) -> int:
    """Localize planar carbons with two short terminal C-O bonds as carboxylates."""
    delocalized = set()
    for atom in rw.GetAtoms():
        if atom.GetAtomicNum() != 6 or atom.GetDegree() != 3:
            continue
        c = atom.GetIdx()
        nbrs = atom.GetNeighbors()
        term_k = [
            k
            for k, nb in enumerate(nbrs)
            if nb.GetAtomicNum() == 8 and nb.GetDegree() == 1
        ]
        if len(term_k) != 2:
            continue
        cpos = np.asarray(conf.GetAtomPosition(c))
        npos: list[np.ndarray | None] = [None, None, None]
        for k in term_k:
            p = np.asarray(conf.GetAtomPosition(nbrs[k].GetIdx()))
            if not (0 < float(np.linalg.norm(p - cpos)) <= _CARBOXYL_CO_MAX):
                break
            npos[k] = p
        else:
            other_k = 3 - term_k[0] - term_k[1]
            p = np.asarray(conf.GetAtomPosition(nbrs[other_k].GetIdx()))
            d = float(np.linalg.norm(p - cpos))
            if not (np.isfinite(d) and d > 0):
                continue
            npos[other_k] = p
            angle_sum = sum(
                np.degrees(_vertex_angle(npos[i], cpos, npos[j]))
                for i, j in combinations(range(3), 2)
            )
            if angle_sum < _SP2_ANGLE_SUM_MIN:
                continue
            delocalized.update(frozenset((c, nbrs[k].GetIdx())) for k in term_k)
            logger.info("inferring COO- from geometry (carbon atom idx %d)", c)
    if delocalized:
        _infer_oxyacid_bonds(rw, {}, delocalized)
    return len(delocalized) // 2


def _localize_overvalent_centers(mol: Chem.Mol) -> None:
    """Localize terminal double bonds that put a center past its valence (e.g. N(=O)=O)."""
    delocalized = set()
    for atom in mol.GetAtoms():
        bonds = atom.GetBonds()
        doubles = [
            b
            for b in bonds
            if b.GetBondType() == Chem.BondType.DOUBLE
            and b.GetOtherAtom(atom).GetDegree() == 1
        ]
        most = _DELOCALIZED_VALENCE.get(atom.GetSymbol())
        if (
            len(doubles) > 1
            and most is not None
            and sum(b.GetBondTypeAsDouble() for b in bonds) > most
        ):
            delocalized.update(_bond_pair(b) for b in doubles)
    if delocalized:
        _infer_oxyacid_bonds(mol, {}, delocalized)


def _correct_carboxylate_bond_orders(mol: Chem.Mol) -> Chem.Mol:
    """A sanitized copy with geometry-repaired carboxylates, else ``mol``."""
    if mol.GetNumConformers() == 0:
        return mol
    rw = Chem.RWMol(mol)
    if _infer_carboxylate_bonds(rw, rw.GetConformer()) == 0:
        return mol
    return _sanitized(rw, mol, "geometry bond correction failed to sanitize")


def _normalize_radical_oxygens(mol: Chem.Mol) -> Chem.Mol:
    """Restore formal charge on bare radical oxygens (DUD-style ``[O]``)."""
    rw = Chem.RWMol(mol)
    changed = False
    for atom in rw.GetAtoms():
        if (
            atom.GetSymbol() == "O"
            and atom.GetDegree() == 1
            and atom.GetTotalNumHs() == 0
            and atom.GetFormalCharge() == 0
            and atom.GetNumRadicalElectrons() > 0
        ):
            atom.SetFormalCharge(-1)
            atom.SetNumRadicalElectrons(0)
            changed = True
    return (
        _sanitized(rw, mol, "Radical-oxygen normalization failed to sanitize mol")
        if changed
        else mol
    )


def _misplaced_hydrogens(atom: Chem.Atom, valence: int) -> list[int]:
    """Fewest hydrogens whose removal brings an overvalent neutral atom to an allowed valence."""
    allowed = [
        v for v in Chem.GetPeriodicTable().GetValenceList(atom.GetAtomicNum()) if v >= 0
    ]
    if atom.GetFormalCharge() != 0 or not allowed or valence in allowed:
        return []
    hydrogens = [n.GetIdx() for n in atom.GetNeighbors() if n.GetAtomicNum() == 1]
    k = next((k for k in range(1, len(hydrogens) + 1) if valence - k in allowed), None)
    if k is None:
        return []
    logger.warning(
        "atom %d (%s) has valence %d with its hydrogens; removing %d so "
        "protonation is assigned afresh",
        atom.GetIdx() + 1,
        atom.GetSymbol(),
        valence,
        k,
    )
    return hydrogens[-k:]


def _remove_misplaced_hydrogens(mol: Chem.Mol) -> Chem.Mol:
    """Drop hydrogens leaving a neutral non-aromatic atom at a disallowed valence."""
    rw = Chem.RWMol(mol)
    drop = []
    for atom in rw.GetAtoms():
        bonds = atom.GetBonds()
        if atom.GetAtomicNum() == 1 or any(
            b.GetBondType() == Chem.BondType.AROMATIC for b in bonds
        ):
            continue
        misplaced = _misplaced_hydrogens(
            atom, int(round(sum(b.GetBondTypeAsDouble() for b in bonds)))
        )
        if misplaced:
            drop.extend(misplaced)
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
    if not drop:
        return mol
    for index in sorted(drop, reverse=True):
        rw.RemoveAtom(index)
    return rw.GetMol()


def _deprotonate_overprotonated_oxyacids(
    atom_array: struc.AtomArray,
) -> tuple[struc.AtomArray, frozenset[frozenset[str]]]:
    """Strip protons from over-protonated C/P/S oxyacids and promote shortest C/P/S-O bonds."""
    if atom_array.bonds is None:
        return atom_array, frozenset()
    el = [str(e) for e in atom_array.element]
    neighbors = [{} for _ in range(len(atom_array))]
    for i, j, kind in atom_array.bonds.as_array():
        neighbors[i][j] = neighbors[j][i] = _INTEGER_BOND_ORDER.get(int(kind))

    stripped, promoted = set(), []
    for c, element in enumerate(el):
        valences, nbrs = _OXYACID_CENTER_VALENCES.get(element), neighbors[c]
        if valences is None or None in nbrs.values():
            continue
        terminal = [
            n
            for n in nbrs
            if el[n] == "O"
            and [m for m in neighbors[n] if el[m] not in ("H", "D")] == [c]
        ]
        protonated = [
            n for n in terminal if any(el[m] in ("H", "D") for m in neighbors[n])
        ]
        if not protonated:
            continue
        coord = len(nbrs)
        target = next(
            (v for v in valences if v > coord or v == coord <= valences[0]), None
        )
        if target is None:
            continue
        deficit = target - sum(nbrs.values())
        if deficit <= 0 and not any(nbrs[n] == 2 for n in protonated):
            continue
        singles = sorted(
            (n for n in terminal if nbrs[n] == 1),
            key=lambda n: np.linalg.norm(atom_array.coord[n] - atom_array.coord[c]),
        )
        if deficit > len(singles):
            continue
        logger.warning(
            "%s %s: terminal oxygens carry more protons than any oxyacid holds; "
            "removing them so protonation is assigned afresh",
            atom_array.res_name[c],
            atom_array.atom_name[c],
        )
        stripped.update(
            m for n in terminal for m in neighbors[n] if el[m] in ("H", "D")
        )
        promoted.extend((c, n) for n in singles[: max(deficit, 0)])

    if not stripped:
        return atom_array, frozenset()
    repaired = atom_array.copy()
    for c, o in promoted:
        repaired.bonds.remove_bond(c, o)
        repaired.bonds.add_bond(c, o, struc.BondType.DOUBLE)
    if "charge" in repaired.get_annotation_categories():
        for i in (
            *(c for c, _ in promoted),
            *(o for h in stripped for o in neighbors[h]),
        ):
            repaired.charge[i] = 0
    keep = np.ones(len(repaired), dtype=bool)
    keep[sorted(stripped)] = False
    names = atom_array.atom_name
    return repaired[keep], frozenset(
        frozenset((str(names[c]), str(names[o]))) for c, o in promoted
    )


def _sanitized(rw: Chem.RWMol, mol: Chem.Mol, failure: str) -> Chem.Mol:
    """The sanitized edit ``rw``, or the unedited ``mol`` (logging ``failure``)."""
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        logger.warning(failure, exc_info=True)
        return mol
    return out


def _get_absent_substitution_leaving_groups(
    template: struc.AtomArray, residue: struc.AtomArray, connection_atoms: set[str]
) -> dict[str, tuple[str, ...]]:
    """{site: unobserved terminal O/N branch} displaced by an extra bond at carbonyl C or phosphoryl P."""
    if template.bonds is None or not connection_atoms:
        return {}
    observed = set(residue.atom_name[np.isfinite(residue.coord).all(axis=-1)])
    el, names = template.element, template.atom_name
    single, double = int(struc.BondType.SINGLE), int(struc.BondType.DOUBLE)
    result = {}
    for index in np.flatnonzero(
        np.isin(el, ("C", "P")) & np.isin(names, list(connection_atoms))
    ):
        neighbors, orders = template.bonds.get_bonds(index)
        if not np.any((el[neighbors] == "O") & (orders == double)):
            continue
        candidates = []
        for nb, order in zip(neighbors, orders, strict=True):
            if order != single or el[nb] not in ("N", "O"):
                continue
            branch, _ = template.bonds.get_bonds(nb)
            if any(i != index and el[i] not in HYDROGEN_LIKE_SYMBOLS for i in branch):
                continue
            group = tuple(
                str(names[i]) for i in (nb, *(i for i in branch if i != index))
            )
            if observed.isdisjoint(group):
                candidates.append(group)
        if len(candidates) == 1:
            result[str(names[index])] = candidates[0]
    return result
