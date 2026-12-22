"""Tripos mol2 reading: atoms and bonds as written, aromatic bonds kekulized.

The ``1``/``2``/``3``/``am`` bonds of a mol2 are taken as written. Bonds typed
``ar`` are left as aromatic by :func:`_mol2_skeleton` and resolved by
:func:`_kekulize_with_charges`, which chooses single and double bonds plus the
fewest formal charges that give every atom an allowed valence and, when known,
the molecule its net charge. A neutral aromatic atom one hydrogen short takes
it implicitly, as in RDKit; in a mol2 with no hydrogens, aromatic atoms may
take any the bonds leave room for.
"""

from __future__ import annotations

import itertools
import logging
from typing import Optional

import networkx as nx
from rdkit import Chem

# Largest number of atoms whose charge one aromatic system may need changed.
_MAX_CHARGE_CHANGES = 3

# Cost of a formal charge on an aromatic atom; carbon charges are a last resort.
_CHARGE_COST_HETERO = 2
_CHARGE_COST_CARBON = 4

# Cost of each implicit H beyond an aromatic atom's fewest; cheaper than a charge.
_EXTRA_H_COST_HETERO = 1
_EXTRA_H_COST_CARBON = 3

logger = logging.getLogger(__name__)

_PERIODIC_TABLE = Chem.GetPeriodicTable()
_BOND_ORDERS = {
    "1": Chem.BondType.SINGLE,
    "2": Chem.BondType.DOUBLE,
    "3": Chem.BondType.TRIPLE,
    "am": Chem.BondType.SINGLE,
    "ar": Chem.BondType.AROMATIC,
}


def _mol2_skeleton(mol2_block: str) -> Chem.RWMol:
    """Atoms and bonds of a mol2 block; ar bonds stay AROMATIC, hydrogens explicit.

    Coordinates are zero; atom names, types, charges and coordinates are applied
    by the caller from the same text.

    Raises:
        ValueError: On an atom type without an element or an undefined bond order.
    """
    mol = Chem.RWMol()
    ids: dict[int, int] = {}
    section = ""
    for line in mol2_block.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
        elif section == "@<TRIPOS>ATOM":
            symbol = fields[5].split(".")[0]
            try:
                atom = Chem.Atom(symbol)
            except RuntimeError:
                raise ValueError(f"MOL2 atom type {fields[5]!r} names no element")
            atom.SetNoImplicit(True)
            if len(fields) >= 8:
                atom.SetProp("_TriposSubstName", fields[7])
            ids[int(fields[0])] = mol.AddAtom(atom)
        elif section == "@<TRIPOS>BOND":
            order = _BOND_ORDERS.get(fields[3])
            if order is None:
                raise ValueError(
                    f"Undefined MOL2 bond order {fields[3]!r} between atom IDs "
                    f"{fields[1]} and {fields[2]}; supply explicit chemical bond orders"
                )
            mol.AddBond(ids[int(fields[1])], ids[int(fields[2])], order)
    mol.AddConformer(Chem.Conformer(mol.GetNumAtoms()), assignId=True)
    return mol


def _mol2_atom_rows(mol2_block: str) -> list[list[str]]:
    """ATOM record fields in row order, so list index is the skeleton's atom index."""
    rows = []
    section = ""
    for line in mol2_block.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
        elif section == "@<TRIPOS>ATOM":
            rows.append(fields)
    return rows


def _mol2_formal_charges(mol2_block: str) -> dict[int, int]:
    """{Tripos atom ID: formal charge} from the UNITY_ATOM_ATTR records."""
    charges = {}
    section = ""
    atom_id = None
    for line in mol2_block.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
        elif section == "@<TRIPOS>UNITY_ATOM_ATTR":
            if fields[0].isdigit():
                atom_id = int(fields[0])
            elif fields[0] == "charge":
                charges[atom_id] = int(fields[1])
    return charges


def _drop_mol2_atoms(mol2_block: str, drop: set[int]) -> str:
    """The block without the atoms whose Tripos IDs are in drop, or their bonds."""
    out = []
    section = ""
    counts_line = None
    n_bonds = 0
    unity_atom = None
    for line in mol2_block.splitlines():
        fields = line.split()
        if fields and fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
            out.append(line)
            if section == "@<TRIPOS>MOLECULE":
                counts_line = len(out) + 1
            continue
        if fields and not fields[0].startswith("#"):
            if section == "@<TRIPOS>ATOM" and int(fields[0]) in drop:
                continue
            if section == "@<TRIPOS>BOND":
                if int(fields[1]) in drop or int(fields[2]) in drop:
                    continue
                n_bonds += 1
            if section == "@<TRIPOS>UNITY_ATOM_ATTR":
                if fields[0].isdigit():
                    unity_atom = int(fields[0])
                if unity_atom in drop:
                    continue
        out.append(line)
    counts = out[counts_line].split()
    counts[0] = str(len(_mol2_atom_rows("\n".join(out))))
    if len(counts) > 1:
        counts[1] = str(n_bonds)
    out[counts_line] = " ".join(counts)
    return "\n".join(out) + "\n"


def _valences(atom: Chem.Atom, charge: int) -> tuple[int, ...]:
    """Allowed valences at a charge: those of the isoelectronic neutral element."""
    z = atom.GetAtomicNum() - charge
    if z < 1:
        return ()
    return tuple(v for v in _PERIODIC_TABLE.GetValenceList(z) if v >= 0)


def _charge_cost(atom: Chem.Atom, charge: int) -> int:
    if charge == 0:
        return 0
    return _CHARGE_COST_CARBON if atom.GetAtomicNum() == 6 else _CHARGE_COST_HETERO


def _states(
    atom: Chem.Atom,
    fixed: float,
    n_aromatic: int,
    pinned: Optional[int],
    implicit_h: bool,
):
    """(charge, aromatic double bonds wanted, cost) the atom allows, cheapest first.

    Valence the bonds leave unfilled, up to the lowest allowed valence, is taken
    by implicit hydrogens. With implicit_h any number may be; otherwise, as in
    RDKit's kekulizer, only a neutral atom that cannot fill its valence without
    one may take one.
    """
    charges = (pinned,) if pinned is not None else (0, 1, -1)
    found = {}
    for q in charges:
        valences = _valences(atom, q)
        for v in valences:
            for need in (0, 1):
                h = v - fixed - n_aromatic - need
                if need > n_aromatic or h < 0 or (h > 0 and v != min(valences)):
                    continue
                if (q, need) not in found or h < found[q, need]:
                    found[q, need] = h
    if not implicit_h:
        neutral_h = min((h for (q, _), h in found.items() if q == 0), default=None)
        found = {
            (q, need): h
            for (q, need), h in found.items()
            if h == 0 or (q == 0 and h == 1 and neutral_h == 1)
        }
    if not found:
        return []
    fewest_h = min(found.values())
    extra_h_cost = 0
    if implicit_h:
        extra_h_cost = (
            _EXTRA_H_COST_CARBON if atom.GetAtomicNum() == 6 else _EXTRA_H_COST_HETERO
        )
    states = [
        (q, int(need), _charge_cost(atom, q) + int(h - fewest_h) * extra_h_cost)
        for (q, need), h in found.items()
    ]
    return sorted(states, key=lambda state: state[2])


def _has_perfect_matching(graph: nx.Graph, needy: set[int]) -> Optional[set]:
    """Edges pairing every needy atom through aromatic bonds, or None."""
    sub = graph.subgraph(needy)
    matching = nx.max_weight_matching(sub, maxcardinality=True)
    return matching if 2 * len(matching) == len(needy) else None


def _component_solutions(atoms, states, graph, exhaustive=False):
    """{net charge change: (cost, charges, double bonds)} for one aromatic system.

    Starts from each atom's preferred state and changes at most
    _MAX_CHARGE_CHANGES atoms, keeping the cheapest solution per charge change.
    Unless exhaustive, stops at the first change count past zero once a
    neutral solution is found. An exhaustive search, as RDKit, gives no
    carbon a new charge.
    """
    base = {i: states[i][0] for i in atoms}
    alternatives = [
        (i, s)
        for i in atoms
        for s in states[i][1:]
        if not (
            exhaustive
            and s[0] != base[i][0]
            and graph.nodes[i]["atom"].GetAtomicNum() == 6
        )
    ]
    best: dict[int, tuple] = {}
    for k in range(_MAX_CHARGE_CHANGES + 1):
        for changes in itertools.combinations(alternatives, k):
            if len({i for i, _ in changes}) < k:
                continue
            chosen = dict(base)
            chosen.update(changes)
            needy = {i for i, (_, need, _) in chosen.items() if need}
            matching = _has_perfect_matching(graph, needy)
            if matching is None:
                continue
            delta = sum(q for q, _, _ in chosen.values()) - sum(
                q for q, _, _ in base.values()
            )
            cost = sum(c for _, _, c in chosen.values())
            if delta not in best or cost < best[delta][0]:
                best[delta] = (
                    cost,
                    {i: q for i, (q, _, _) in chosen.items()},
                    matching,
                )
        if 0 in best and k > 0 and not exhaustive:
            break
    return best


def _kekulize_with_charges(
    mol: Chem.Mol, pinned: dict[int, int], net_charge: Optional[int]
) -> None:
    """Make every AROMATIC bond single or double and set the charges that requires.

    Atoms in pinned keep those charges. Every other atom keeps its current
    charge where its bonds allow, else takes the cheapest charge giving it an
    allowed valence. The total is net_charge when the bonds allow it; when they
    do not, the declared total is wrong and the fewest charges are placed.
    Without net_charge, an aromatic atom is never given an undeclared charge.
    In a mol2 with no hydrogens, aromatic atoms may take implicit hydrogens
    (heteroatoms before carbons) instead of charges.

    Raises:
        ValueError: If an aromatic system has no Kekule structure within
            _MAX_CHARGE_CHANGES changes, or, without net_charge, none without
            an undeclared aromatic charge.
    """
    implicit_h = not any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    graph = nx.Graph()
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.AROMATIC:
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            graph.add_node(i, atom=bond.GetBeginAtom())
            graph.add_node(j, atom=bond.GetEndAtom())
            graph.add_edge(i, j)
    states = {}
    for i in graph.nodes:
        atom = mol.GetAtomWithIdx(i)
        fixed = sum(
            b.GetBondTypeAsDouble()
            for b in atom.GetBonds()
            if b.GetBondType() != Chem.BondType.AROMATIC
        )
        states[i] = _states(atom, fixed, graph.degree[i], pinned.get(i), implicit_h)
        if not states[i]:
            raise ValueError(
                f"atom {i + 1} ({atom.GetSymbol()}) has no valence fitting its "
                "aromatic bonds"
            )

    def solutions(exhaustive):
        components = [
            _component_solutions(sorted(c), states, graph, exhaustive)
            for c in nx.connected_components(graph)
        ]
        components.extend(_isolated_atom_solutions(mol, set(graph.nodes), pinned))
        if any(not c for c in components):
            raise ValueError("an aromatic system has no Kekule structure")
        return components

    components = solutions(exhaustive=False)
    fixed_charge = sum(
        a.GetFormalCharge() for a in mol.GetAtoms() if a.GetIdx() not in graph.nodes
    )
    base_charge = fixed_charge + sum(states[i][0][0] for i in graph.nodes)
    target = None if net_charge is None else net_charge - base_charge
    chosen = _combine(components, target)
    if chosen is None and target is not None:
        components = solutions(exhaustive=True)
        chosen = _combine(components, target)
    if chosen is None:
        logger.warning(
            "no Kekule structure gives the declared net charge %+d; placing the "
            "fewest charges the bonds require",
            net_charge,
        )
        chosen = _combine(components, None)
    if net_charge is None:
        undeclared = sorted(
            i + 1
            for _, charges, _ in chosen
            for i, q in charges.items()
            if q and i in graph.nodes and i not in pinned
        )
        if undeclared:
            raise ValueError(
                f"aromatic atoms {undeclared} need charges that neither formal nor "
                "trusted partial charges declare"
            )

    double = set()
    for _, charges, matching in chosen:
        for i, q in charges.items():
            mol.GetAtomWithIdx(i).SetFormalCharge(q)
        double.update(frozenset(e) for e in matching)
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.AROMATIC:
            pair = frozenset((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            bond.SetBondType(
                Chem.BondType.DOUBLE if pair in double else Chem.BondType.SINGLE
            )
            bond.SetIsAromatic(False)
    for i in graph.nodes:
        mol.GetAtomWithIdx(i).SetIsAromatic(False)


def _isolated_atom_solutions(mol: Chem.Mol, aromatic: set[int], pinned):
    """Charge options for atoms outside aromatic systems, as one-atom systems.

    Keyed by the change from the atom's current charge. The current charge is
    free when its bonds allow it; an atom with fewer bonds than its lowest
    valence, neutral or at its current charge, may also lack hydrogens. Any
    other charge whose valence fits the bonds costs as a charge change (N.4 must change; an underbonded O may
    become the anion a declared net charge implies).
    """
    out = []
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        if i in aromatic or i in pinned or not _valences(atom, 0):
            continue
        bonded = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
        current = atom.GetFormalCharge()
        options = {}
        for q in (current, 0, -1, 1):
            valences = _valences(atom, q)
            fits = bonded in valences or (
                q in (0, current) and valences and bonded < min(valences)
            )
            if not fits or q - current in options:
                continue
            cost = (
                0 if q == current else max(_charge_cost(atom, q), _CHARGE_COST_HETERO)
            )
            if q < 0 and bonded > min(_valences(atom, 0)):
                # as in RDKit, an atom with extra bonds prefers a positive charge
                cost += 1
            options[q - current] = (cost, {i: q}, ())
        if options and set(options) != {0}:
            out.append(options)
    return out


def _combine(components, target: Optional[int]):
    """One solution per aromatic system, cheapest overall, summing to target if given."""
    best = {0: (0, [])}
    for solutions in components:
        nxt: dict[int, tuple] = {}
        for total, (cost, picks) in best.items():
            for delta, solution in solutions.items():
                key, value = total + delta, (cost + solution[0], picks + [solution])
                if key not in nxt or value[0] < nxt[key][0]:
                    nxt[key] = value
        best = nxt
    if target is None:
        return min(best.items(), key=lambda kv: (kv[1][0], abs(kv[0])))[1][1]
    return best[target][1] if target in best else None
