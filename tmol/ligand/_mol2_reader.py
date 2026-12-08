"""Tripos mol2 reading: atoms and bonds as written, aromatic bonds kekulized.

The ``1``/``2``/``3``/``am`` bonds of a mol2 are taken as written. Bonds typed
``ar`` are left as aromatic by :func:`_mol2_skeleton` and resolved by
:func:`_kekulize_with_charges`, which chooses single and double bonds plus the
fewest formal charges that give every atom an allowed valence and, when known,
the molecule its net charge.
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
_CHARGE_COST_HETERO = 1
_CHARGE_COST_CARBON = 2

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


def _states(atom: Chem.Atom, fixed: float, n_aromatic: int, pinned: Optional[int]):
    """(charge, double bonds wanted among aromatic bonds) the atom allows; neutral first."""
    charges = (pinned,) if pinned is not None else (0, 1, -1)
    states = []
    for q in charges:
        for v in _valences(atom, q):
            need = v - fixed - n_aromatic
            # An unsubstituted aromatic C/N may be missing a hydrogen. Keep
            # its charge rather than using a charge to fill that valence.
            if atom.GetAtomicNum() in (6, 7) and fixed == 0 and n_aromatic == 2:
                need = min(need, 1)
            if need in (0, 1) and need <= n_aromatic and (q, need) not in states:
                states.append((q, int(need)))
        # A neutral pyrrole-like N can contribute its lone pair and lack H.
        # Prefer the pyridine-like state when both give a neutral Kekule form.
        if q == 0 and atom.GetAtomicNum() == 7 and fixed == 0 and n_aromatic == 2:
            states.append((0, 0))
    return states


def _has_perfect_matching(graph: nx.Graph, needy: set[int]) -> Optional[set]:
    """Edges pairing every needy atom through aromatic bonds, or None."""
    sub = graph.subgraph(needy)
    matching = nx.max_weight_matching(sub, maxcardinality=True)
    return matching if 2 * len(matching) == len(needy) else None


def _component_solutions(atoms, states, graph):
    """{net charge change: (cost, charges, double bonds)} for one aromatic system.

    Starts from each atom's preferred state and changes at most
    _MAX_CHARGE_CHANGES atoms, keeping the cheapest solution per charge change.
    """
    base = {i: states[i][0] for i in atoms}
    alternatives = [(i, s) for i in atoms for s in states[i][1:]]
    best: dict[int, tuple] = {}
    for k in range(_MAX_CHARGE_CHANGES + 1):
        for changes in itertools.combinations(alternatives, k):
            if len({i for i, _ in changes}) < k:
                continue
            chosen = dict(base)
            chosen.update(changes)
            needy = {i for i, (_, need) in chosen.items() if need}
            matching = _has_perfect_matching(graph, needy)
            if matching is None:
                continue
            delta = sum(q for q, _ in chosen.values()) - sum(
                q for q, _ in base.values()
            )
            cost = sum(
                _charge_cost(graph.nodes[i]["atom"], q) for i, (q, _) in chosen.items()
            )
            if delta not in best or cost < best[delta][0]:
                best[delta] = (cost, {i: q for i, (q, _) in chosen.items()}, matching)
        if 0 in best and k > 0:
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

    Raises:
        ValueError: If an aromatic system has no Kekule structure within
            _MAX_CHARGE_CHANGES charge changes.
    """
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
        states[i] = _states(atom, fixed, graph.degree[i], pinned.get(i))
        if not states[i]:
            raise ValueError(
                f"atom {i + 1} ({atom.GetSymbol()}) has no valence fitting its "
                "aromatic bonds"
            )

    components = [
        _component_solutions(sorted(c), states, graph)
        for c in nx.connected_components(graph)
    ]
    components.extend(_isolated_atom_solutions(mol, set(graph.nodes), pinned))
    if any(not c for c in components):
        raise ValueError("an aromatic system has no Kekule structure")
    fixed_charge = sum(
        a.GetFormalCharge() for a in mol.GetAtoms() if a.GetIdx() not in graph.nodes
    )
    base_charge = fixed_charge + sum(states[i][0][0] for i in graph.nodes)
    target = None if net_charge is None else net_charge - base_charge
    chosen = _combine(components, target)
    if chosen is None:
        logger.warning(
            "no Kekule structure gives the declared net charge %+d; placing the "
            "fewest charges the bonds require",
            net_charge,
        )
        chosen = _combine(components, None)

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
    free when its bonds allow it; an atom with fewer bonds than a neutral
    valence may also lack hydrogens. Any other charge whose valence fits the
    bonds costs as a charge change (N.4 must change; an underbonded O may become
    the anion a declared net charge implies).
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
                q == 0 and valences and bonded < max(valences)
            )
            if not fits or q - current in options:
                continue
            cost = 0 if q == current else max(_charge_cost(atom, q), 1)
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
