"""Tripos mol2 reading: atoms and bonds as written, aromatic bonds kekulized."""

from __future__ import annotations

import itertools
import logging

import networkx as nx
from rdkit import Chem

_MAX_CHARGE_CHANGES = 3
_CHARGE_COST_HETERO = 2
_CHARGE_COST_CARBON = 4
_EXTRA_H_COST_HETERO = 1
_EXTRA_H_COST_CARBON = 3

logger = logging.getLogger(__name__)

_PT = Chem.GetPeriodicTable()
_BOND_ORDERS = {
    "1": Chem.BondType.SINGLE,
    "2": Chem.BondType.DOUBLE,
    "3": Chem.BondType.TRIPLE,
    "am": Chem.BondType.SINGLE,
    "ar": Chem.BondType.AROMATIC,
}


def _iter_mol2_records(mol2_block: str):
    """Yield ``(section, fields)`` for non-empty, non-comment Tripos MOL2 lines."""
    section = ""
    for line in mol2_block.splitlines():
        fields = line.split()
        if not fields or fields[0].startswith("#"):
            continue
        if fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
        else:
            yield section, fields


def _mol2_skeleton(mol2_block: str) -> Chem.RWMol:
    """Atoms and bonds of a mol2 block; ar bonds stay AROMATIC, hydrogens explicit."""
    mol = Chem.RWMol()
    ids: dict[int, int] = {}
    for section, fields in _iter_mol2_records(mol2_block):
        if section == "@<TRIPOS>ATOM":
            try:
                atom = Chem.Atom(fields[5].split(".")[0])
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
    return [f for s, f in _iter_mol2_records(mol2_block) if s == "@<TRIPOS>ATOM"]


def _mol2_formal_charges(mol2_block: str) -> dict[int, int]:
    """{Tripos atom ID: formal charge} from the UNITY_ATOM_ATTR records."""
    charges, atom_id = {}, None
    for section, fields in _iter_mol2_records(mol2_block):
        if section == "@<TRIPOS>UNITY_ATOM_ATTR":
            if fields[0].isdigit():
                atom_id = int(fields[0])
            elif fields[0] == "charge":
                charges[atom_id] = int(fields[1])
    return charges


def _drop_mol2_atoms(mol2_block: str, drop: set[int]) -> str:
    """The block without the atoms whose Tripos IDs are in drop, or their bonds."""
    out, section, counts_line, unity_atom = [], "", None, None
    n_atoms = n_bonds = 0
    for line in mol2_block.splitlines():
        fields = line.split()
        if fields and fields[0].startswith("@<TRIPOS>"):
            section = fields[0]
            out.append(line)
            if section == "@<TRIPOS>MOLECULE":
                counts_line = len(out) + 1
            continue
        if fields and not fields[0].startswith("#"):
            if section == "@<TRIPOS>ATOM":
                if int(fields[0]) in drop:
                    continue
                n_atoms += 1
            elif section == "@<TRIPOS>BOND":
                if int(fields[1]) in drop or int(fields[2]) in drop:
                    continue
                n_bonds += 1
            elif section == "@<TRIPOS>UNITY_ATOM_ATTR":
                if fields[0].isdigit():
                    unity_atom = int(fields[0])
                if unity_atom in drop:
                    continue
        out.append(line)
    counts = out[counts_line].split()
    counts[0] = str(n_atoms)
    if len(counts) > 1:
        counts[1] = str(n_bonds)
    out[counts_line] = " ".join(counts)
    return "\n".join(out) + "\n"


def _valences(atom: Chem.Atom, charge: int) -> tuple[int, ...]:
    """Allowed valences at a charge: those of the isoelectronic neutral element."""
    z = atom.GetAtomicNum() - charge
    return () if z < 1 else tuple(v for v in _PT.GetValenceList(z) if v >= 0)


def _charge_cost(atom: Chem.Atom, charge: int) -> int:
    return (
        0
        if charge == 0
        else (_CHARGE_COST_CARBON if atom.GetAtomicNum() == 6 else _CHARGE_COST_HETERO)
    )


def _states(
    atom: Chem.Atom,
    fixed: float,
    n_aromatic: int,
    pinned: int | None,
    implicit_h: bool,
):
    """(charge, aromatic double bonds wanted, cost) the atom allows, cheapest first."""
    found = {}
    for q in (pinned,) if pinned is not None else (0, 1, -1):
        valences = _valences(atom, q)
        min_v = min(valences, default=None)
        for v in valences:
            for need in (0, 1):
                h = v - fixed - n_aromatic - need
                if need <= n_aromatic and h >= 0 and (h == 0 or v == min_v):
                    found[q, need] = min(h, found.get((q, need), h))
    if not implicit_h:
        neutral_h = min((h for (q, _), h in found.items() if q == 0), default=None)
        found = {
            k: h
            for k, h in found.items()
            if h == 0 or (k[0] == 0 and h == 1 and neutral_h == 1)
        }
    if not found:
        return []
    fewest_h = min(found.values())
    extra_h = (
        (_EXTRA_H_COST_CARBON if atom.GetAtomicNum() == 6 else _EXTRA_H_COST_HETERO)
        if implicit_h
        else 0
    )
    return sorted(
        (
            (q, need, _charge_cost(atom, q) + int(h - fewest_h) * extra_h)
            for (q, need), h in found.items()
        ),
        key=lambda state: state[2],
    )


def _component_solutions(atoms, states, graph, mol, exhaustive=False):
    """{net charge change: (cost, charges, double bonds)} for one aromatic system."""
    base = {i: states[i][0] for i in atoms}
    base_cost = sum(c for _, _, c in base.values())
    alternatives = [
        (i, s)
        for i in atoms
        for s in states[i][1:]
        if not (
            exhaustive
            and s[0] != base[i][0]
            and mol.GetAtomWithIdx(i).GetAtomicNum() == 6
        )
    ]
    best: dict[int, tuple] = {}
    for k in range(_MAX_CHARGE_CHANGES + 1):
        for changes in itertools.combinations(alternatives, k):
            if k > 1 and len({i for i, _ in changes}) < k:
                continue
            delta = sum(s[0] - base[i][0] for i, s in changes)
            cost = base_cost + sum(s[2] - base[i][2] for i, s in changes)
            if delta in best and cost >= best[delta][0]:
                continue
            chosen = {**base, **dict(changes)}
            needy = {i for i, (_, need, _) in chosen.items() if need}
            if len(needy) & 1:
                continue
            matching = (
                nx.max_weight_matching(graph.subgraph(needy), maxcardinality=True)
                if needy
                else set()
            )
            if 2 * len(matching) == len(needy):
                best[delta] = (
                    cost,
                    {i: q for i, (q, _, _) in chosen.items()},
                    matching,
                )
        if 0 in best and k > 0 and not exhaustive:
            break
    return best


def _kekulize_with_charges(
    mol: Chem.Mol, pinned: dict[int, int], net_charge: int | None
) -> None:
    """Make every AROMATIC bond single or double and set the charges that requires."""
    implicit_h = not any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    graph = nx.Graph()
    graph.add_edges_from(
        (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        for b in mol.GetBonds()
        if b.GetBondType() == Chem.BondType.AROMATIC
    )
    states = {}
    for i in graph:
        atom = mol.GetAtomWithIdx(i)
        fixed = sum(
            b.GetBondTypeAsDouble()
            for b in atom.GetBonds()
            if b.GetBondType() != Chem.BondType.AROMATIC
        )
        states[i] = _states(atom, fixed, graph.degree[i], pinned.get(i), implicit_h)
        if not states[i]:
            raise ValueError(
                f"atom {i + 1} ({atom.GetSymbol()}) has no valence fitting its aromatic bonds"
            )

    def solutions(exhaustive):
        components = [
            _component_solutions(sorted(c), states, graph, mol, exhaustive)
            for c in nx.connected_components(graph)
        ] + _isolated_atom_solutions(mol, set(graph), pinned)
        if any(not c for c in components):
            raise ValueError("an aromatic system has no Kekule structure")
        return components

    components = solutions(exhaustive=False)
    base_charge = sum(
        a.GetFormalCharge() for a in mol.GetAtoms() if a.GetIdx() not in graph
    ) + sum(states[i][0][0] for i in graph)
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
            if q and i in graph and i not in pinned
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
        double.update(map(frozenset, matching))
    for i, j in graph.edges:
        bond = mol.GetBondBetweenAtoms(i, j)
        bond.SetBondType(
            Chem.BondType.DOUBLE
            if frozenset((i, j)) in double
            else Chem.BondType.SINGLE
        )
        bond.SetIsAromatic(False)
    for i in graph:
        mol.GetAtomWithIdx(i).SetIsAromatic(False)


def _isolated_atom_solutions(mol: Chem.Mol, aromatic: set[int], pinned):
    """Charge options for atoms outside aromatic systems, as one-atom systems."""
    out = []
    for atom in mol.GetAtoms():
        i = atom.GetIdx()
        if i in aromatic or i in pinned or not (neutral_v := _valences(atom, 0)):
            continue
        bonded = sum(b.GetBondTypeAsDouble() for b in atom.GetBonds())
        current = atom.GetFormalCharge()
        options = {}
        for q in dict.fromkeys((current, 0, -1, 1)):
            valences = _valences(atom, q)
            if not (
                bonded in valences
                or (q in (0, current) and valences and bonded < min(valences))
            ):
                continue
            cost = (
                0 if q == current else max(_charge_cost(atom, q), _CHARGE_COST_HETERO)
            )
            # As in RDKit, extra-bonded atoms prefer positive charge.
            cost += q < 0 and bonded > min(neutral_v)
            options[q - current] = (cost, {i: q}, ())
        if options and set(options) != {0}:
            out.append(options)
    return out


def _combine(components, target: int | None):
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
