"""Prepared covalent and metal attachment policies, independent of execution."""

import attr
import numpy
from tmol_core.chemical import _site_connections
from tmol_core.chemical.constants import CONJUGATION_PREFIX


@attr.s(auto_attribs=True, frozen=True)
class ConnectionPlan:
    block_type_rows: list[list[int]]
    shape: tuple[int, int]
    connections: list[tuple[int, int, int, int, int]]
    warnings: tuple = ()

    @property
    def block_types(self):
        """Array view for array consumers; structural consumers use the rows."""
        return numpy.asarray(self.block_type_rows, dtype=numpy.int64).reshape(
            self.shape
        )


def _rows_and_shape(indices):
    if isinstance(indices, numpy.ndarray):
        return indices.tolist(), indices.shape
    rows = [list(row) for row in indices]
    return rows, (len(rows), len(rows[0]) if rows else 0)


def is_polymer_link(first, second):
    """Polymer bonds join an up port to a down port."""
    return {first, second} == {"up", "down"}


def _pick_connection(conns):
    for i, cn in conns:
        if cn.startswith(CONJUGATION_PREFIX):
            return i
    return conns[0][0]


def _resolve_covalent_ports(bonds, block_types, active_block_types, bt_info):
    connections, occupied = [], {}

    def endpoint_label(pose_ind, endpoint):
        res, conn = endpoint
        bt = active_block_types[block_types[pose_ind][res]]
        site = bt.connections[conn]
        return f"residue {res} {bt.name}.{site.atom} ({site.name})"

    for pose_ind, res1, atom1, res2, atom2 in bonds:
        row = block_types[pose_ind]
        bt1, names1, _, by_atom1 = bt_info(row[res1])
        bt2, names2, _, by_atom2 = bt_info(row[res2])
        n1, n2 = names1[atom1], names2[atom2]
        c1, c2 = by_atom1.get(n1), by_atom2.get(n2)
        if not c1:
            raise ValueError(
                f"{bt1.name} has no connection at {n1} for a declared bond"
            )
        if not c2:
            raise ValueError(
                f"{bt2.name} has no connection at {n2} for a declared bond"
            )
        selected = None
        for i1, cn1 in c1:
            if cn1 == "up":
                for i2, cn2 in c2:
                    if cn2 == "down":
                        selected = (i1, i2)
                        break
            elif cn1 == "down":
                for i2, cn2 in c2:
                    if cn2 == "up":
                        selected = (i1, i2)
                        break
            if selected is not None:
                break
        if selected is None:
            selected = (_pick_connection(c1), _pick_connection(c2))
        resolved = ((res1, selected[0]), (res2, selected[1]))
        for endpoint, partner in (resolved, (resolved[1], resolved[0])):
            if (
                previous := occupied.setdefault((pose_ind, *endpoint), partner)
            ) != partner:
                raise ValueError(
                    f"pose {pose_ind}: {endpoint_label(pose_ind, endpoint)} has "
                    f"multiple declared partners: {endpoint_label(pose_ind, previous)} "
                    f"and {endpoint_label(pose_ind, partner)}. Each connection accepts "
                    "one partner; resolve the input bond graph."
                )
        connections.append((pose_ind, *resolved[0], *resolved[1]))
    return connections


def prepare_covalent_connections(
    canonical_ordering,
    active_block_types,
    conjugations,
    block_type_indices,
    covalent_bonds,
):
    """Choose each instance's prepared attachment context and resolve its ports."""
    block_types, shape = _rows_and_shape(block_type_indices)
    if covalent_bonds is None or len(covalent_bonds) == 0:
        return ConnectionPlan(block_types, shape, [])
    names_for_class = canonical_ordering.restypes_ordered_atom_names
    bonds = (
        covalent_bonds.tolist()
        if isinstance(covalent_bonds, numpy.ndarray)
        else covalent_bonds
    )
    bt_cache: dict[int, tuple] = {}

    def bt_info(bt_ind):
        if (info := bt_cache.get(bt_ind)) is not None:
            return info
        bt = active_block_types[bt_ind]
        ud_mask: dict[str, int] = {}
        by_atom: dict[str, list[tuple[int, str]]] = {}
        for i, conn in enumerate(bt.connections):
            by_atom.setdefault(conn.atom, []).append((i, conn.name))
            if bit := (1 if conn.name == "up" else 2 if conn.name == "down" else 0):
                ud_mask[conn.atom] = ud_mask.get(conn.atom, 0) | bit
        info = bt_cache[bt_ind] = (
            bt,
            names_for_class[bt.io_equiv_class],
            ud_mask,
            by_atom,
        )
        return info

    sites: dict[tuple[int, int], set[str]] = {}
    contexts: dict[tuple[int, int], list[tuple[str, str, str]]] = {}
    for pose_ind, res1, atom1, res2, atom2 in bonds:
        row = block_types[pose_ind]
        if row[res1] < 0 or row[res2] < 0:
            continue
        bt1, names1, ud1, _ = bt_info(row[res1])
        bt2, names2, ud2, _ = bt_info(row[res2])
        n1, n2 = names1[atom1], names2[atom2]
        m1, m2 = ud1.get(n1, 0), ud2.get(n2, 0)
        if (m1 & 1 and m2 & 2) or (m1 & 2 and m2 & 1):
            continue
        for res, n, other_cls, other_n in (
            (res1, n1, bt2.io_equiv_class, n2),
            (res2, n2, bt1.io_equiv_class, n1),
        ):
            sites.setdefault((pose_ind, res), set()).add(n)
            contexts.setdefault((pose_ind, res), []).append((n, other_cls, other_n))

    for (pose_ind, res), atoms in sites.items():
        bt = active_block_types[block_types[pose_ind][res]]
        atoms = atoms - {c.atom for c in bt.connections if c.name not in ("up", "down")}
        if not atoms:
            continue
        key = (bt.name, tuple(sorted((False, atom) for atom in atoms)))
        if (
            conjugated := conjugations.conjugated_bt_for_base_and_atoms.get(key)
        ) is None:
            raise ValueError(
                f"no residue type for {bt.name} attached at {sorted(atoms)}; the "
                "component was prepared without a connection at every site the "
                "input bonds it through"
            )
        block_types[pose_ind][res] = conjugated

    for (pose_ind, res), context in contexts.items():
        name = active_block_types[block_types[pose_ind][res]].name
        if (choices := conjugations.contextual_conjugates.get(name)) is not None:
            if (target := choices.get(tuple(sorted(context)))) is None:
                raise ValueError(
                    f"No prepared attachment context for {name}: {context}"
                )
            block_types[pose_ind][res] = target

    return ConnectionPlan(
        block_types,
        shape,
        _resolve_covalent_ports(bonds, block_types, active_block_types, bt_info),
    )


def prepare_metal_connections(
    canonical_ordering,
    active_block_types,
    conjugations,
    block_type_indices,
    metal_connections,
):
    """Choose coordinating forms and resolve metal sites with protonation intact."""
    block_types, shape = _rows_and_shape(block_type_indices)
    if metal_connections is None or len(metal_connections) == 0:
        return ConnectionPlan(block_types, shape, [])
    warnings = []
    names_for_class = canonical_ordering.restypes_ordered_atom_names

    def atom_name(pose, res, atom):
        return names_for_class[
            active_block_types[block_types[pose][res]].io_equiv_class
        ][atom]

    rows = [
        (int(pose), int(metal), int(site), int(res), int(atom))
        for pose, metal, site, res, atom in metal_connections
        if block_types[pose][metal] >= 0 and block_types[pose][res] >= 0
    ]
    donated: dict[tuple[int, int], list[str]] = {}
    for pose, _, _, res, atom in rows:
        donated.setdefault((pose, res), []).append(atom_name(pose, res, atom))

    uncoordinated = set()
    for (pose, res), atoms in donated.items():
        bt_ind = block_types[pose][res]
        attached = (
            *conjugations.conjugation_atoms_for_bt[bt_ind],
            *((True, a) for a in atoms),
        )
        key = (conjugations.conjugation_base_for_bt[bt_ind], tuple(sorted(attached)))
        if (
            coordinating := conjugations.conjugated_bt_for_base_and_atoms.get(key)
        ) is None:
            warnings.append(
                f"pose {pose}: {active_block_types[bt_ind].name} {res} "
                f"cannot coordinate a metal at {sorted(atoms)} in its given "
                "protonation state; left uncoordinated"
            )
            uncoordinated.add((pose, res))
        else:
            block_types[pose][res] = coordinating

    rows = [row for row in rows if (row[0], row[3]) not in uncoordinated]

    connections, filled = [], set()
    for pose, metal, site, res, atom in rows:
        metal_bt = active_block_types[block_types[pose][metal]]
        donor_bt = active_block_types[block_types[pose][res]]
        sites = _site_connections(metal_bt)
        name = atom_name(pose, res, atom)
        if site >= len(sites):
            warnings.append(
                f"{metal_bt.name} has {len(sites)} sites; "
                f"{donor_bt.name} {name} left uncoordinated"
            )
            continue
        donor_conn = next(
            i
            for i, c in enumerate(donor_bt.connections)
            if c.atom == name and not c.kinematic and (pose, res, i) not in filled
        )
        filled.add((pose, res, donor_conn))
        connections.append(
            (pose, metal, metal_bt.connection_to_cidx[sites[site]], res, donor_conn)
        )
    return ConnectionPlan(block_types, shape, connections, tuple(warnings))
