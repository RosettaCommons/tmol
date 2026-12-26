"""Prepared covalent and metal attachment policies, independent of execution."""

import attr
import numpy
from tmol_core.chemical import _site_connections
from tmol_core.chemical.constants import CONJUGATION_PREFIX


@attr.s(auto_attribs=True, frozen=True)
class ConnectionPlan:
    block_type_rows: list[list[int]]
    shape: tuple[int, int]
    # pose, residue1, connection1, residue2, connection2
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


def _plan(block_types, shape, connections, warnings=()):
    return ConnectionPlan(block_types, shape, connections, tuple(warnings))


def is_polymer_link(first, second):
    """Polymer bonds join an up port to a down port."""
    return {first, second} == {"up", "down"}


def prepare_covalent_connections(  # noqa: C901
    canonical_ordering,
    active_block_types,
    conjugations,
    block_type_indices,
    covalent_bonds,
):
    """Choose each instance's prepared attachment context and resolve its ports.

    Inputs are common chemistry objects and integer NumPy/sequence metadata.
    Returns owned type indices and connection rows without mutating inputs.
    """
    block_types, shape = _rows_and_shape(block_type_indices)
    if covalent_bonds is None or len(covalent_bonds) == 0:
        return _plan(block_types, shape, [])
    names_for_class = canonical_ordering.restypes_ordered_atom_names
    bonds = (
        covalent_bonds.tolist()
        if isinstance(covalent_bonds, numpy.ndarray)
        else covalent_bonds
    )

    # Per-block-type fast lookup: (ordered_names, up_down_mask_by_atom, conns_by_atom)
    bt_cache: dict[int, tuple] = {}

    def bt_info(bt_ind):
        info = bt_cache.get(bt_ind)
        if info is not None:
            return info
        bt = active_block_types[bt_ind]
        names = names_for_class[bt.io_equiv_class]
        ud_mask: dict[str, int] = {}
        by_atom: dict[str, list[tuple[int, str]]] = {}
        for i, conn in enumerate(bt.connections):
            by_atom.setdefault(conn.atom, []).append((i, conn.name))
            if conn.name == "up":
                ud_mask[conn.atom] = ud_mask.get(conn.atom, 0) | 1
            elif conn.name == "down":
                ud_mask[conn.atom] = ud_mask.get(conn.atom, 0) | 2
        info = (bt, names, ud_mask, by_atom)
        bt_cache[bt_ind] = info
        return info

    sites: dict[tuple[int, int], set[str]] = {}
    contexts: dict[tuple[int, int], list[tuple[str, str, str]]] = {}
    for pose_ind, res1, atom1, res2, atom2 in bonds:
        row = block_types[pose_ind]
        bt1_ind, bt2_ind = row[res1], row[res2]
        if bt1_ind < 0 or bt2_ind < 0:
            continue
        bt1, names1, ud1, _ = bt_info(bt1_ind)
        bt2, names2, ud2, _ = bt_info(bt2_ind)
        n1, n2 = names1[atom1], names2[atom2]
        m1, m2 = ud1.get(n1, 0), ud2.get(n2, 0)
        if (m1 & 1 and m2 & 2) or (m1 & 2 and m2 & 1):
            continue
        sites.setdefault((pose_ind, res1), set()).add(n1)
        contexts.setdefault((pose_ind, res1), []).append((n1, bt2.io_equiv_class, n2))
        sites.setdefault((pose_ind, res2), set()).add(n2)
        contexts.setdefault((pose_ind, res2), []).append((n2, bt1.io_equiv_class, n1))

    for (pose_ind, res), atoms in sites.items():
        bt = active_block_types[block_types[pose_ind][res]]
        atoms = atoms - {c.atom for c in bt.connections if c.name not in ("up", "down")}
        if not atoms:
            continue
        key = (bt.name, tuple(sorted((False, atom) for atom in atoms)))
        conjugated = conjugations.conjugated_bt_for_base_and_atoms.get(key)
        if conjugated is None:
            raise ValueError(
                f"no residue type for {bt.name} attached at {sorted(atoms)}; the "
                "component was prepared without a connection at every site the "
                "input bonds it through"
            )
        block_types[pose_ind][res] = conjugated

    for (pose_ind, res), context in contexts.items():
        name = active_block_types[block_types[pose_ind][res]].name
        choices = conjugations.contextual_conjugates.get(name)
        if choices is not None:
            target = choices.get(tuple(sorted(context)))
            if target is None:
                raise ValueError(
                    f"No prepared attachment context for {name}: {context}"
                )
            block_types[pose_ind][res] = target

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
            selected = (
                next(
                    (i for i, cn in c1 if cn.startswith(CONJUGATION_PREFIX)), c1[0][0]
                ),
                next(
                    (i for i, cn in c2 if cn.startswith(CONJUGATION_PREFIX)), c2[0][0]
                ),
            )
        resolved = ((res1, selected[0]), (res2, selected[1]))
        for endpoint, partner in (resolved, (resolved[1], resolved[0])):
            previous = occupied.setdefault((pose_ind, *endpoint), partner)
            if previous != partner:
                raise ValueError(
                    f"pose {pose_ind}: {endpoint_label(pose_ind, endpoint)} has "
                    f"multiple declared partners: {endpoint_label(pose_ind, previous)} "
                    f"and {endpoint_label(pose_ind, partner)}. Each connection accepts "
                    "one partner; resolve the input bond graph."
                )
        connections.append((pose_ind, *resolved[0], *resolved[1]))
    return _plan(block_types, shape, connections)


def prepare_metal_connections(
    canonical_ordering,
    active_block_types,
    conjugations,
    block_type_indices,
    metal_connections,
):
    """Choose coordinating forms and resolve metal sites with protonation intact.

    Uncoordinatable donors retain their given state and produce diagnostics.
    The returned plan owns its arrays; source metadata is unchanged.
    """
    block_types, shape = _rows_and_shape(block_type_indices)
    if metal_connections is None or len(metal_connections) == 0:
        return _plan(block_types, shape, [])
    warnings = []
    names_for_class = canonical_ordering.restypes_ordered_atom_names

    def atom_name(pose, res, atom):
        bt = active_block_types[block_types[pose][res]]
        return names_for_class[bt.io_equiv_class][atom]

    rows = [
        (int(pose), int(metal), int(site), int(res), int(atom))
        for pose, metal, site, res, atom in metal_connections
        if block_types[pose][metal] >= 0 and block_types[pose][res] >= 0
    ]
    donated = {}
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
        coordinating = conjugations.conjugated_bt_for_base_and_atoms.get(key)
        if coordinating is None:
            warnings.append(
                f"pose {pose}: {active_block_types[bt_ind].name} {res} "
                f"cannot coordinate a metal at {sorted(atoms)} in its given "
                "protonation state; left uncoordinated"
            )
            uncoordinated.add((pose, res))
            continue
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
        metal_conn = metal_bt.connection_to_cidx[sites[site]]
        connections.append((pose, metal, metal_conn, res, donor_conn))

    return _plan(block_types, shape, connections, warnings)
