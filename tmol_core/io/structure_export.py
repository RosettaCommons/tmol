"""Host molecular export shared by all execution frontends."""

from types import SimpleNamespace
import warnings
import numpy
import biotite.structure
from frozendict import frozendict

from tmol_core.chemical.restypes import BondType as ChemBondType
from tmol_core.chemical.bond_orders import _chemical_bond_orders
from tmol_core.chemical import _site_connections
from tmol_core.io.atom_array import template_array as _template_array
from tmol_core.weak_identity_cache import WeakIdentityLRU

_BT_BOND_CACHE = WeakIdentityLRU(capacity=1024)
_BT_CHARGE_CACHE = WeakIdentityLRU(capacity=1024)
_CO_EXPORT_CACHE = WeakIdentityLRU(capacity=64)

_FORMAL_CHARGE_VALENCES = {
    "H": (1,),
    "B": (3,),
    "C": (4,),
    "N": (3,),
    "O": (2,),
    "F": (1,),
    "SI": (4,),
    "P": (3, 5),
    "S": (2, 4, 6),
    "CL": (1, 3, 5, 7),
    "AS": (3, 5),
    "SE": (2, 4, 6),
    "BR": (1, 3, 5),
    "TE": (2, 4, 6),
    "I": (1, 3, 5, 7),
}
_ELECTRON_POOR_ELEMENTS = frozenset({"B", "AL"})
_BOND_ORDER_VALENCE = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}


def _has_perfect_matching(nodes: set[int], adj: dict[int, set[int]]) -> bool:
    """Return True iff the subgraph of ``adj`` induced on ``nodes`` has a perfect matching."""
    if len(nodes) % 2:
        return False
    remaining = set(nodes)

    def search() -> bool:
        if not remaining:
            return True
        u = min(remaining, key=lambda x: len(adj[x] & remaining))
        neighbors = adj[u] & remaining
        if not neighbors:
            return False
        remaining.remove(u)
        for v in sorted(neighbors):
            remaining.remove(v)
            if search():
                return True
            remaining.add(v)
        remaining.add(u)
        return False

    return search()


def _solve_aromatic_charges(bt, atom_types_by_name, arom_adj, valence, charges):
    """Assign formal charges to aromatic components whose neutral graph cannot kekulize."""
    visited: set[int] = set()
    for start in sorted(arom_adj):
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        visited.add(start)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in arom_adj[u]:
                if v not in visited:
                    visited.add(v)
                    stack.append(v)
        comp.sort()

        required: set[int] = set()
        candidates: list[tuple[int, int]] = []
        for u in comp:
            atom = bt.atoms[u]
            elem = atom_types_by_name[atom.atom_type].element.upper()
            allowed = _FORMAL_CHARGE_VALENCES.get(elem)
            if not allowed:
                continue
            v_sigma = len(arom_adj[u]) + int(valence[u])
            if atom.formal_charge is not None:
                q = int(atom.formal_charge)
                target = v_sigma + q if elem in _ELECTRON_POOR_ELEMENTS else v_sigma - q
                if target not in allowed and (target + 1) in allowed:
                    required.add(u)
                continue
            if v_sigma not in allowed and (v_sigma + 1) in allowed:
                required.add(u)
            if elem in ("N", "O", "S", "P"):
                priority = 0 if elem == "N" else 1
                candidates.append((priority, u))

        if _has_perfect_matching(required, arom_adj):
            continue
        candidates.sort()
        for _, u in candidates:
            if u in required:
                if _has_perfect_matching(required - {u}, arom_adj):
                    charges[u] = -1
                    break
            elif _has_perfect_matching(required | {u}, arom_adj):
                charges[u] = 1
                break


def _add_connection_valence(bt, a2i, is_metal, connected_conns, valence):
    """Accumulate covalent inter-residue connection valences onto ``valence``."""
    sites = frozenset(_site_connections(bt))
    counted_atoms = set()
    for want_connected in (True, False):
        for ci, conn in enumerate(bt.connections):
            if (ci in connected_conns) != want_connected:
                continue
            if conn.name in sites or (
                not conn.kinematic and conn.name.startswith("metal")
            ):
                continue
            ia = a2i.get(conn.atom)
            if ia is None or is_metal[ia]:
                continue
            if not want_connected and ia in counted_atoms:
                continue
            order = ChemBondType(bt.connection_bond_types[ci]).name
            valence[ia] += (
                1 if order == "AROMATIC" else _BOND_ORDER_VALENCE.get(order, 1)
            )
            counted_atoms.add(ia)


def _bt_formal_charges(bt, chem_db, connected_conns, atom_types_by_name):
    """Per-atom integer formal charges derived from block chemistry and connections."""
    a2i = bt.atom_to_idx
    n = len(bt.atoms)
    charges = numpy.zeros(n, dtype=numpy.int8)
    is_metal = numpy.array(
        [atom_types_by_name[atom.atom_type].is_metal for atom in bt.atoms],
        dtype=bool,
    )
    valence = numpy.zeros(n, dtype=numpy.int32)
    has_arom = numpy.zeros(n, dtype=bool)
    arom_adj: dict[int, set[int]] = {}

    for key, order in _chemical_bond_orders(bt, chem_db).items():
        a, b = tuple(key)
        ia, ib = a2i.get(a), a2i.get(b)
        if ia is None or ib is None or is_metal[ia] or is_metal[ib]:
            continue
        if order == "AROMATIC":
            has_arom[ia] = True
            has_arom[ib] = True
            arom_adj.setdefault(ia, set()).add(ib)
            arom_adj.setdefault(ib, set()).add(ia)
        else:
            v = _BOND_ORDER_VALENCE.get(order, 1)
            valence[ia] += v
            valence[ib] += v

    _add_connection_valence(bt, a2i, is_metal, connected_conns, valence)

    for i, atom in enumerate(bt.atoms):
        if atom.formal_charge is not None:
            charges[i] = atom.formal_charge
            continue
        at = atom_types_by_name[atom.atom_type]
        if at.oxidation_state is not None:
            charges[i] = at.oxidation_state
            continue
        if is_metal[i] or has_arom[i]:
            continue
        element = at.element.upper()
        allowed = _FORMAL_CHARGE_VALENCES.get(element)
        if not allowed or valence[i] in allowed:
            continue
        v = int(valence[i])
        lower = [x for x in allowed if x < v]
        if not lower:
            charges[i] = v - min(allowed)
        else:
            excess = v - max(lower)
            charges[i] = -excess if element in _ELECTRON_POOR_ELEMENTS else excess
    if arom_adj:
        _solve_aromatic_charges(bt, atom_types_by_name, arom_adj, valence, charges)
    return charges


def _cached_bt_chem(cache, bt, chem_db, extra_key, builder, *, check_conns=False):
    atoms, bonds, io_orders, a2i, atom_types = (
        bt.atoms,
        bt.bonds,
        bt.io_bond_orders,
        bt.atom_to_idx,
        chem_db.atom_types,
    )
    conns = bt.connections if check_conns else ()
    metal_sites = bt.metal_sites if check_conns else ()
    if (
        type(atoms) is tuple
        and type(bonds) is tuple
        and type(io_orders) is tuple
        and type(atom_types) is tuple
        and isinstance(a2i, frozendict)
        and all(type(b) is tuple for b in bonds)
        and all(type(o) is tuple for o in io_orders)
        and (not check_conns or (type(conns) is tuple and type(metal_sites) is tuple))
    ):
        cbt = bt.connection_bond_types if check_conns else ()
        conn_orders = (
            (tuple(cbt.tolist()) if hasattr(cbt, "tolist") else tuple(cbt))
            if check_conns
            else ()
        )
        snap = (atoms, bonds, io_orders, a2i, atom_types, conns, metal_sites)
        sig = (extra_key, conn_orders, *(id(x) for x in snap))
        cached = cache.get_or_create_many((bt, chem_db), sig, lambda: (snap, builder()))
        if all(a is b for a, b in zip(cached[0], snap)):
            return cached[1]
    return builder()


def _bt_formal_charges_cached(bt, chem_db, connected_conns, atom_types_by_name):
    def _build():
        by_name = (
            atom_types_by_name
            if atom_types_by_name is not None
            else {at.name: at for at in chem_db.atom_types}
        )
        return _bt_formal_charges(bt, chem_db, connected_conns, by_name)

    return _cached_bt_chem(
        _BT_CHARGE_CACHE, bt, chem_db, connected_conns, _build, check_conns=True
    )


def _local_atom_indices(active_bts, bt_for_block_list, block_for_atom, structure):
    a2i_by_block = [
        active_bts[bt_ind].atom_to_idx if bt_ind >= 0 else None
        for bt_ind in bt_for_block_list
    ]
    blocks_list = block_for_atom.tolist()
    atom_names_list = structure.atom_name.tolist()
    return numpy.fromiter(
        (
            a2i_by_block[b].get(name, -1) if a2i_by_block[b] is not None else -1
            for b, name in zip(blocks_list, atom_names_list)
        ),
        dtype=numpy.intp,
        count=len(blocks_list),
    )


def _charges_from_pose_stack(pose_stack, structure, block_for_atom, *, local_idx=None):
    """Per-atom formal charges for an exported structure from its block types."""
    pbt = pose_stack.packed_block_types
    bt_for_block = pose_stack.block_type_ind64[0].tolist()
    irc0 = pose_stack.inter_residue_connections64[0]
    active_bts = pbt.active_block_types
    n_blocks = len(bt_for_block)
    max_n_atoms = pbt.max_n_atoms

    bt_to_row: dict[tuple, int] = {}
    charge_rows: list[numpy.ndarray] = []
    block_charge_row = numpy.full(n_blocks, -1, dtype=numpy.intp)
    irc_valid = (irc0[:, :, 0] >= 0).tolist()
    for block, bt_ind in enumerate(bt_for_block):
        if bt_ind < 0:
            continue
        bt = active_bts[bt_ind]
        n_conn = len(bt.connections)
        row_valid = irc_valid[block]
        connected = frozenset(ci for ci in range(n_conn) if row_valid[ci])
        key = (bt_ind, connected)
        row_id = bt_to_row.get(key)
        if row_id is None:
            vals = _bt_formal_charges_cached(bt, pbt.chem_db, connected, None)
            padded = numpy.zeros(max_n_atoms, dtype=numpy.int8)
            padded[: len(vals)] = vals
            row_id = len(charge_rows)
            bt_to_row[key] = row_id
            charge_rows.append(padded)
        block_charge_row[block] = row_id

    charges = numpy.zeros(structure.array_length(), dtype=numpy.int8)
    if not charge_rows:
        return charges
    if local_idx is None:
        local_idx = _local_atom_indices(
            active_bts, bt_for_block, block_for_atom, structure
        )
    charge_table = numpy.vstack(charge_rows)
    row_for_atom = block_charge_row[block_for_atom]
    valid = (row_for_atom >= 0) & (local_idx >= 0)
    if valid.any():
        charges[valid] = charge_table[row_for_atom[valid], local_idx[valid]]
    return charges


def _with_metals_rejoined(structure, block_for_atom, origins):
    """Put each split-out metal back in the component it came from."""
    block_for_atom = numpy.asarray(block_for_atom)
    after = {}
    for block in numpy.flatnonzero([o is not None for o in origins]):
        res_id, ins_code, res_name, atom_name = origins[block]
        metal = numpy.flatnonzero(block_for_atom == block)
        if len(metal) != 1:
            continue
        metal = int(metal[0])
        component = numpy.flatnonzero(
            (structure.chain_id == structure.chain_id[metal])
            & (structure.res_id == res_id)
            & (structure.ins_code == ins_code)
            & (structure.res_name == res_name)
        )
        if not len(component):
            continue
        structure.res_id[metal] = res_id
        structure.res_name[metal] = res_name
        structure.atom_name[metal] = atom_name
        structure.ins_code[metal] = ins_code
        structure.hetero[metal] = structure.hetero[component[0]]
        after[metal] = int(component[-1])
        # within a residue CIF has no coordination order; the split retypes them
        bonds = structure.bonds.as_array()
        inside = ((bonds[:, 0] == metal) & numpy.isin(bonds[:, 1], component)) | (
            (bonds[:, 1] == metal) & numpy.isin(bonds[:, 0], component)
        )
        bonds[inside, 2] = biotite.structure.BondType.SINGLE
        structure.bonds = biotite.structure.BondList(structure.array_length(), bonds)
    if not after:
        return structure, block_for_atom
    order = []
    for i in range(structure.array_length()):
        if i in after:
            continue
        order.append(i)
        order += [m for m, last in after.items() if last == i]
    if isinstance(structure, biotite.structure.AtomArrayStack):
        return structure[:, order], block_for_atom[order]
    return structure[order], block_for_atom[order]


def _build_bt_bond_arrays(bt, chem_db):
    orders = _chemical_bond_orders(bt, chem_db)
    a2i = bt.atom_to_idx
    bond_type_enum = biotite.structure.BondType
    src_a, src_b, btypes = [], [], []
    has_extra = False
    for key, order in orders.items():
        a, b = tuple(key)
        btype = int(getattr(bond_type_enum, order))
        ia = a2i.get(a)
        ib = a2i.get(b)
        if ia is not None and ib is not None:
            src_a.append(ia)
            src_b.append(ib)
            btypes.append(btype)
        else:
            has_extra = True
    return (
        numpy.asarray(src_a, dtype=numpy.intp),
        numpy.asarray(src_b, dtype=numpy.intp),
        numpy.asarray(btypes, dtype=numpy.int64),
        orders if has_extra else None,
    )


def _bt_bond_arrays(bt, chem_db):
    return _cached_bt_chem(
        _BT_BOND_CACHE, bt, chem_db, None, lambda: _build_bt_bond_arrays(bt, chem_db)
    )


def _collect_intra_bonds(
    bt_for_block,
    bt_for_block_list,
    active_bts,
    chem_db,
    bt_cache,
    has_any_extra,
    max_bt_bonds,
    export_idx,
    block_for_atom,
    structure,
):
    n_blocks = len(bt_for_block_list)
    n_intra_by_block = numpy.zeros((n_blocks,), dtype=numpy.int64)
    empty = numpy.empty((0,), dtype=numpy.int64)
    if has_any_extra:
        bond_type_enum = biotite.structure.BondType
        name_idx = {
            (b, name): i
            for i, (b, name) in enumerate(
                zip(block_for_atom.tolist(), structure.atom_name.tolist())
            )
        }
        rows_ia, rows_ib, rows_bt = [], [], []
        for block, bt_ind in enumerate(bt_for_block_list):
            if bt_ind < 0:
                continue
            orders = bt_cache[bt_ind][3] or _chemical_bond_orders(
                active_bts[bt_ind], chem_db
            )
            before = len(rows_ia)
            for key, order in orders.items():
                a, b = tuple(key)
                i, j = name_idx.get((block, a)), name_idx.get((block, b))
                if i is not None and j is not None:
                    rows_ia.append(i)
                    rows_ib.append(j)
                    rows_bt.append(int(getattr(bond_type_enum, order)))
            n_intra_by_block[block] = len(rows_ia) - before
        if rows_ia:
            return (
                numpy.asarray(rows_ia, dtype=numpy.int64),
                numpy.asarray(rows_ib, dtype=numpy.int64),
                numpy.asarray(rows_bt, dtype=numpy.int64),
                n_intra_by_block,
            )
        return empty, empty, empty, n_intra_by_block
    if max_bt_bonds <= 0 or n_blocks <= 0:
        return empty, empty, empty, n_intra_by_block
    n_active = len(active_bts)
    bt_src_a = numpy.full((n_active, max_bt_bonds), -1, dtype=numpy.intp)
    bt_src_b = numpy.full((n_active, max_bt_bonds), -1, dtype=numpy.intp)
    bt_btype = numpy.zeros((n_active, max_bt_bonds), dtype=numpy.int64)
    for bt_ind, (src_a, src_b, btypes, _) in bt_cache.items():
        if src_a.size:
            k = src_a.size
            bt_src_a[bt_ind, :k], bt_src_b[bt_ind, :k], bt_btype[bt_ind, :k] = (
                src_a,
                src_b,
                btypes,
            )
    valid_blks = numpy.flatnonzero(bt_for_block >= 0)
    if not valid_blks.size:
        return empty, empty, empty, n_intra_by_block
    v_bts = bt_for_block[valid_blks]
    sa, sb, btp = bt_src_a[v_bts], bt_src_b[v_bts], bt_btype[v_bts]
    in_bounds = sa >= 0
    ia = numpy.where(
        in_bounds, export_idx[valid_blks[:, None], numpy.maximum(sa, 0)], -1
    )
    ib = numpy.where(
        in_bounds, export_idx[valid_blks[:, None], numpy.maximum(sb, 0)], -1
    )
    mask = (ia >= 0) & (ib >= 0)
    n_intra_by_block[valid_blks] = mask.sum(axis=1)
    return ia[mask], ib[mask], btp[mask], n_intra_by_block


def _bonds_from_pose_stack(pose_stack, structure, block_for_atom, *, local_idx=None):
    block_types = pose_stack.block_type_ind64
    connections = pose_stack.inter_residue_connections64
    if block_types.shape[0] > 1 and not (
        numpy.all(block_types == block_types[:1])
        and numpy.all(connections == connections[:1])
    ):
        raise ValueError(
            "poses with different residue types or connections cannot share "
            "one bond table"
        )
    pbt = pose_stack.packed_block_types
    bt_for_block = block_types[0]
    bt_for_block_list = bt_for_block.tolist()
    n_blocks = len(bt_for_block_list)
    active_bts = pbt.active_block_types

    export_idx = numpy.full((n_blocks, pbt.max_n_atoms), -1, dtype=numpy.int64)
    if local_idx is None:
        local_idx = _local_atom_indices(
            active_bts, bt_for_block_list, block_for_atom, structure
        )
    valid_local = local_idx >= 0
    if valid_local.any():
        export_idx[block_for_atom[valid_local], local_idx[valid_local]] = (
            numpy.flatnonzero(valid_local)
        )

    bt_cache: dict[int, tuple] = {}
    has_any_extra = False
    max_bt_bonds = 0
    for bt_ind in bt_for_block_list:
        if bt_ind >= 0 and bt_ind not in bt_cache:
            entry = _bt_bond_arrays(active_bts[bt_ind], pbt.chem_db)
            bt_cache[bt_ind] = entry
            has_any_extra = has_any_extra or entry[3] is not None
            max_bt_bonds = max(max_bt_bonds, int(entry[0].size))

    intra_ia, intra_ib, intra_bt, n_intra_by_block = _collect_intra_bonds(
        bt_for_block,
        bt_for_block_list,
        active_bts,
        pbt.chem_db,
        bt_cache,
        has_any_extra,
        max_bt_bonds,
        export_idx,
        block_for_atom,
        structure,
    )

    sites_for_type: dict[int, frozenset] = {}
    bond_type_enum = biotite.structure.BondType
    coord_btype = int(bond_type_enum.COORDINATION)
    irc0 = connections[0]
    inter_rows, inter_blocks = [], []
    block_ids, conn_ids = numpy.nonzero(irc0[:, :, 0] >= 0)
    for block, conn in zip(block_ids.tolist(), conn_ids.tolist()):
        bt_ind = bt_for_block_list[block]
        if bt_ind < 0:
            continue
        partner, partner_conn = int(irc0[block, conn, 0]), int(irc0[block, conn, 1])
        if (partner, partner_conn) <= (block, conn):
            continue
        p_bt_ind = bt_for_block_list[partner]
        bt, other = active_bts[bt_ind], active_bts[p_bt_ind]
        li = bt.atom_to_idx.get(bt.connections[conn].atom)
        lj = other.atom_to_idx.get(other.connections[partner_conn].atom)
        if li is None or lj is None:
            continue
        i, j = int(export_idx[block, li]), int(export_idx[partner, lj])
        if i >= 0 and j >= 0:
            btype = None
            for cur_bt, cur_ind, cur_conn in (
                (bt, bt_ind, conn),
                (other, p_bt_ind, partner_conn),
            ):
                sites = sites_for_type.get(cur_ind)
                if sites is None:
                    sites = sites_for_type[cur_ind] = frozenset(
                        _site_connections(cur_bt)
                    )
                if cur_bt.connections[cur_conn].name in sites:
                    btype = coord_btype
                    break
            if btype is None:
                order = ChemBondType(bt.connection_bond_types[conn]).name
                btype = int(
                    getattr(bond_type_enum, "SINGLE" if order == "AROMATIC" else order)
                )
            inter_rows.append((i, j, btype))
            inter_blocks.append(block)

    n_intra, n_inter = intra_ia.size, len(inter_rows)
    if n_intra + n_inter == 0:
        bond_array = numpy.empty((0, 3), dtype=numpy.int64)
    elif n_inter == 0:
        bond_array = numpy.column_stack((intra_ia, intra_ib, intra_bt))
    elif n_intra == 0:
        bond_array = numpy.asarray(inter_rows, dtype=numpy.int64)
    else:
        inter_blk_arr = numpy.asarray(inter_blocks, dtype=numpy.intp)
        n_inter_by_block = numpy.bincount(inter_blk_arr, minlength=n_blocks)
        inter_before = numpy.cumsum(n_inter_by_block) - n_inter_by_block
        bond_array = numpy.empty((n_intra + n_inter, 3), dtype=numpy.int64)
        intra_pos = numpy.arange(n_intra, dtype=numpy.intp) + numpy.repeat(
            inter_before, n_intra_by_block
        )
        inter_pos = (
            numpy.arange(n_inter, dtype=numpy.intp)
            + numpy.cumsum(n_intra_by_block)[inter_blk_arr]
        )
        bond_array[intra_pos, 0], bond_array[intra_pos, 1], bond_array[intra_pos, 2] = (
            intra_ia,
            intra_ib,
            intra_bt,
        )
        bond_array[inter_pos] = numpy.asarray(inter_rows, dtype=numpy.int64)

    return biotite.structure.BondList(structure.array_length(), bond_array)


def _renumbered_for_cif(structure):
    from tmol_core.io.atomworks_reader import _renumbered_decreasing_chains

    template = _template_array(structure)
    res_id, ins_code, decreasing = _renumbered_decreasing_chains(template)
    reasons = dict.fromkeys(decreasing, "numbering that decreases within a chain")
    if (res_id == -1).any():
        for chain in dict.fromkeys(template.chain_id.tolist()):
            in_chain = template.chain_id == chain
            if chain not in reasons and (res_id[in_chain] == -1).any():
                reasons[chain] = "a residue id of -1"
                res_id[in_chain] += 1 - res_id[in_chain].min()
    for chain, reason in reasons.items():
        warnings.warn(
            f"Renumbering chain {chain} of the output AtomArray: biotite's CIF "
            f"writer does not support {reason}"
        )
    if not reasons:
        return structure
    structure = structure.copy()
    structure.res_id = res_id
    structure.ins_code = ins_code
    return structure


def _build_co_export_tables(co):
    classes = co.restype_io_equiv_classes
    n_rt, max_atoms = len(classes), co.max_n_canonical_atoms
    max_name = max(
        (len(a) for r in classes for a in co.restypes_ordered_atom_names[r]), default=1
    )
    max_elem = max(
        (len(e) for r in classes for e in co.restypes_atom_elements[r].values()),
        default=1,
    )
    co_atom_names = numpy.full((n_rt, max_atoms), "", dtype=f"<U{max_name}")
    co_atom_elements = numpy.full((n_rt, max_atoms), "", dtype=f"<U{max_elem}")
    co_valid_real = numpy.zeros((n_rt, max_atoms), dtype=bool)
    co_valid_all = numpy.zeros((n_rt, max_atoms), dtype=bool)
    for rt_ind, res_name in enumerate(classes):
        atom_names = co.restypes_ordered_atom_names[res_name][:max_atoms]
        k = len(atom_names)
        if not k:
            continue
        elem_map = co.restypes_atom_elements[res_name]
        virtual = co.restypes_virtual_atoms.get(res_name, frozenset())
        co_atom_names[rt_ind, :k] = atom_names
        co_atom_elements[rt_ind, :k] = [elem_map[a] for a in atom_names]
        co_valid_all[rt_ind, :k] = True
        co_valid_real[rt_ind, :k] = (
            [a not in virtual for a in atom_names] if virtual else True
        )
    return (
        co_atom_names,
        co_atom_elements,
        co_valid_real,
        co_valid_all,
        numpy.asarray(classes, dtype=str),
    )


def _co_export_tables(co):
    virtual_sig = tuple(
        sorted((k, frozenset(v)) for k, v in co.restypes_virtual_atoms.items() if v)
    )
    sig = (co.max_n_canonical_atoms, tuple(co.restype_io_equiv_classes), virtual_sig)
    return _CO_EXPORT_CACHE.get_or_create(co, sig, lambda: _build_co_export_tables(co))


def atom_array_from_canonical_fields(fields, co, *, include_virtual_atoms=False):
    """Export a prepared canonical batch, including incomplete models."""
    from tmol_core.runtime import to_numpy

    host = SimpleNamespace(
        coords=to_numpy(fields["coords"]),
        res_types=to_numpy(fields["res_types"]),
        chain_id=to_numpy(fields["chain_id"]),
        res_labels=fields.get("res_labels", fields.get("res_num")),
        residue_insertion_codes=fields.get("res_ins_codes"),
        chain_labels=fields.get("chain_labels"),
        atom_occupancy=fields.get("atom_occupancy"),
        atom_b_factor=fields.get("atom_b_factor"),
        metal_origins=fields.get("metal_origins"),
        residue_annotations=fields.get("residue_annotations"),
    )
    return _biotite_from_canonical_form_impl(host, co, include_virtual_atoms)[0]


def _biotite_from_canonical_form_impl(
    cf, co, include_virtual_atoms, *, return_columns: bool = False
):
    """The exported structure, and the canonical residue of each of its atoms."""
    import biotite.structure as struc

    n_poses, n_residues, max_atoms = cf.coords.shape[:3]
    if n_poses == 0:
        result = struc.AtomArrayStack(0, 0)
        for name, values in (
            ("b_factor", cf.atom_b_factor),
            ("occupancy", cf.atom_occupancy),
        ):
            if values is not None:
                result.set_annotation(name, numpy.empty(0, dtype=values.dtype))
        if cf.residue_annotations is not None:
            for name in cf.residue_annotations.dtype.names:
                dtype = cf.residue_annotations.dtype.fields[name][0]
                result.set_annotation(
                    name, numpy.empty(0, dtype=str if dtype == object else dtype)
                )
        empty = numpy.empty(0, dtype=int)
        return (result, empty, empty) if return_columns else (result, empty)
    if n_poses > 1 and not _poses_have_identical_metadata(cf):
        raise ValueError(
            "Cannot convert CanonicalForm with multiple poses to biotite structure: "
            "poses have different metadata. Only coordinate differences are allowed "
            "for multi-pose conversion."
        )

    coords = cf.coords
    res_types = cf.res_types[0]
    present = ~numpy.isnan(coords).any(axis=-1)
    atom_mask = present[0] if n_poses == 1 else present.any(axis=0)
    co_atom_names, co_atom_elements, co_valid_real, co_valid_all, co_res_names = (
        _co_export_tables(co)
    )
    valid_res = res_types >= 0
    safe_rt = numpy.where(valid_res, res_types, 0)
    keep_table = co_valid_all if include_virtual_atoms else co_valid_real
    n_cols = min(max_atoms, keep_table.shape[1])
    keep = atom_mask[:, :n_cols] & valid_res[:, None] & keep_table[safe_rt, :n_cols]
    rows, columns = numpy.nonzero(keep)
    rt_rows = res_types[rows]
    result = (
        struc.AtomArray(len(rows))
        if n_poses == 1
        else struc.AtomArrayStack(n_poses, len(rows))
    )
    selected = coords[:, rows, columns]
    if n_poses > 1:
        selected[~present[:, rows, columns]] = numpy.nan
    result.coord = selected[0] if n_poses == 1 else selected
    result.set_annotation("atom_name", co_atom_names[rt_rows, columns])
    result.set_annotation("element", co_atom_elements[rt_rows, columns])
    result.set_annotation("res_name", co_res_names[rt_rows])
    chain_labels = (
        cf.chain_labels if cf.chain_labels is not None else cf.chain_id.astype(str)
    )
    res_labels = (
        cf.res_labels
        if cf.res_labels is not None
        else numpy.arange(1, n_residues + 1)[None, :]
    )
    result.set_annotation("chain_id", numpy.asarray(chain_labels[0, rows], dtype=str))
    result.set_annotation("res_id", res_labels[0, rows])
    if cf.residue_insertion_codes is not None:
        result.set_annotation(
            "ins_code", numpy.asarray(cf.residue_insertion_codes[0, rows], dtype=str)
        )
    for name, values in (
        ("b_factor", cf.atom_b_factor),
        ("occupancy", cf.atom_occupancy),
    ):
        if values is not None:
            result.set_annotation(name, values[0, rows, columns].copy())
    if cf.residue_annotations is not None:
        annotations = cf.residue_annotations[0, rows]
        for name in annotations.dtype.names:
            values = annotations[name]
            result.set_annotation(
                name, values.astype(str) if values.dtype == object else values
            )
    return (result, rows, columns) if return_columns else (result, rows)


def _poses_have_identical_metadata(cf) -> bool:
    """True when all poses in ``cf`` share non-coordinate metadata."""
    if cf.coords.shape[0] <= 1:
        return True
    if not (
        numpy.all(cf.chain_id[0] == cf.chain_id[1:])
        and numpy.all(cf.res_types[0] == cf.res_types[1:])
    ):
        return False
    for values in (
        cf.res_labels,
        cf.residue_insertion_codes,
        cf.chain_labels,
        cf.atom_b_factor,
        cf.atom_occupancy,
        cf.metal_origins,
        cf.residue_annotations,
    ):
        if values is not None and not all(
            numpy.array_equal(values[0], row, equal_nan=values.dtype.kind in "fc")
            for row in values[1:]
        ):
            return False
    return True


def _export_atom_maps(co, pbt):
    from tmol_core.io.canonical import _create_bt_to_canonical_atom_mapping

    classes, atom_map = _create_bt_to_canonical_atom_mapping(co, pbt)
    inv_map = numpy.full(
        (len(pbt.active_block_types), co.max_n_canonical_atoms), -1, dtype=numpy.intp
    )
    for bt_ind, bt in enumerate(pbt.active_block_types):
        n_a = len(bt.atoms)
        if n_a:
            can = atom_map[bt_ind, :n_a]
            valid = can >= 0
            inv_map[bt_ind, can[valid]] = numpy.flatnonzero(valid)
    return classes, atom_map, inv_map


def canonical_export_form(pose, co, chain_id):
    """Project detached host coordinates/metadata using shared canonical atom IDs.

    This is an export view, not a canonical construction record: inter-residue
    bonds are carried by the pose and assembled by the same exporter below.
    """
    from tmol_core.cache import AnnotationKey, PreparationCache
    from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY

    pbt = pose.packed_block_types
    cache = getattr(pbt, "_export_preparations", None)
    if cache is None:
        cache = pbt._export_preparations = PreparationCache()
    classes, atom_map, inv_map = cache.get_or_create(
        "canonical_atoms",
        AnnotationKey.from_sources(co, pbt.chem_db),
        lambda: _export_atom_maps(co, pbt),
    )
    types = pose.block_type_ind64
    real = types >= 0
    poses, blocks = types.shape
    local = numpy.arange(pbt.max_n_atoms)
    counts = numpy.array([len(bt.atoms) for bt in pbt.active_block_types])
    present = real[..., None] & (local < counts[numpy.maximum(types, 0)][..., None])
    p, b, a = numpy.nonzero(present)
    canonical = atom_map[types[p, b], a]
    if numpy.any(canonical < 0):
        raise ValueError(
            "pose atom has no identity in the requested canonical ordering"
        )
    source = pose.block_coord_offset[p, b] + a
    shape = (poses, blocks, co.max_n_canonical_atoms)
    coords = numpy.full((*shape, 3), numpy.nan, pose.coords.dtype)
    coords[p, b, canonical] = pose.coords[p, source]
    res_types = numpy.full((poses, blocks), -1, numpy.int32)
    res_types[real] = classes[types[real]]
    metadata = pose.pdb_info
    values = dict(
        coords=coords, res_types=res_types, chain_id=chain_id, _inv_atom_map=inv_map
    )
    for name, default in (
        ("atom_occupancy", DEFAULT_ATOM_OCCUPANCY),
        ("atom_b_factor", DEFAULT_ATOM_B_FACTOR),
    ):
        out = numpy.full(shape, default, numpy.float32)
        old = getattr(metadata, name, None)
        if old is not None:
            out[p, b, canonical] = old[p, source]
        values[name] = out
    for name, field in (
        ("res_labels", "residue_labels"),
        ("chain_labels", "chain_labels"),
        ("residue_insertion_codes", "residue_insertion_codes"),
        ("metal_origins", "metal_origins"),
        ("residue_annotations", "residue_annotations"),
    ):
        value = getattr(metadata, field, None)
        values[name] = None if value is None else numpy.asarray(value)
    return SimpleNamespace(**values)


def atom_array_from_host_pose(
    pose, co, chain_id, *, merge_fragments=True, include_virtual_atoms=False
):
    """Export real molecular atoms, declared bonds, metadata and original identities."""
    from tmol_core.ligand.fragment_imposition import recombine_fragmented_ligands

    cf = canonical_export_form(pose, co, chain_id)
    structure, blocks, columns = _biotite_from_canonical_form_impl(
        cf, co, include_virtual_atoms, return_columns=True
    )
    if cf.coords.shape[0] == 0:
        structure.bonds = biotite.structure.BondList(0)
        structure.set_annotation("charge", numpy.empty(0, dtype=numpy.int8))
        structure.set_annotation("is_polymer", numpy.empty(0, dtype=bool))
        return structure
    bt_for_atom = pose.block_type_ind64[0, blocks]
    local_idx = numpy.where(
        bt_for_atom >= 0, cf._inv_atom_map[numpy.maximum(bt_for_atom, 0), columns], -1
    )
    structure.bonds = _bonds_from_pose_stack(
        pose, structure, blocks, local_idx=local_idx
    )
    structure.set_annotation(
        "charge",
        _charges_from_pose_stack(pose, structure, blocks, local_idx=local_idx),
    )
    if "is_polymer" not in structure.get_annotation_categories():
        polymer = numpy.array(
            [
                bt.properties.polymer.is_polymer
                for bt in pose.packed_block_types.active_block_types
            ]
        )
        structure.set_annotation(
            "is_polymer", polymer[pose.block_type_ind64[0, blocks]]
        )
    if not include_virtual_atoms and cf.metal_origins is not None:
        structure, blocks = _with_metals_rejoined(
            structure, blocks, cf.metal_origins[0]
        )
    if merge_fragments and pose.split_block_mapping is not None:
        structure = recombine_fragmented_ligands(
            structure,
            pose.split_block_mapping,
            cf.res_labels,
            pose.block_type_ind64,
            pose.packed_block_types.active_block_types,
            block_for_atom=blocks,
        )
    return _renumbered_for_cif(structure)


def atom_array_from_pose_arrays(
    coords,
    block_type_ind,
    block_coord_offset,
    inter_residue_connections,
    packed_block_types,
    pdb_info,
    split_block_mapping,
    *,
    co=None,
    default_ordering,
    ordering_cls,
    chain_id=None,
    merge_fragments: bool = True,
    include_virtual_atoms: bool = False,
):
    """Shared frontend driver for ``atom_array_from_pose_stack``."""
    from tmol_core.io.chain_deduction import chain_indices, connection_masks

    if co is None:
        co = default_ordering()
        known = set(co.restype_io_equiv_classes)
        if any(
            bt.io_equiv_class not in known
            for bt in packed_block_types.active_block_types
        ):
            co = ordering_cls.from_chemdb(packed_block_types.chem_db)
    if chain_id is None:
        chain_id = chain_indices(
            block_type_ind,
            inter_residue_connections,
            connection_masks(
                packed_block_types.active_block_types, packed_block_types.max_n_conn
            ),
        )
    host = SimpleNamespace(
        coords=coords,
        block_type_ind64=block_type_ind,
        block_coord_offset=block_coord_offset,
        inter_residue_connections64=inter_residue_connections,
        packed_block_types=packed_block_types,
        pdb_info=pdb_info,
        split_block_mapping=split_block_mapping,
    )
    return atom_array_from_host_pose(
        host,
        co,
        chain_id,
        merge_fragments=merge_fragments,
        include_virtual_atoms=include_virtual_atoms,
    )


def atom_array_from_pose_stack(
    pose_stack,
    canonical_ordering=None,
    *,
    merge_fragments: bool = True,
    include_virtual_atoms: bool = False,
):
    """Convert a Torch or JAX PoseStack to a Biotite AtomArray or AtomArrayStack."""
    from tmol_core.runtime import backend_for_pose

    be = backend_for_pose(pose_stack)
    return atom_array_from_pose_arrays(
        be.to_numpy(pose_stack.coords),
        be.to_numpy(pose_stack.block_type_ind),
        be.to_numpy(pose_stack.block_coord_offset),
        be.to_numpy(pose_stack.inter_residue_connections),
        pose_stack.packed_block_types,
        pose_stack.pdb_info,
        pose_stack.split_block_mapping,
        co=canonical_ordering,
        default_ordering=be.canonical_ordering_default,
        ordering_cls=be.canonical_ordering_cls(),
        merge_fragments=merge_fragments,
        include_virtual_atoms=include_virtual_atoms,
    )
