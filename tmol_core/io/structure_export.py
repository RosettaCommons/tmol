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


def _charges_from_pose_stack(pose_stack, structure, block_for_atom):
    """Per-atom formal charges for an exported structure from its block types."""
    pbt = pose_stack.packed_block_types
    bt_for_block = pose_stack.block_type_ind64[0].tolist()
    irc0 = pose_stack.inter_residue_connections64[0]
    active_bts = pbt.active_block_types
    atom_types_by_name = {at.name: at for at in pbt.chem_db.atom_types}

    bt_cache = {}
    block_charges = []
    for block, bt_ind in enumerate(bt_for_block):
        if bt_ind < 0:
            block_charges.append(None)
            continue
        n_conn = len(active_bts[bt_ind].connections)
        connected = frozenset(ci for ci in range(n_conn) if irc0[block, ci, 0] >= 0)
        key = (bt_ind, connected)
        if key not in bt_cache:
            bt_cache[key] = _bt_formal_charges(
                active_bts[bt_ind], pbt.chem_db, connected, atom_types_by_name
            )
        block_charges.append(bt_cache[key])

    charges = numpy.zeros(structure.array_length(), dtype=numpy.int8)
    for idx, (block, name) in enumerate(
        zip(block_for_atom.tolist(), structure.atom_name.tolist())
    ):
        bt_ind = bt_for_block[block]
        if bt_ind < 0:
            continue
        li = active_bts[bt_ind].atom_to_idx.get(name)
        if li is not None:
            charges[idx] = block_charges[block][li]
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
    atoms = bt.atoms
    bonds = bt.bonds
    io_orders = bt.io_bond_orders
    a2i = bt.atom_to_idx
    atom_types = chem_db.atom_types
    # Cache only when every chemistry container is immutable, keying on exact
    # container identities so any attribute replacement invalidates immediately.
    if (
        type(atoms) is tuple
        and type(bonds) is tuple
        and type(io_orders) is tuple
        and type(atom_types) is tuple
        and isinstance(a2i, frozendict)
        and all(type(b) is tuple for b in bonds)
        and all(type(o) is tuple for o in io_orders)
    ):
        sig = (id(atoms), id(bonds), id(io_orders), id(a2i), id(atom_types))
        cached = _BT_BOND_CACHE.get_or_create_many(
            (bt, chem_db),
            sig,
            lambda: (
                atoms,
                bonds,
                io_orders,
                a2i,
                atom_types,
                _build_bt_bond_arrays(bt, chem_db),
            ),
        )
        if (
            cached[0] is atoms
            and cached[1] is bonds
            and cached[2] is io_orders
            and cached[3] is a2i
            and cached[4] is atom_types
        ):
            return cached[5]
    return _build_bt_bond_arrays(bt, chem_db)


def _bonds_from_pose_stack(pose_stack, structure, block_for_atom):  # noqa: C901
    """The bond table of an exported structure, from the pose's residue types, which
    every pose of the stack must share; bonds to atoms left out are dropped."""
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
    a2i_by_block = [
        active_bts[bt_ind].atom_to_idx if bt_ind >= 0 else None
        for bt_ind in bt_for_block_list
    ]
    blocks_list = block_for_atom.tolist()
    atom_names_list = structure.atom_name.tolist()
    local_idx = numpy.fromiter(
        (
            a2i_by_block[b].get(name, -1) if a2i_by_block[b] is not None else -1
            for b, name in zip(blocks_list, atom_names_list)
        ),
        dtype=numpy.intp,
        count=len(blocks_list),
    )
    valid_local = local_idx >= 0
    if valid_local.any():
        export_idx[block_for_atom[valid_local], local_idx[valid_local]] = (
            numpy.flatnonzero(valid_local)
        )

    # Scoped per export call so mutations to BlockType bond metadata are always seen.
    bt_cache: dict[int, tuple] = {}
    has_any_extra = False
    max_bt_bonds = 0
    for bt_ind in bt_for_block_list:
        if bt_ind >= 0 and bt_ind not in bt_cache:
            entry = _bt_bond_arrays(active_bts[bt_ind], pbt.chem_db)
            bt_cache[bt_ind] = entry
            if entry[3] is not None:
                has_any_extra = True
            if entry[0].size > max_bt_bonds:
                max_bt_bonds = int(entry[0].size)

    sites_for_type = {}

    def metal_bond(bt, bt_ind, conn):
        if bt_ind not in sites_for_type:
            sites_for_type[bt_ind] = frozenset(_site_connections(bt))
        return bt.connections[conn].name in sites_for_type[bt_ind]

    coord_btype = int(biotite.structure.BondType.COORDINATION)
    bond_type_enum = biotite.structure.BondType

    if has_any_extra:
        index = {
            (b, name): i
            for i, (b, name) in enumerate(zip(blocks_list, atom_names_list))
        }
        irc = connections[0].tolist()
        bonds = []
        for block, bt_ind in enumerate(bt_for_block_list):
            if bt_ind < 0:
                continue
            bt = active_bts[bt_ind]
            orders = bt_cache[bt_ind][3]
            if orders is None:
                orders = _chemical_bond_orders(bt, pbt.chem_db)
            for key, order in orders.items():
                a, b = tuple(key)
                i, j = index.get((block, a)), index.get((block, b))
                if i is not None and j is not None:
                    bonds.append((i, j, int(getattr(bond_type_enum, order))))
            for conn, (partner, partner_conn) in enumerate(irc[block]):
                if partner < 0 or (partner, partner_conn) <= (block, conn):
                    continue
                other = active_bts[bt_for_block_list[partner]]
                i = index.get((block, bt.connections[conn].atom))
                j = index.get((partner, other.connections[partner_conn].atom))
                if i is None or j is None:
                    continue
                if metal_bond(bt, bt_ind, conn) or metal_bond(
                    other, bt_for_block_list[partner], partner_conn
                ):
                    bonds.append((i, j, coord_btype))
                else:
                    order = ChemBondType(bt.connection_bond_types[conn]).name
                    btype = int(
                        getattr(
                            bond_type_enum,
                            "SINGLE" if order == "AROMATIC" else order,
                        )
                    )
                    bonds.append((i, j, btype))
        bond_array = (
            numpy.asarray(bonds, dtype=numpy.int64)
            if bonds
            else numpy.empty((0, 3), dtype=numpy.int64)
        )
        return biotite.structure.BondList(structure.array_length(), bond_array)

    # Emit intra-residue bonds in exact block order using padded per-type arrays.
    n_active_bts = len(active_bts)
    n_intra_by_block = numpy.zeros((n_blocks,), dtype=numpy.int64)
    intra_ia = numpy.empty((0,), dtype=numpy.int64)
    intra_ib = numpy.empty((0,), dtype=numpy.int64)
    intra_bt = numpy.empty((0,), dtype=numpy.int64)
    if max_bt_bonds > 0 and n_blocks > 0:
        bt_src_a = numpy.full((n_active_bts, max_bt_bonds), -1, dtype=numpy.intp)
        bt_src_b = numpy.full((n_active_bts, max_bt_bonds), -1, dtype=numpy.intp)
        bt_btype = numpy.zeros((n_active_bts, max_bt_bonds), dtype=numpy.int64)
        for bt_ind, (src_a, src_b, btypes, _) in bt_cache.items():
            k = src_a.size
            if k:
                bt_src_a[bt_ind, :k] = src_a
                bt_src_b[bt_ind, :k] = src_b
                bt_btype[bt_ind, :k] = btypes
        valid_blks = numpy.flatnonzero(bt_for_block >= 0)
        if valid_blks.size:
            v_bts = bt_for_block[valid_blks]
            sa = bt_src_a[v_bts]
            sb = bt_src_b[v_bts]
            btp = bt_btype[v_bts]
            in_bounds = sa >= 0
            ia = numpy.where(
                in_bounds,
                export_idx[valid_blks[:, None], numpy.maximum(sa, 0)],
                -1,
            )
            ib = numpy.where(
                in_bounds,
                export_idx[valid_blks[:, None], numpy.maximum(sb, 0)],
                -1,
            )
            mask = (ia >= 0) & (ib >= 0)
            n_intra_by_block[valid_blks] = mask.sum(axis=1)
            intra_ia = ia[mask]
            intra_ib = ib[mask]
            intra_bt = btp[mask]

    irc0 = connections[0]
    inter_rows = []
    inter_blocks = []
    block_ids, conn_ids = numpy.nonzero(irc0[:, :, 0] >= 0)
    for block, conn in zip(block_ids.tolist(), conn_ids.tolist()):
        bt_ind = bt_for_block_list[block]
        if bt_ind < 0:
            continue
        partner = int(irc0[block, conn, 0])
        partner_conn = int(irc0[block, conn, 1])
        if (partner, partner_conn) <= (block, conn):
            continue
        partner_bt_ind = bt_for_block_list[partner]
        bt = active_bts[bt_ind]
        other = active_bts[partner_bt_ind]
        li = bt.atom_to_idx.get(bt.connections[conn].atom)
        lj = other.atom_to_idx.get(other.connections[partner_conn].atom)
        if li is None or lj is None:
            continue
        i = int(export_idx[block, li])
        j = int(export_idx[partner, lj])
        if i < 0 or j < 0:
            continue
        if metal_bond(bt, bt_ind, conn) or metal_bond(
            other, partner_bt_ind, partner_conn
        ):
            inter_rows.append((i, j, coord_btype))
        else:
            order = ChemBondType(bt.connection_bond_types[conn]).name
            btype = int(
                getattr(bond_type_enum, "SINGLE" if order == "AROMATIC" else order)
            )
            inter_rows.append((i, j, btype))
        inter_blocks.append(block)

    n_intra = intra_ia.size
    n_inter = len(inter_rows)
    total = n_intra + n_inter
    if total == 0:
        bond_array = numpy.empty((0, 3), dtype=numpy.int64)
    elif n_inter == 0:
        bond_array = numpy.column_stack((intra_ia, intra_ib, intra_bt))
    elif n_intra == 0:
        bond_array = numpy.asarray(inter_rows, dtype=numpy.int64)
    else:
        # Interleave each block's inter-residue bonds immediately after its
        # intra-residue bonds, matching the block-by-block emission order.
        inter_arr = numpy.asarray(inter_rows, dtype=numpy.int64)
        inter_blk_arr = numpy.asarray(inter_blocks, dtype=numpy.intp)
        n_inter_by_block = numpy.bincount(inter_blk_arr, minlength=n_blocks)
        inter_before = numpy.cumsum(n_inter_by_block) - n_inter_by_block
        intra_up_to = numpy.cumsum(n_intra_by_block)

        bond_array = numpy.empty((total, 3), dtype=numpy.int64)
        intra_pos = numpy.arange(n_intra, dtype=numpy.intp) + numpy.repeat(
            inter_before, n_intra_by_block
        )
        inter_pos = numpy.arange(n_inter, dtype=numpy.intp) + intra_up_to[inter_blk_arr]
        bond_array[intra_pos, 0] = intra_ia
        bond_array[intra_pos, 1] = intra_ib
        bond_array[intra_pos, 2] = intra_bt
        bond_array[inter_pos] = inter_arr

    return biotite.structure.BondList(structure.array_length(), bond_array)


def _renumbered_for_cif(structure):
    """Renumber, with a warning, the chains biotite's CIF round trip cannot carry.

    biotite reads a label_seq_id of -1 as missing, and atomworks rejects numbering
    that decreases within a chain: the first is shifted to start at 1, the second 1..N.
    """
    from tmol_core.io.atomworks_reader import _renumbered_decreasing_chains

    template = _template_array(structure)
    res_id, ins_code, decreasing = _renumbered_decreasing_chains(template)
    reasons = dict.fromkeys(decreasing, "numbering that decreases within a chain")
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


def _biotite_from_canonical_form_impl(cf, co, include_virtual_atoms):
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
        return result, numpy.empty(0, dtype=int)
    if n_poses > 1 and not _poses_have_identical_metadata(cf):
        raise ValueError(
            "Cannot convert CanonicalForm with multiple poses to biotite structure: "
            "poses have different metadata. Only coordinate differences are allowed "
            "for multi-pose conversion."
        )

    coords = cf.coords
    res_types = cf.res_types[0]
    present = ~numpy.isnan(coords).any(axis=-1)
    atom_mask = present.any(axis=0)
    names, elements, rows, columns = [], [], [], []
    for res_id in numpy.flatnonzero(res_types >= 0):
        res_name = co.restype_io_equiv_classes[res_types[res_id]]
        atom_names = co.restypes_ordered_atom_names[res_name][:max_atoms]
        virtual = (
            frozenset()
            if include_virtual_atoms
            else co.restypes_virtual_atoms.get(res_name, frozenset())
        )
        indices = [
            i
            for i in numpy.flatnonzero(atom_mask[res_id, : len(atom_names)])
            if atom_names[i] not in virtual
        ]
        names.extend(atom_names[i] for i in indices)
        elements.extend(
            co.restypes_atom_elements[res_name][atom_names[i]] for i in indices
        )
        rows.extend([res_id] * len(indices))
        columns.extend(indices)
    rows, columns = numpy.asarray(rows, dtype=int), numpy.asarray(columns, dtype=int)
    result = (
        struc.AtomArray(len(rows))
        if n_poses == 1
        else struc.AtomArrayStack(n_poses, len(rows))
    )
    selected = coords[:, rows, columns]
    selected[~present[:, rows, columns]] = numpy.nan
    result.coord = selected[0] if n_poses == 1 else selected
    result.set_annotation("atom_name", numpy.asarray(names, dtype=str))
    result.set_annotation("element", numpy.asarray(elements, dtype=str))
    result.set_annotation(
        "res_name", numpy.asarray(co.restype_io_equiv_classes)[res_types[rows]]
    )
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
    return result, rows


def _poses_have_identical_metadata(cf) -> bool:
    """Check if all poses in the CanonicalForm have identical metadata.

    Returns True if all poses have the same:
    - chain_id
    - res_types
    - res_labels
    - residue_insertion_codes
    - chain_labels
    - atom_occupancy and atom_b_factor

    Only coordinates are allowed to differ between poses.
    """
    n_poses = cf.coords.shape[0]

    if n_poses <= 1:
        return True

    if not numpy.all(cf.chain_id[0] == cf.chain_id[1:]):
        return False

    if not numpy.all(cf.res_types[0] == cf.res_types[1:]):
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


def canonical_export_form(pose, co, chain_id):
    """Project detached host coordinates/metadata using shared canonical atom IDs.

    This is an export view, not a canonical construction record: inter-residue
    bonds are carried by the pose and assembled by the same exporter below.
    """
    from tmol_core.cache import AnnotationKey, PreparationCache
    from tmol_core.io.canonical import _create_bt_to_canonical_atom_mapping
    from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY

    pbt = pose.packed_block_types
    cache = getattr(pbt, "_export_preparations", None)
    if cache is None:
        cache = pbt._export_preparations = PreparationCache()
    classes, atom_map = cache.get_or_create(
        "canonical_atoms",
        AnnotationKey.from_sources(co, pbt.chem_db),
        lambda: _create_bt_to_canonical_atom_mapping(co, pbt),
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
    values = dict(coords=coords, res_types=res_types, chain_id=chain_id)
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
    structure, blocks = _biotite_from_canonical_form_impl(cf, co, include_virtual_atoms)
    if cf.coords.shape[0] == 0:
        structure.bonds = biotite.structure.BondList(0)
        structure.set_annotation("charge", numpy.empty(0, dtype=numpy.int8))
        structure.set_annotation("is_polymer", numpy.empty(0, dtype=bool))
        return structure
    structure.bonds = _bonds_from_pose_stack(pose, structure, blocks)
    structure.set_annotation(
        "charge", _charges_from_pose_stack(pose, structure, blocks)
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
