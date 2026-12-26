"""Shared chemical spanning trees and generational kinematic stencils.

Inputs are refined structural residue types. Native execution frontends own
device conversion; chemistry, torsion priorities, fragment joining, scan paths
and padding conventions are prepared once here.
"""

import attr
import numpy

from . import NodeType

_BOND = int(NodeType.bond)
_JUMP = int(NodeType.jump)


def _empty_kinematic_stencil_arrays(
    lead,
    n_input_types: int,
    n_output_types: int,
    n_atoms: int,
    n_conn: int,
    max_n_gens: int,
    max_n_scan_path_segs_per_gen: int,
    max_n_nodes_per_gen: int,
    n_torsions: int,
    *,
    int_dtype,
):
    io = lead + (n_input_types, n_output_types)
    gen_seg = io + (max_n_gens, max_n_scan_path_segs_per_gen)
    return dict(
        parents=numpy.full(lead + (n_input_types, n_atoms), -1, dtype=int_dtype),
        dof_type=numpy.full(lead + (n_input_types, n_atoms), -1, dtype=int_dtype),
        input_conn_atom=numpy.full(lead + (n_input_types,), -1, dtype=int_dtype),
        n_gens=numpy.zeros(io, dtype=int_dtype),
        n_nodes_for_gen=numpy.zeros(io + (max_n_gens,), dtype=int_dtype),
        nodes_for_gen=numpy.full(
            io + (max_n_gens, max_n_nodes_per_gen), -1, dtype=int_dtype
        ),
        n_scan_path_segs=numpy.zeros(io + (max_n_gens,), dtype=int_dtype),
        scan_path_seg_that_builds_output_conn=numpy.full(
            io + (n_conn, 2), -1, dtype=int_dtype
        ),
        scan_path_seg_starts=numpy.full(gen_seg, -1, dtype=int_dtype),
        scan_path_seg_is_real=numpy.zeros(gen_seg, dtype=bool),
        scan_path_seg_is_inter_block=numpy.zeros(gen_seg, dtype=bool),
        scan_path_seg_lengths=numpy.zeros(gen_seg, dtype=int_dtype),
        uaid_for_torsion_by_inconn=numpy.full(
            lead + (n_input_types, n_torsions, 3), -1, dtype=int_dtype
        ),
        torsion_direction=numpy.full(
            lead + (n_input_types, n_torsions), 1, dtype=int_dtype
        ),
    )


@attr.define
class BTGenerationalSegScanPathSegs:
    jump_atom: int
    parents: numpy.ndarray
    dof_type: numpy.ndarray
    input_conn_atom: numpy.ndarray
    n_gens: numpy.ndarray
    n_nodes_for_gen: numpy.ndarray
    nodes_for_gen: numpy.ndarray
    n_scan_path_segs: numpy.ndarray
    scan_path_seg_that_builds_output_conn: numpy.ndarray
    scan_path_seg_starts: numpy.ndarray
    scan_path_seg_is_real: numpy.ndarray
    scan_path_seg_is_inter_block: numpy.ndarray
    scan_path_seg_lengths: numpy.ndarray
    uaid_for_torsion_by_inconn: numpy.ndarray
    torsion_direction: numpy.ndarray

    @classmethod
    def empty(
        cls,
        n_input_types: int,
        n_output_types: int,
        n_atoms: int,
        n_conn: int,
        max_n_gens: int,
        max_n_scan_path_segs_per_gen: int,
        max_n_nodes_per_gen: int,
        n_torsions: int,
    ):
        return cls(
            jump_atom=-1,
            **_empty_kinematic_stencil_arrays(
                (),
                n_input_types,
                n_output_types,
                n_atoms,
                n_conn,
                max_n_gens,
                max_n_scan_path_segs_per_gen,
                max_n_nodes_per_gen,
                n_torsions,
                int_dtype=numpy.int32,
            ),
        )


def _compute_generation_depth(
    n_atoms,
    rev_bfto,
    atom_kids,
    is_on_primary,
    j_conn_atom,
    not_leaf,
    is_conn_atom,
    is_on_exit,
    first_desc,
    rooted_by_atom,
):
    """Leaf-to-root generation-depth DP prioritizing exit scan-path segments."""
    gen_depth = [1] * n_atoms
    for k in rev_bfto:
        kids = atom_kids[k]
        if not kids:
            continue
        if (is_on_primary[k] and k == j_conn_atom) or (
            not is_on_primary[k] and not_leaf and is_conn_atom[k]
        ):
            gen_depth[k] = max(gen_depth[kid] for kid in kids) + 1
            continue
        if not is_on_primary[k]:
            if not_leaf:
                for kid in kids:
                    if is_on_exit[kid]:
                        first_desc[k] = kid
                        is_on_exit[k] = True
                        kid_conn = rooted_by_atom[kid]
                        assert kid_conn >= 0
                        rooted_by_atom[k] = kid_conn
                        rooted_by_atom[kid] = -1
                        break
            if not is_on_exit[k]:
                first_desc[k] = max(kids, key=gen_depth.__getitem__)
        fd = first_desc[k]
        gen_depth[k] = max(
            gen_depth[kid] if kid == fd else gen_depth[kid] + 1 for kid in kids
        )
    return gen_depth


def _pack_generation_segments(
    segs_by_gen, is_conn_atom, not_leaf, rooted_by_atom, gen_out, seg_out
):
    """Flatten per-generation scan-path segments and record output-conn owners."""
    max_segs = 0
    max_nodes = 0
    starts_by_gen = []
    lengths_by_gen = []
    inter_by_gen = []
    flat_nodes_by_gen = []
    for k, segs in enumerate(segs_by_gen):
        n_segs = len(segs)
        if n_segs > max_segs:
            max_segs = n_segs
        starts = []
        lengths = []
        is_inter = []
        flat = []
        offset = 0
        first_idx = 0 if k == 0 else 1
        for l_idx, path in enumerate(segs):
            plen = len(path)
            starts.append(offset)
            lengths.append(plen)
            offset += plen
            flat.extend(path)
            is_inter.append(
                (is_conn_atom[path[-1]] and not_leaf) or (k == 0 and l_idx == 0)
            )
            conn_for_path = rooted_by_atom[path[first_idx]]
            if conn_for_path != -1:
                gen_out[conn_for_path] = k
                seg_out[conn_for_path] = l_idx
        if offset > max_nodes:
            max_nodes = offset
        starts_by_gen.append(starts)
        lengths_by_gen.append(lengths)
        inter_by_gen.append(is_inter)
        flat_nodes_by_gen.append(flat)
    return (
        max_segs,
        max_nodes,
        starts_by_gen,
        lengths_by_gen,
        inter_by_gen,
        flat_nodes_by_gen,
    )


def _build_in_out_scan_segments(
    i,
    i_conn_atom,
    j,
    n_atoms,
    conn_atoms,
    jump_atom,
    n_conn,
    preds,
    bfto_list,
    rev_bfto,
    atom_kids,
    is_conn_atom,
):
    """Build generational scan-path segments for one ``(in_type, out_type)`` pair."""
    not_leaf = j != n_conn + 1
    rooted_by_atom = [-1] * n_atoms
    gen_out = [-1] * n_conn
    seg_out = [-1] * n_conn

    is_on_primary = [False] * n_atoms
    first_desc = [-9999] * n_atoms
    j_conn_atom = -1
    primary_seg = None

    if not_leaf:
        j_conn_atom = conn_atoms[j] if j < n_conn else jump_atom
        is_on_primary[i_conn_atom] = True
        primary_seg = []
        focused = j_conn_atom
        while focused != i_conn_atom:
            is_on_primary[focused] = True
            primary_seg.append(focused)
            pred = preds[focused]
            first_desc[pred] = focused
            focused = pred
        primary_seg.append(i_conn_atom)
        primary_seg.reverse()

        is_on_exit = is_on_primary.copy()
        for k in range(n_conn):
            if k == i or k == j:
                continue
            ka = conn_atoms[k]
            is_on_exit[ka] = True
            rooted_by_atom[ka] = k
        if j < n_conn:
            gen_out[j] = 0
            seg_out[j] = 0
    else:
        is_on_exit = [False] * n_atoms

    gen_depth = _compute_generation_depth(
        n_atoms,
        rev_bfto,
        atom_kids,
        is_on_primary,
        j_conn_atom,
        not_leaf,
        is_conn_atom,
        is_on_exit,
        first_desc,
        rooted_by_atom,
    )

    ij_n_gens = gen_depth[i_conn_atom]
    segs_by_gen: list[list[list[int]]] = [[] for _ in range(ij_n_gens)]
    processed = is_on_primary.copy()
    gen_to_build = [-1] * n_atoms
    if primary_seg is not None:
        segs_by_gen[0].append(primary_seg)
        for atom in primary_seg:
            gen_to_build[atom] = 0

    for k in bfto_list:
        if processed[k]:
            continue
        assert k != i_conn_atom or not not_leaf
        if k != i_conn_atom:
            p = preds[k]
            path = [p]
            gen_val = gen_to_build[p] + 1
        else:
            path = []
            gen_val = 0
        focused = k
        while focused >= 0:
            gen_to_build[focused] = gen_val
            path.append(focused)
            processed[focused] = True
            focused = first_desc[focused]

        segs = segs_by_gen[gen_val]
        if segs and is_on_exit[k]:
            segs.insert(0, path)
        else:
            segs.append(path)

    (
        max_segs,
        max_nodes,
        starts_by_gen,
        lengths_by_gen,
        inter_by_gen,
        flat_nodes_by_gen,
    ) = _pack_generation_segments(
        segs_by_gen, is_conn_atom, not_leaf, rooted_by_atom, gen_out, seg_out
    )

    return (
        ij_n_gens,
        max_segs,
        max_nodes,
        gen_out,
        seg_out,
        starts_by_gen,
        lengths_by_gen,
        inter_by_gen,
        flat_nodes_by_gen,
    )


def _mark_kin_uaids_controlling_torsions(
    uaid_for_torsion, torsion_direction, i, iconn_at, ordered_torsions, preds
):
    for j, tor in enumerate(ordered_torsions):
        at2 = tor[1][0]
        at3 = tor[2][0]
        if at2 == -1 and at3 == -1:
            at1 = tor[0][0]
            assert at1 != -1
            if at1 == iconn_at:
                uaid_for_torsion[i, j] = tor[1]
                torsion_direction[i, j] = -1
            else:
                uaid_for_torsion[i, j] = tor[2]
                torsion_direction[i, j] = 1
        elif at2 == -1 or at3 == -1:
            in_res_at = at2 if at2 != -1 else at3
            if in_res_at == iconn_at:
                uaid_for_torsion[i, j] = tor[1]
                torsion_direction[i, j] = -1
            else:
                uaid_for_torsion[i, j] = tor[2]
                torsion_direction[i, j] = 1
        else:
            assert preds[at2] == at3 or preds[at3] == at2
            if preds[at3] == at2:
                uaid_for_torsion[i, j] = tor[2]
                torsion_direction[i, j] = 1
            else:
                uaid_for_torsion[i, j] = tor[1]
                torsion_direction[i, j] = -1


def _connected_components_uf(edges, n_atoms):
    """Return ``(n_components, component_root_per_atom)`` via union-find."""
    parent = list(range(n_atoms))
    for u, v in edges:
        ru = u
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]
        rv = v
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]
        if ru != rv:
            parent[ru] = rv
    roots = [0] * n_atoms
    n_comp = 0
    for i in range(n_atoms):
        r = i
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
        roots[i] = r
        if r == i:
            n_comp += 1
    return n_comp, roots


def _mst_adjacency(bonds, tor_bonds, n_atoms):
    """Build MST adjacency matching ``scipy.sparse.csgraph.minimum_spanning_tree``."""
    edge_w: dict[tuple[int, int], float] = {}
    for u, v in bonds:
        key = (u, v)
        edge_w[key] = edge_w.get(key, 0.0) - 1.0
    for u, v in tor_bonds:
        key = (u, v)
        edge_w[key] = edge_w.get(key, 0.0) - 0.125

    csr_edges = sorted(edge_w.items(), key=lambda kv: (kv[1], kv[0][0], kv[0][1]))
    parent = list(range(n_atoms))
    out_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    in_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    needed = n_atoms - 1
    added = 0
    for (u, v), _ in csr_edges:
        ru = u
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]
        rv = v
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]
        if ru != rv:
            parent[ru] = rv
            out_adj[u].append(v)
            in_adj[v].append(u)
            added += 1
            if added == needed:
                break

    adj = []
    for u in range(n_atoms):
        out_u = out_adj[u]
        in_u = in_adj[u]
        if len(out_u) > 1:
            out_u.sort()
        if len(in_u) > 1:
            in_u.sort()
        out_u.extend(in_u)
        adj.append(tuple(out_u))
    return tuple(adj)


def _bfs_from_mst(mst_adj, root, n_atoms):
    """Breadth-first traversal matching ``csgraph.breadth_first_order(directed=False)``."""
    preds = [-9999] * n_atoms
    visited = bytearray(n_atoms)
    visited[root] = 1
    order = [root]
    head = 0
    while head < len(order):
        u = order[head]
        head += 1
        for v in mst_adj[u]:
            if not visited[v]:
                visited[v] = 1
                preds[v] = u
                order.append(v)
    return (
        numpy.asarray(order, dtype=numpy.int32),
        numpy.asarray(preds, dtype=numpy.int32),
    )


@attr.s(auto_attribs=True)
class ResidueKinforestData:
    """Per-block-type kinforest data rooted at the default jump connection atom."""

    jump_atom: int
    preds: numpy.ndarray
    bfto_2_orig: numpy.ndarray
    dof_type: numpy.ndarray


def _tree_bond_indices(bt):
    """Return the block type's bonds plus one tree-only edge per unbonded fragment."""
    bonds = numpy.asarray(bt.bond_indices, dtype=numpy.int64).reshape(-1, 2)
    bond_pairs = bonds.tolist()
    n_fragments, fragment = _connected_components_uf(bond_pairs, bt.n_atoms)
    if n_fragments == 1:
        return bonds
    joins = []
    for i in range(bt.n_atoms):
        parent_icoor = bt.icoors_ancestors[bt.at_to_icoor_ind[i], 0]
        parent = bt.atom_to_idx.get(bt.icoors[parent_icoor].name)
        if parent is not None and fragment[parent] != fragment[i]:
            joins += [(i, parent), (parent, i)]
    if not joins or _connected_components_uf(bond_pairs + joins, bt.n_atoms)[0] != 1:
        raise ValueError(
            f"{bt.name}: its atoms form {n_fragments} unbonded fragments and its "
            "icoors do not place each one from another, so no kinematic tree "
            "reaches them all"
        )
    return numpy.concatenate([bonds, numpy.array(joins, dtype=numpy.int64)])


def _block_group_kinforest_data(block_types, links, anchor: int = 0):
    """Build a spanning tree over a group of blocks joined by inter-block bonds."""
    offsets = numpy.cumsum([0] + [bt.n_atoms for bt in block_types])
    n_atoms = int(offsets[-1])

    all_bonds, tor_bonds = [], []
    for i, bt in enumerate(block_types):
        off = int(offsets[i])
        all_bonds.extend((u + off, v + off) for u, v in _tree_bond_indices(bt).tolist())
        tor_bonds.extend(
            (int(uaids[1][0]) + off, int(uaids[2][0]) + off)
            for uaids in bt.torsion_to_uaids.values()
            if uaids[1][0] >= 0 and uaids[2][0] >= 0
        )

    for parent, parent_conn, child, child_conn in links:
        a = int(offsets[parent]) + int(
            block_types[parent].ordered_connection_atoms[parent_conn]
        )
        b = int(offsets[child]) + int(
            block_types[child].ordered_connection_atoms[child_conn]
        )
        all_bonds.extend([(a, b), (b, a)])
        tor_bonds.extend([(a, b), (b, a)])

    mst_adj = _mst_adjacency(all_bonds, tor_bonds, n_atoms)
    jump_atom = int(offsets[anchor]) + (
        block_types[anchor].default_jump_connection_atom_index
    )
    bfto_2_orig, preds = _bfs_from_mst(mst_adj, jump_atom, n_atoms)
    dof_type = numpy.full((n_atoms,), _BOND, dtype=numpy.int64)
    dof_type[jump_atom] = _JUMP
    return (
        ResidueKinforestData(
            jump_atom=jump_atom,
            preds=preds,
            bfto_2_orig=bfto_2_orig,
            dof_type=dof_type,
        ),
        offsets.astype(numpy.int64),
    )


def _block_type_mst_adjacency(bt):
    mst_adj = getattr(bt, "_bond_graph_mst", None)
    if isinstance(mst_adj, tuple) and len(mst_adj) == bt.n_atoms:
        return mst_adj
    tree_bonds = _tree_bond_indices(bt).tolist()
    tor_atoms = [
        (int(uaids[1][0]), int(uaids[2][0]))
        for uaids in bt.torsion_to_uaids.values()
        if uaids[1][0] >= 0 and uaids[2][0] >= 0
    ]
    mst_adj = _mst_adjacency(tree_bonds, tor_atoms, bt.n_atoms)
    setattr(bt, "_bond_graph_mst", mst_adj)
    return mst_adj


def _annotate_block_type_with_residue_kinforest_data(bt):
    """Annotate a block type with its default jump-rooted spanning tree."""
    if hasattr(bt, "residue_kinforest_data"):
        return

    mst_adj = _block_type_mst_adjacency(bt)
    jump_atom = bt.default_jump_connection_atom_index
    bfto_2_orig, preds = _bfs_from_mst(mst_adj, jump_atom, bt.n_atoms)
    dof_type = numpy.full((bt.n_atoms,), _BOND, dtype=numpy.int64)
    dof_type[jump_atom] = _JUMP

    setattr(
        bt,
        "residue_kinforest_data",
        ResidueKinforestData(
            jump_atom=jump_atom,
            preds=preds,
            bfto_2_orig=bfto_2_orig,
            dof_type=dof_type,
        ),
    )


def _annotate_block_type_with_gen_scan_path_segs(bt):
    if hasattr(bt, "gen_seg_scan_path_segs"):
        return
    n_conn = len(bt.connections)
    n_atoms = bt.n_atoms
    conn_atoms = [int(a) for a in bt.ordered_connection_atoms]
    jump_atom = int(bt.default_jump_connection_atom_index)

    n_input_types = n_conn + 2
    n_output_types = n_conn + 2

    _annotate_block_type_with_residue_kinforest_data(bt)
    mst_adj = _block_type_mst_adjacency(bt)

    is_conn_atom = [False] * n_atoms
    for ka in conn_atoms:
        is_conn_atom[ka] = True

    parents = numpy.full((n_input_types, n_atoms), -1, dtype=numpy.int32)
    input_conn_atom = numpy.empty((n_input_types,), dtype=numpy.int32)
    dof_type = numpy.full((n_input_types, n_atoms), _BOND, dtype=numpy.int32)
    uaid_for_torsion = numpy.full(
        (n_input_types, bt.n_torsions, 3), -1, dtype=numpy.int32
    )
    torsion_direction = numpy.full((n_input_types, bt.n_torsions), 1, dtype=numpy.int32)
    ordered_torsions = bt.ordered_torsions.tolist() if bt.n_torsions else ()

    # Input type n_conn (jump) and n_conn + 1 (root jump) share identical root
    # atom, tree, torsion orientation, and scan-path segments; compute once and copy.
    records = []
    max_n_gens = 0
    max_n_segs = 0
    max_n_nodes = 0

    for i in range(n_conn + 1):
        i_conn_atom = conn_atoms[i] if i < n_conn else jump_atom
        input_conn_atom[i] = i_conn_atom
        if i < n_conn:
            bfto_2_orig, preds = _bfs_from_mst(mst_adj, i_conn_atom, n_atoms)
        else:
            bfto_2_orig = bt.residue_kinforest_data.bfto_2_orig
            preds = bt.residue_kinforest_data.preds
            dof_type[i, i_conn_atom] = _JUMP
        parents[i] = preds

        preds_list = preds.tolist()
        bfto_list = bfto_2_orig.tolist()
        rev_bfto = bfto_list[::-1]

        if ordered_torsions:
            _mark_kin_uaids_controlling_torsions(
                uaid_for_torsion,
                torsion_direction,
                i,
                i_conn_atom,
                ordered_torsions,
                preds_list,
            )

        atom_kids: list[list[int]] = [[] for _ in range(n_atoms)]
        for k, pk in enumerate(preds_list):
            if pk < 0:
                assert (
                    k == i_conn_atom
                ), f"bad predecesor for atom {k} in {bt.name}, {pk}"
                continue
            atom_kids[pk].append(k)

        for j in range(n_output_types):
            if i == j and i < n_conn:
                continue
            rec = _build_in_out_scan_segments(
                i,
                i_conn_atom,
                j,
                n_atoms,
                conn_atoms,
                jump_atom,
                n_conn,
                preds_list,
                bfto_list,
                rev_bfto,
                atom_kids,
                is_conn_atom,
            )
            if rec[0] > max_n_gens:
                max_n_gens = rec[0]
            if rec[1] > max_n_segs:
                max_n_segs = rec[1]
            if rec[2] > max_n_nodes:
                max_n_nodes = rec[2]
            records.append((i, j, rec))

    # Mirror jump input (n_conn) to root-jump input (n_conn + 1).
    parents[n_conn + 1] = parents[n_conn]
    dof_type[n_conn + 1] = dof_type[n_conn]
    input_conn_atom[n_conn + 1] = input_conn_atom[n_conn]
    uaid_for_torsion[n_conn + 1] = uaid_for_torsion[n_conn]
    torsion_direction[n_conn + 1] = torsion_direction[n_conn]

    io = (n_input_types, n_output_types)
    gen_seg = (n_input_types, n_output_types, max_n_gens, max_n_segs)
    n_gens_arr = numpy.zeros(io, dtype=numpy.int32)
    n_nodes_arr = numpy.zeros((*io, max_n_gens), dtype=numpy.int32)
    nodes_arr = numpy.full((*io, max_n_gens, max_n_nodes), -1, dtype=numpy.int32)
    n_segs_arr = numpy.zeros((*io, max_n_gens), dtype=numpy.int32)
    out_conn_arr = numpy.full((*io, n_conn, 2), -1, dtype=numpy.int32)
    starts_arr = numpy.full(gen_seg, -1, dtype=numpy.int32)
    real_arr = numpy.zeros(gen_seg, dtype=bool)
    inter_arr = numpy.zeros(gen_seg, dtype=bool)
    lengths_arr = numpy.zeros(gen_seg, dtype=numpy.int32)

    segs = BTGenerationalSegScanPathSegs(
        jump_atom=jump_atom,
        parents=parents,
        dof_type=dof_type,
        input_conn_atom=input_conn_atom,
        n_gens=n_gens_arr,
        n_nodes_for_gen=n_nodes_arr,
        nodes_for_gen=nodes_arr,
        n_scan_path_segs=n_segs_arr,
        scan_path_seg_that_builds_output_conn=out_conn_arr,
        scan_path_seg_starts=starts_arr,
        scan_path_seg_is_real=real_arr,
        scan_path_seg_is_inter_block=inter_arr,
        scan_path_seg_lengths=lengths_arr,
        uaid_for_torsion_by_inconn=uaid_for_torsion,
        torsion_direction=torsion_direction,
    )

    for i, j, rec in records:
        (
            ij_n_gens,
            _,
            _,
            gen_out,
            seg_out,
            starts_by_gen,
            lengths_by_gen,
            inter_by_gen,
            flat_nodes_by_gen,
        ) = rec
        n_gens_arr[i, j] = ij_n_gens
        if n_conn:
            out_conn_arr[i, j, :, 0] = gen_out
            out_conn_arr[i, j, :, 1] = seg_out
        for k in range(ij_n_gens):
            sk = starts_by_gen[k]
            ns = len(sk)
            fk = flat_nodes_by_gen[k]
            n_segs_arr[i, j, k] = ns
            n_nodes_arr[i, j, k] = len(fk)
            real_arr[i, j, k, :ns] = True
            starts_arr[i, j, k, :ns] = sk
            inter_arr[i, j, k, :ns] = inter_by_gen[k]
            lengths_arr[i, j, k, :ns] = lengths_by_gen[k]
            nodes_arr[i, j, k, : len(fk)] = fk

    # Copy all per-generation slices from jump input (n_conn) to root-jump (n_conn + 1).
    n_gens_arr[n_conn + 1] = n_gens_arr[n_conn]
    n_nodes_arr[n_conn + 1] = n_nodes_arr[n_conn]
    nodes_arr[n_conn + 1] = nodes_arr[n_conn]
    n_segs_arr[n_conn + 1] = n_segs_arr[n_conn]
    out_conn_arr[n_conn + 1] = out_conn_arr[n_conn]
    starts_arr[n_conn + 1] = starts_arr[n_conn]
    real_arr[n_conn + 1] = real_arr[n_conn]
    inter_arr[n_conn + 1] = inter_arr[n_conn]
    lengths_arr[n_conn + 1] = lengths_arr[n_conn]

    setattr(bt, "gen_seg_scan_path_segs", segs)


def empty_packed_kinematic_stencils(
    n_bt: int,
    max_n_input_types: int,
    max_n_output_types: int,
    max_n_atoms: int,
    max_n_conn: int,
    max_n_gens: int,
    max_n_scan_path_segs_per_gen: int,
    max_n_nodes_per_gen: int,
    max_n_torsions: int,
):
    return dict(
        jump_atom=numpy.full((n_bt,), -1, dtype=numpy.int32),
        **_empty_kinematic_stencil_arrays(
            (n_bt,),
            max_n_input_types,
            max_n_output_types,
            max_n_atoms,
            max_n_conn,
            max_n_gens,
            max_n_scan_path_segs_per_gen,
            max_n_nodes_per_gen,
            max_n_torsions,
            int_dtype=numpy.int32,
        ),
    )


def prepare_packed_kinematic_stencils(
    block_types, *, max_n_atoms, max_n_conn, max_n_torsions
):
    """Pack all residue scan metadata into native int32/bool host arrays."""
    block_types = tuple(block_types)
    for bt in block_types:
        _annotate_block_type_with_gen_scan_path_segs(bt)
    data = [bt.gen_seg_scan_path_segs for bt in block_types]

    max_in = max((v.n_gens.shape[0] for v in data), default=0)
    max_out = max((v.n_gens.shape[1] for v in data), default=0)
    max_gens = max((v.n_nodes_for_gen.shape[2] for v in data), default=0)
    max_segs = max((v.scan_path_seg_starts.shape[3] for v in data), default=0)
    max_nodes = max((v.nodes_for_gen.shape[3] for v in data), default=0)

    packed = empty_packed_kinematic_stencils(
        len(data),
        max_in,
        max_out,
        max_n_atoms,
        max_n_conn,
        max_gens,
        max_segs,
        max_nodes,
        max_n_torsions,
    )
    p_jump = packed["jump_atom"]
    p_parents = packed["parents"]
    p_dof = packed["dof_type"]
    p_in_atom = packed["input_conn_atom"]
    p_n_gens = packed["n_gens"]
    p_n_nodes = packed["n_nodes_for_gen"]
    p_nodes = packed["nodes_for_gen"]
    p_n_segs = packed["n_scan_path_segs"]
    p_out_conn = packed["scan_path_seg_that_builds_output_conn"]
    p_starts = packed["scan_path_seg_starts"]
    p_real = packed["scan_path_seg_is_real"]
    p_inter = packed["scan_path_seg_is_inter_block"]
    p_lengths = packed["scan_path_seg_lengths"]
    p_uaid = packed["uaid_for_torsion_by_inconn"]
    p_tdir = packed["torsion_direction"]

    for i, v in enumerate(data):
        ni, no, ng, ns = v.scan_path_seg_starts.shape
        na = v.parents.shape[1]
        nc = v.scan_path_seg_that_builds_output_conn.shape[2]
        nn = v.nodes_for_gen.shape[3]
        nt = v.uaid_for_torsion_by_inconn.shape[1]

        p_jump[i] = v.jump_atom
        p_parents[i, :ni, :na] = v.parents
        p_dof[i, :ni, :na] = v.dof_type
        p_in_atom[i, :ni] = v.input_conn_atom
        p_n_gens[i, :ni, :no] = v.n_gens
        p_n_nodes[i, :ni, :no, :ng] = v.n_nodes_for_gen
        p_nodes[i, :ni, :no, :ng, :nn] = v.nodes_for_gen
        p_n_segs[i, :ni, :no, :ng] = v.n_scan_path_segs
        p_out_conn[i, :ni, :no, :nc] = v.scan_path_seg_that_builds_output_conn
        p_starts[i, :ni, :no, :ng, :ns] = v.scan_path_seg_starts
        p_real[i, :ni, :no, :ng, :ns] = v.scan_path_seg_is_real
        p_inter[i, :ni, :no, :ng, :ns] = v.scan_path_seg_is_inter_block
        p_lengths[i, :ni, :no, :ng, :ns] = v.scan_path_seg_lengths
        p_uaid[i, :ni, :nt] = v.uaid_for_torsion_by_inconn
        p_tdir[i, :ni, :nt] = v.torsion_direction

    return packed
