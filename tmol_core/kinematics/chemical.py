"""Shared chemical spanning trees and generational kinematic stencils."""

import attr
import numpy as np

from . import NodeType

_BOND = int(NodeType.bond)
_JUMP = int(NodeType.jump)


def _scan_arrays(io, n_conn, max_n_gens, max_segs, max_nodes):
    gen = io + (max_n_gens,)
    gs = gen + (max_segs,)
    i32 = np.int32
    return {
        "n_gens": np.zeros(io, i32),
        "n_nodes_for_gen": np.zeros(gen, i32),
        "nodes_for_gen": np.full(gen + (max_nodes,), -1, i32),
        "n_scan_path_segs": np.zeros(gen, i32),
        "scan_path_seg_that_builds_output_conn": np.full(io + (n_conn, 2), -1, i32),
        "scan_path_seg_starts": np.full(gs, -1, i32),
        "scan_path_seg_is_real": np.zeros(gs, bool),
        "scan_path_seg_is_inter_block": np.zeros(gs, bool),
        "scan_path_seg_lengths": np.zeros(gs, i32),
    }


def _empty_kinematic_stencil_arrays(lead, ni, no, na, nc, ng, ns, nn, nt):
    inputs = lead + (ni,)
    atoms, torsions, i32 = inputs + (na,), inputs + (nt,), np.int32
    return {
        "parents": np.full(atoms, -1, i32),
        "dof_type": np.full(atoms, -1, i32),
        "input_conn_atom": np.full(inputs, -1, i32),
        **_scan_arrays(inputs + (no,), nc, ng, ns, nn),
        "uaid_for_torsion_by_inconn": np.full(torsions + (3,), -1, i32),
        "torsion_direction": np.full(torsions, 1, i32),
    }


@attr.define
class BTGenerationalSegScanPathSegs:
    jump_atom: int
    parents: np.ndarray
    dof_type: np.ndarray
    input_conn_atom: np.ndarray
    n_gens: np.ndarray
    n_nodes_for_gen: np.ndarray
    nodes_for_gen: np.ndarray
    n_scan_path_segs: np.ndarray
    scan_path_seg_that_builds_output_conn: np.ndarray
    scan_path_seg_starts: np.ndarray
    scan_path_seg_is_real: np.ndarray
    scan_path_seg_is_inter_block: np.ndarray
    scan_path_seg_lengths: np.ndarray
    uaid_for_torsion_by_inconn: np.ndarray
    torsion_direction: np.ndarray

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
            -1,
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
            ),
        )


_STENCIL_ARRAY_FIELDS = tuple(
    f.name for f in attr.fields(BTGenerationalSegScanPathSegs) if f.name != "jump_atom"
)


def _compute_generation_depth(tree, is_conn, state, j_atom, not_leaf):
    """Leaf-to-root generation-depth DP prioritizing exit scan-path segments."""
    _, _, rev_bfto, kids_of = tree
    is_prim, is_exit, first_desc, rooted = state
    gen_depth = [1] * len(kids_of)
    for k in rev_bfto:
        if not (kids := kids_of[k]):
            continue
        if (is_prim[k] and k == j_atom) or (not is_prim[k] and not_leaf and is_conn[k]):
            gen_depth[k] = max(gen_depth[c] for c in kids) + 1
            continue
        if not is_prim[k]:
            kid = next((c for c in kids if is_exit[c]), None) if not_leaf else None
            if kid is not None:
                first_desc[k], is_exit[k] = kid, True
                assert rooted[kid] >= 0
                rooted[k], rooted[kid] = rooted[kid], -1
            else:
                first_desc[k] = max(kids, key=gen_depth.__getitem__)
        fd = first_desc[k]
        gen_depth[k] = max(gen_depth[kid] + (kid != fd) for kid in kids)
    return gen_depth


def _pack_generation_segments(segs_by_gen, is_conn, not_leaf, rooted, out_conn):
    """Flatten per-generation scan-path segments and record output-conn owners."""
    max_segs = max_nodes = 0
    generations = []
    for k, segs in enumerate(segs_by_gen):
        max_segs = max(max_segs, len(segs))
        starts, lengths, is_inter, flat = [], [], [], []
        offset, first_idx = 0, int(k != 0)
        for l_idx, path in enumerate(segs):
            starts.append(offset)
            lengths.append(len(path))
            offset += len(path)
            flat.extend(path)
            is_inter.append((is_conn[path[-1]] and not_leaf) or (k == 0 and l_idx == 0))
            if (conn := rooted[path[first_idx]]) != -1:
                out_conn[conn] = (k, l_idx)
        max_nodes = max(max_nodes, offset)
        generations.append((starts, lengths, is_inter, flat))
    return len(generations), max_segs, max_nodes, out_conn, generations


def _build_in_out_scan_segments(i, i_atom, j, tree, topo):
    """Build generational scan-path segments for one ``(in_type, out_type)`` pair."""
    preds, bfto_list, _, _ = tree
    conn_atoms, jump_atom, is_conn = topo
    n_atoms, n_conn = len(preds), len(conn_atoms)
    not_leaf = j != n_conn + 1
    rooted, is_prim, first_desc = [-1] * n_atoms, [False] * n_atoms, [-9999] * n_atoms
    out_conn = [(-1, -1)] * n_conn
    j_atom, primary_seg, is_exit = -1, None, [False] * n_atoms

    if not_leaf:
        j_atom = conn_atoms[j] if j < n_conn else jump_atom
        is_prim[i_atom] = True
        primary_seg, focused = [j_atom], j_atom
        while focused != i_atom:
            is_prim[focused] = True
            pred = preds[focused]
            first_desc[pred], focused = focused, pred
            primary_seg.append(focused)
        primary_seg.reverse()
        is_exit = is_prim.copy()
        for k, ka in enumerate(conn_atoms):
            if k != i and k != j:
                is_exit[ka], rooted[ka] = True, k
        if j < n_conn:
            out_conn[j] = (0, 0)

    state = (is_prim, is_exit, first_desc, rooted)
    gen_depth = _compute_generation_depth(tree, is_conn, state, j_atom, not_leaf)
    segs_by_gen: list[list[list[int]]] = [[] for _ in range(gen_depth[i_atom])]
    gen_to_build = [-1] * n_atoms
    if primary_seg:
        segs_by_gen[0].append(primary_seg)
        for atom in primary_seg:
            gen_to_build[atom] = 0

    for k in bfto_list:
        if gen_to_build[k] >= 0:
            continue
        assert k != i_atom or not not_leaf
        p = preds[k]
        path, gen_val = ([p], gen_to_build[p] + 1) if k != i_atom else ([], 0)
        focused = k
        while focused >= 0:
            gen_to_build[focused] = gen_val
            path.append(focused)
            focused = first_desc[focused]
        segs = segs_by_gen[gen_val]
        segs.insert(0, path) if (segs and is_exit[k]) else segs.append(path)

    return _pack_generation_segments(segs_by_gen, is_conn, not_leaf, rooted, out_conn)


def _mark_kin_uaids_controlling_torsions(uaid_row, dir_row, iconn_at, torsions, preds):
    for j, tor in enumerate(torsions):
        a1, a2, a3 = tor[0][0], tor[1][0], tor[2][0]
        if a2 == -1 or a3 == -1:
            ref = a1 if a2 == -1 and a3 == -1 else (a2 if a2 != -1 else a3)
            assert ref != -1
            rev = ref == iconn_at
        else:
            assert preds[a2] == a3 or preds[a3] == a2
            rev = preds[a3] != a2
        uaid_row[j] = tor[1 if rev else 2]
        dir_row[j] = -1 if rev else 1


def _union_forest(edges, n_atoms, outgoing=None, incoming=None):
    """Union edges in order, optionally recording the directed spanning forest."""
    parent, remaining = list(range(n_atoms)), n_atoms - 1

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv
            if outgoing is not None:
                outgoing[u].append(v)
                incoming[v].append(u)
                remaining -= 1
                if not remaining:
                    break
    return parent, find


def _connected_components_uf(edges, n_atoms):
    """Return ``(n_components, component_root_per_atom)`` via union-find."""
    _, find = _union_forest(edges, n_atoms)
    roots = [find(i) for i in range(n_atoms)]
    return sum(r == i for i, r in enumerate(roots)), roots


def _mst_adjacency(bonds, tor_bonds, n_atoms):
    """Build MST adjacency matching ``scipy.sparse.csgraph.minimum_spanning_tree``."""
    edge_w: dict[tuple[int, int], float] = {}
    for edges, weight in ((bonds, 1.0), (tor_bonds, 0.125)):
        for u, v in edges:
            edge_w[(u, v)] = edge_w.get((u, v), 0.0) - weight
    # A stable weight sort preserves CSR row/column order for ties.
    csr_edges = sorted(sorted(edge_w), key=edge_w.__getitem__)
    out_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    in_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    _union_forest(csr_edges, n_atoms, out_adj, in_adj)
    return tuple(tuple(sorted(o) + sorted(i)) for o, i in zip(out_adj, in_adj))


def _bfs_from_mst(mst_adj, root, n_atoms):
    """Breadth-first traversal matching ``csgraph.breadth_first_order(directed=False)``."""
    preds, visited, order = [-9999] * n_atoms, bytearray(n_atoms), [root]
    visited[root] = 1
    for u in order:  # The list iterator also visits newly appended nodes.
        for v in mst_adj[u]:
            if not visited[v]:
                visited[v], preds[v] = 1, u
                order.append(v)
    return np.asarray(order, dtype=np.int32), np.asarray(preds, dtype=np.int32)


@attr.s(auto_attribs=True)
class ResidueKinforestData:
    """Per-block-type kinforest data rooted at the default jump connection atom."""

    jump_atom: int
    preds: np.ndarray
    bfto_2_orig: np.ndarray
    dof_type: np.ndarray


def _kinforest_from_mst(mst_adj, jump_atom, n_atoms):
    bfto_2_orig, preds = _bfs_from_mst(mst_adj, jump_atom, n_atoms)
    dof_type = np.full((n_atoms,), _BOND, dtype=np.int64)
    dof_type[jump_atom] = _JUMP
    return ResidueKinforestData(jump_atom, preds, bfto_2_orig, dof_type)


def _torsion_bonds(bt, off=0):
    return [
        (int(u[1][0]) + off, int(u[2][0]) + off)
        for u in bt.torsion_to_uaids.values()
        if u[1][0] >= 0 and u[2][0] >= 0
    ]


def _tree_bond_indices(bt):
    """Return the block type's bonds plus one tree-only edge per unbonded fragment."""
    bonds = np.asarray(bt.bond_indices, dtype=np.int64).reshape(-1, 2).tolist()
    n_fragments, fragment = _connected_components_uf(bonds, bt.n_atoms)
    if n_fragments == 1:
        return bonds
    joins = []
    for i in range(bt.n_atoms):
        parent = bt.atom_to_idx.get(
            bt.icoors[bt.icoors_ancestors[bt.at_to_icoor_ind[i], 0]].name
        )
        if parent is not None and fragment[parent] != fragment[i]:
            joins += [(i, parent), (parent, i)]
    if not joins or _connected_components_uf(bonds + joins, bt.n_atoms)[0] != 1:
        raise ValueError(
            f"{bt.name}: its atoms form {n_fragments} unbonded fragments and its "
            "icoors do not place each one from another, so no kinematic tree "
            "reaches them all"
        )
    return bonds + joins


def _block_group_kinforest_data(block_types, links, anchor: int = 0):
    """Build a spanning tree over a group of blocks joined by inter-block bonds."""
    offsets = np.cumsum([0, *(bt.n_atoms for bt in block_types)], dtype=np.int64)
    n_atoms = int(offsets[-1])
    all_bonds, tor_bonds = [], []
    for i, bt in enumerate(block_types):
        off = int(offsets[i])
        all_bonds.extend((u + off, v + off) for u, v in _tree_bond_indices(bt))
        tor_bonds.extend(_torsion_bonds(bt, off))
    for p, pc, c, cc in links:
        a = int(offsets[p]) + int(block_types[p].ordered_connection_atoms[pc])
        b = int(offsets[c]) + int(block_types[c].ordered_connection_atoms[cc])
        for lst in (all_bonds, tor_bonds):
            lst.extend(((a, b), (b, a)))
    mst_adj = _mst_adjacency(all_bonds, tor_bonds, n_atoms)
    jump = int(offsets[anchor]) + block_types[anchor].default_jump_connection_atom_index
    return _kinforest_from_mst(mst_adj, jump, n_atoms), offsets


def _block_type_mst_adjacency(bt):
    mst_adj = getattr(bt, "_bond_graph_mst", None)
    if not (isinstance(mst_adj, tuple) and len(mst_adj) == bt.n_atoms):
        mst_adj = _mst_adjacency(_tree_bond_indices(bt), _torsion_bonds(bt), bt.n_atoms)
        bt._bond_graph_mst = mst_adj
    return mst_adj


def _annotate_block_type_with_residue_kinforest_data(bt):
    """Annotate a block type with its default jump-rooted spanning tree."""
    if not hasattr(bt, "residue_kinforest_data"):
        bt.residue_kinforest_data = _kinforest_from_mst(
            _block_type_mst_adjacency(bt),
            bt.default_jump_connection_atom_index,
            bt.n_atoms,
        )


def _annotate_block_type_with_gen_scan_path_segs(bt):
    if hasattr(bt, "gen_seg_scan_path_segs"):
        return
    n_conn, n_atoms, i32 = len(bt.connections), bt.n_atoms, np.int32
    conn_atoms = [int(a) for a in bt.ordered_connection_atoms]
    jump_atom, n_io = int(bt.default_jump_connection_atom_index), n_conn + 2
    _annotate_block_type_with_residue_kinforest_data(bt)
    mst_adj = _block_type_mst_adjacency(bt)
    is_conn = [False] * n_atoms
    for ka in conn_atoms:
        is_conn[ka] = True
    topo = (conn_atoms, jump_atom, is_conn)

    parents = np.full((n_io, n_atoms), -1, i32)
    input_conn_atom = np.empty((n_io,), i32)
    dof_type = np.full((n_io, n_atoms), _BOND, i32)
    uaid_for_torsion = np.full((n_io, bt.n_torsions, 3), -1, i32)
    torsion_direction = np.full((n_io, bt.n_torsions), 1, i32)
    ordered_torsions = bt.ordered_torsions.tolist() if bt.n_torsions else ()

    # Input type n_conn (jump) and n_conn + 1 (root jump) share identical tree and segments.
    records, mx = [], (0, 0, 0)
    for i in range(n_conn + 1):
        i_atom = conn_atoms[i] if i < n_conn else jump_atom
        input_conn_atom[i] = i_atom
        if i < n_conn:
            bfto, preds = _bfs_from_mst(mst_adj, i_atom, n_atoms)
        else:
            rkd = bt.residue_kinforest_data
            bfto, preds = rkd.bfto_2_orig, rkd.preds
            dof_type[i, i_atom] = _JUMP
        parents[i] = preds
        preds_list, bfto_list = preds.tolist(), bfto.tolist()
        if ordered_torsions:
            _mark_kin_uaids_controlling_torsions(
                uaid_for_torsion[i],
                torsion_direction[i],
                i_atom,
                ordered_torsions,
                preds_list,
            )
        atom_kids: list[list[int]] = [[] for _ in range(n_atoms)]
        for k, pk in enumerate(preds_list):
            if pk < 0:
                assert k == i_atom, f"bad predecesor for atom {k} in {bt.name}, {pk}"
            else:
                atom_kids[pk].append(k)
        tree = (preds_list, bfto_list, bfto_list[::-1], atom_kids)
        for j in range(n_io):
            if i == j and i < n_conn:
                continue
            rec = _build_in_out_scan_segments(i, i_atom, j, tree, topo)
            mx = tuple(map(max, mx, rec[:3]))
            records.append((i, j, rec))

    segs = BTGenerationalSegScanPathSegs(
        jump_atom,
        parents,
        dof_type,
        input_conn_atom,
        **_scan_arrays((n_io, n_io), n_conn, *mx),
        uaid_for_torsion_by_inconn=uaid_for_torsion,
        torsion_direction=torsion_direction,
    )
    for i, j, (ij_gens, _, _, out_conn, generations) in records:
        segs.n_gens[i, j] = ij_gens
        if n_conn:
            segs.scan_path_seg_that_builds_output_conn[i, j] = out_conn
        for k, (sk, lengths, inter, fk) in enumerate(generations):
            ns, nf = len(sk), len(fk)
            segs.n_scan_path_segs[i, j, k], segs.n_nodes_for_gen[i, j, k] = ns, nf
            segs.scan_path_seg_is_real[i, j, k, :ns] = True
            segs.scan_path_seg_starts[i, j, k, :ns] = sk
            segs.scan_path_seg_is_inter_block[i, j, k, :ns] = inter
            segs.scan_path_seg_lengths[i, j, k, :ns] = lengths
            segs.nodes_for_gen[i, j, k, :nf] = fk

    # All stencil arrays have input type as their first axis.
    for field in _STENCIL_ARRAY_FIELDS:
        arr = getattr(segs, field)
        arr[n_conn + 1] = arr[n_conn]
    bt.gen_seg_scan_path_segs = segs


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
    return {
        "jump_atom": np.full((n_bt,), -1, np.int32),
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
        ),
    }


def prepare_packed_kinematic_stencils(
    block_types, *, max_n_atoms, max_n_conn, max_n_torsions
):
    """Pack all residue scan metadata into native int32/bool host arrays."""
    data = []
    for bt in block_types:
        _annotate_block_type_with_gen_scan_path_segs(bt)
        data.append(bt.gen_seg_scan_path_segs)
    specs = (
        ("n_gens", 0),
        ("n_gens", 1),
        ("n_nodes_for_gen", 2),
        ("scan_path_seg_starts", 3),
        ("nodes_for_gen", 3),
    )
    dims = [max((getattr(v, a).shape[ax] for v in data), default=0) for a, ax in specs]
    packed = empty_packed_kinematic_stencils(
        len(data), *dims[:2], max_n_atoms, max_n_conn, *dims[2:], max_n_torsions
    )
    field_dims = tuple(
        zip(
            _STENCIL_ARRAY_FIELDS,
            "ia ia i io iog iogn iog ioc iogs iogs iogs iogs it it".split(),
            strict=True,
        )
    )
    for i, v in enumerate(data):
        ni, no, ng, ns = v.scan_path_seg_starts.shape
        dims = {
            "i": slice(ni),
            "o": slice(no),
            "g": slice(ng),
            "s": slice(ns),
            "a": slice(v.parents.shape[1]),
            "c": slice(v.scan_path_seg_that_builds_output_conn.shape[2]),
            "n": slice(v.nodes_for_gen.shape[3]),
            "t": slice(v.uaid_for_torsion_by_inconn.shape[1]),
        }
        packed["jump_atom"][i] = v.jump_atom
        for name, keys in field_dims:
            packed[name][(i, *(dims[k] for k in keys))] = getattr(v, name)
    return packed
