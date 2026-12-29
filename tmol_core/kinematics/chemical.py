"""Shared chemical spanning trees and generational kinematic stencils.

Inputs are refined structural residue types. Native execution frontends own
device conversion; chemistry, torsion priorities, fragment joining, scan paths
and padding conventions are prepared once here.
"""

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
        "n_gens": np.zeros(io, dtype=i32),
        "n_nodes_for_gen": np.zeros(gen, dtype=i32),
        "nodes_for_gen": np.full(gen + (max_nodes,), -1, dtype=i32),
        "n_scan_path_segs": np.zeros(gen, dtype=i32),
        "scan_path_seg_that_builds_output_conn": np.full(
            io + (n_conn, 2), -1, dtype=i32
        ),
        "scan_path_seg_starts": np.full(gs, -1, dtype=i32),
        "scan_path_seg_is_real": np.zeros(gs, dtype=bool),
        "scan_path_seg_is_inter_block": np.zeros(gs, dtype=bool),
        "scan_path_seg_lengths": np.zeros(gs, dtype=i32),
    }


def _empty_kinematic_stencil_arrays(lead, ni, no, na, nc, ng, ns, nn, nt):
    inputs = lead + (ni,)
    atoms, torsions = inputs + (na,), inputs + (nt,)
    i32 = np.int32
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
            ),
        )


_STENCIL_ARRAY_FIELDS = tuple(
    f.name for f in attr.fields(BTGenerationalSegScanPathSegs) if f.name != "jump_atom"
)


def _compute_generation_depth(
    rev_bfto, kids_of, is_prim, j_atom, not_leaf, is_conn, is_exit, first_desc, rooted
):
    """Leaf-to-root generation-depth DP prioritizing exit scan-path segments."""
    gen_depth = [1] * len(kids_of)
    for k in rev_bfto:
        kids = kids_of[k]
        if not kids:
            continue
        if (is_prim[k] and k == j_atom) or (not is_prim[k] and not_leaf and is_conn[k]):
            gen_depth[k] = gen_depth[max(kids, key=gen_depth.__getitem__)] + 1
            continue
        if not is_prim[k]:
            if not_leaf:
                for kid in kids:
                    if is_exit[kid]:
                        first_desc[k], is_exit[k] = kid, True
                        assert rooted[kid] >= 0
                        rooted[k], rooted[kid] = rooted[kid], -1
                        break
            if not is_exit[k]:
                first_desc[k] = max(kids, key=gen_depth.__getitem__)
        fd, depth = first_desc[k], 1
        for kid in kids:
            cand = gen_depth[kid] + (kid != fd)
            if cand > depth:
                depth = cand
        gen_depth[k] = depth
    return gen_depth


def _pack_generation_segments(segs_by_gen, is_conn, not_leaf, rooted, gen_out, seg_out):
    """Flatten per-generation scan-path segments and record output-conn owners."""
    max_segs = max_nodes = 0
    generations = []
    for k, segs in enumerate(segs_by_gen):
        n_segs = len(segs)
        if n_segs > max_segs:
            max_segs = n_segs
        starts, lengths, is_inter, flat = [], [], [], []
        offset, first_idx = 0, 0 if k == 0 else 1
        for l_idx, path in enumerate(segs):
            plen = len(path)
            starts.append(offset)
            lengths.append(plen)
            offset += plen
            flat.extend(path)
            is_inter.append((is_conn[path[-1]] and not_leaf) or (k == 0 and l_idx == 0))
            if (conn := rooted[path[first_idx]]) != -1:
                gen_out[conn], seg_out[conn] = k, l_idx
        if offset > max_nodes:
            max_nodes = offset
        generations.append((starts, lengths, is_inter, flat))
    return len(generations), max_segs, max_nodes, gen_out, seg_out, generations


def _build_in_out_scan_segments(i, i_atom, j, tree, topo):
    """Build generational scan-path segments for one ``(in_type, out_type)`` pair."""
    preds, bfto_list, rev_bfto, atom_kids = tree
    conn_atoms, jump_atom, is_conn = topo
    n_atoms, n_conn = len(preds), len(conn_atoms)
    not_leaf = j != n_conn + 1
    rooted = [-1] * n_atoms
    gen_out, seg_out = [-1] * n_conn, [-1] * n_conn
    is_prim, first_desc = [False] * n_atoms, [-9999] * n_atoms
    j_atom, primary_seg = -1, None

    if not_leaf:
        j_atom = conn_atoms[j] if j < n_conn else jump_atom
        is_prim[i_atom] = True
        primary_seg, focused = [], j_atom
        while focused != i_atom:
            is_prim[focused] = True
            primary_seg.append(focused)
            pred = preds[focused]
            first_desc[pred], focused = focused, pred
        primary_seg.append(i_atom)
        primary_seg.reverse()
        is_exit = is_prim.copy()
        for k in range(n_conn):
            if k != i and k != j:
                ka = conn_atoms[k]
                is_exit[ka], rooted[ka] = True, k
        if j < n_conn:
            gen_out[j] = seg_out[j] = 0
    else:
        is_exit = [False] * n_atoms

    gen_depth = _compute_generation_depth(
        rev_bfto,
        atom_kids,
        is_prim,
        j_atom,
        not_leaf,
        is_conn,
        is_exit,
        first_desc,
        rooted,
    )
    segs_by_gen: list[list[list[int]]] = [[] for _ in range(gen_depth[i_atom])]
    gen_to_build = [-1] * n_atoms
    if primary_seg is not None:
        segs_by_gen[0].append(primary_seg)
        for atom in primary_seg:
            gen_to_build[atom] = 0

    for k in bfto_list:
        if gen_to_build[k] >= 0:
            continue
        assert k != i_atom or not not_leaf
        if k != i_atom:
            p = preds[k]
            path, gen_val = [p], gen_to_build[p] + 1
        else:
            path, gen_val = [], 0
        focused = k
        while focused >= 0:
            gen_to_build[focused] = gen_val
            path.append(focused)
            focused = first_desc[focused]
        segs = segs_by_gen[gen_val]
        if segs and is_exit[k]:
            segs.insert(0, path)
        else:
            segs.append(path)

    return _pack_generation_segments(
        segs_by_gen, is_conn, not_leaf, rooted, gen_out, seg_out
    )


def _mark_kin_uaids_controlling_torsions(
    uaid_for_torsion, torsion_direction, i, iconn_at, ordered_torsions, preds
):
    for j, tor in enumerate(ordered_torsions):
        at2, at3 = tor[1][0], tor[2][0]
        if at2 == -1 and at3 == -1:
            assert tor[0][0] != -1
            reverse = tor[0][0] == iconn_at
        elif at2 == -1 or at3 == -1:
            reverse = (at2 if at2 != -1 else at3) == iconn_at
        else:
            assert preds[at2] == at3 or preds[at3] == at2
            reverse = preds[at3] != at2
        uaid_for_torsion[i, j] = tor[1 if reverse else 2]
        torsion_direction[i, j] = -1 if reverse else 1


def _union_forest(edges, n_atoms, outgoing=None, incoming=None):
    """Union edges in order, optionally recording the directed spanning forest."""
    parent, remaining = list(range(n_atoms)), n_atoms - 1
    for u, v in edges:
        ru, rv = u, v
        while parent[ru] != ru:
            parent[ru] = parent[parent[ru]]
            ru = parent[ru]
        while parent[rv] != rv:
            parent[rv] = parent[parent[rv]]
            rv = parent[rv]
        if ru != rv:
            parent[ru] = rv
            if outgoing is not None:
                outgoing[u].append(v)
                incoming[v].append(u)
                remaining -= 1
                if not remaining:
                    break
    return parent


def _connected_components_uf(edges, n_atoms):
    """Return ``(n_components, component_root_per_atom)`` via union-find."""
    parent, n_comp = _union_forest(edges, n_atoms), 0
    for i in range(n_atoms):
        r = parent[i]
        while parent[r] != r:
            r = parent[r]
        parent[i] = r
        n_comp += r == i
    return n_comp, parent


def _mst_adjacency(bonds, tor_bonds, n_atoms):
    """Build MST adjacency matching ``scipy.sparse.csgraph.minimum_spanning_tree``."""
    edge_w: dict[tuple[int, int], float] = {}
    for edges, weight in ((bonds, 1.0), (tor_bonds, 0.125)):
        for u, v in edges:
            key = (u, v)
            edge_w[key] = edge_w.get(key, 0.0) - weight
    # A stable weight sort preserves CSR row/column order for ties.
    csr_edges = sorted(edge_w)
    csr_edges.sort(key=edge_w.__getitem__)
    out_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    in_adj: list[list[int]] = [[] for _ in range(n_atoms)]
    _union_forest(csr_edges, n_atoms, out_adj, in_adj)
    adj = []
    for out_u, in_u in zip(out_adj, in_adj):
        out_u.sort()
        in_u.sort()
        out_u.extend(in_u)
        adj.append(tuple(out_u))
    return tuple(adj)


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
    bonds = np.asarray(bt.bond_indices, dtype=np.int64).reshape(-1, 2)
    bond_pairs = bonds.tolist()
    n_fragments, fragment = _connected_components_uf(bond_pairs, bt.n_atoms)
    if n_fragments == 1:
        return bonds
    joins = []
    for i in range(bt.n_atoms):
        parent = bt.atom_to_idx.get(
            bt.icoors[bt.icoors_ancestors[bt.at_to_icoor_ind[i], 0]].name
        )
        if parent is not None and fragment[parent] != fragment[i]:
            joins += [(i, parent), (parent, i)]
    if not joins or _connected_components_uf(bond_pairs + joins, bt.n_atoms)[0] != 1:
        raise ValueError(
            f"{bt.name}: its atoms form {n_fragments} unbonded fragments and its "
            "icoors do not place each one from another, so no kinematic tree "
            "reaches them all"
        )
    return np.concatenate([bonds, np.array(joins, dtype=np.int64)])


def _block_group_kinforest_data(block_types, links, anchor: int = 0):
    """Build a spanning tree over a group of blocks joined by inter-block bonds."""
    offsets = np.cumsum([0] + [bt.n_atoms for bt in block_types], dtype=np.int64)
    n_atoms = int(offsets[-1])
    all_bonds, tor_bonds = [], []
    for i, bt in enumerate(block_types):
        off = int(offsets[i])
        all_bonds.extend((u + off, v + off) for u, v in _tree_bond_indices(bt).tolist())
        tor_bonds.extend(_torsion_bonds(bt, off))
    for parent, p_conn, child, c_conn in links:
        a = int(offsets[parent]) + int(
            block_types[parent].ordered_connection_atoms[p_conn]
        )
        b = int(offsets[child]) + int(
            block_types[child].ordered_connection_atoms[c_conn]
        )
        all_bonds.extend(((a, b), (b, a)))
        tor_bonds.extend(((a, b), (b, a)))
    mst_adj = _mst_adjacency(all_bonds, tor_bonds, n_atoms)
    jump_atom = (
        int(offsets[anchor]) + block_types[anchor].default_jump_connection_atom_index
    )
    return _kinforest_from_mst(mst_adj, jump_atom, n_atoms), offsets


def _block_type_mst_adjacency(bt):
    mst_adj = getattr(bt, "_bond_graph_mst", None)
    if isinstance(mst_adj, tuple) and len(mst_adj) == bt.n_atoms:
        return mst_adj
    mst_adj = _mst_adjacency(
        _tree_bond_indices(bt).tolist(), _torsion_bonds(bt), bt.n_atoms
    )
    setattr(bt, "_bond_graph_mst", mst_adj)
    return mst_adj


def _annotate_block_type_with_residue_kinforest_data(bt):
    """Annotate a block type with its default jump-rooted spanning tree."""
    if not hasattr(bt, "residue_kinforest_data"):
        data = _kinforest_from_mst(
            _block_type_mst_adjacency(bt),
            bt.default_jump_connection_atom_index,
            bt.n_atoms,
        )
        setattr(bt, "residue_kinforest_data", data)


def _annotate_block_type_with_gen_scan_path_segs(bt):
    if hasattr(bt, "gen_seg_scan_path_segs"):
        return
    n_conn, n_atoms = len(bt.connections), bt.n_atoms
    conn_atoms = [int(a) for a in bt.ordered_connection_atoms]
    jump_atom = int(bt.default_jump_connection_atom_index)
    n_io = n_conn + 2
    _annotate_block_type_with_residue_kinforest_data(bt)
    mst_adj = _block_type_mst_adjacency(bt)
    is_conn = [False] * n_atoms
    for ka in conn_atoms:
        is_conn[ka] = True
    topo = (conn_atoms, jump_atom, is_conn)

    parents = np.full((n_io, n_atoms), -1, dtype=np.int32)
    input_conn_atom = np.empty((n_io,), dtype=np.int32)
    dof_type = np.full((n_io, n_atoms), _BOND, dtype=np.int32)
    uaid_for_torsion = np.full((n_io, bt.n_torsions, 3), -1, dtype=np.int32)
    torsion_direction = np.full((n_io, bt.n_torsions), 1, dtype=np.int32)
    ordered_torsions = bt.ordered_torsions.tolist() if bt.n_torsions else ()

    # Input type n_conn (jump) and n_conn + 1 (root jump) share identical root
    # atom, tree, torsion orientation, and scan-path segments; compute once and copy.
    records, max_gens, max_segs, max_nodes = [], 0, 0, 0
    for i in range(n_conn + 1):
        i_atom = conn_atoms[i] if i < n_conn else jump_atom
        input_conn_atom[i] = i_atom
        if i < n_conn:
            bfto, preds = _bfs_from_mst(mst_adj, i_atom, n_atoms)
        else:
            bfto = bt.residue_kinforest_data.bfto_2_orig
            preds = bt.residue_kinforest_data.preds
            dof_type[i, i_atom] = _JUMP
        parents[i] = preds
        preds_list, bfto_list = preds.tolist(), bfto.tolist()
        if ordered_torsions:
            _mark_kin_uaids_controlling_torsions(
                uaid_for_torsion,
                torsion_direction,
                i,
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
            max_gens = max(max_gens, rec[0])
            max_segs = max(max_segs, rec[1])
            max_nodes = max(max_nodes, rec[2])
            records.append((i, j, rec))

    segs = BTGenerationalSegScanPathSegs(
        jump_atom=jump_atom,
        parents=parents,
        dof_type=dof_type,
        input_conn_atom=input_conn_atom,
        uaid_for_torsion_by_inconn=uaid_for_torsion,
        torsion_direction=torsion_direction,
        **_scan_arrays((n_io, n_io), n_conn, max_gens, max_segs, max_nodes),
    )
    for i, j, (ij_gens, _, _, gen_out, seg_out, generations) in records:
        segs.n_gens[i, j] = ij_gens
        if n_conn:
            segs.scan_path_seg_that_builds_output_conn[i, j, :, 0] = gen_out
            segs.scan_path_seg_that_builds_output_conn[i, j, :, 1] = seg_out
        for k, (sk, lengths, inter, fk) in enumerate(generations):
            ns = len(sk)
            segs.n_scan_path_segs[i, j, k] = ns
            segs.n_nodes_for_gen[i, j, k] = len(fk)
            segs.scan_path_seg_is_real[i, j, k, :ns] = True
            segs.scan_path_seg_starts[i, j, k, :ns] = sk
            segs.scan_path_seg_is_inter_block[i, j, k, :ns] = inter
            segs.scan_path_seg_lengths[i, j, k, :ns] = lengths
            segs.nodes_for_gen[i, j, k, : len(fk)] = fk

    # All stencil arrays have input type as their first axis.
    for field in _STENCIL_ARRAY_FIELDS:
        arr = getattr(segs, field)
        arr[n_conn + 1] = arr[n_conn]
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
    return {
        "jump_atom": np.full((n_bt,), -1, dtype=np.int32),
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
    block_types = tuple(block_types)
    for bt in block_types:
        _annotate_block_type_with_gen_scan_path_segs(bt)
    data = [bt.gen_seg_scan_path_segs for bt in block_types]
    packed = empty_packed_kinematic_stencils(
        len(data),
        max((v.n_gens.shape[0] for v in data), default=0),
        max((v.n_gens.shape[1] for v in data), default=0),
        max_n_atoms,
        max_n_conn,
        max((v.n_nodes_for_gen.shape[2] for v in data), default=0),
        max((v.scan_path_seg_starts.shape[3] for v in data), default=0),
        max((v.nodes_for_gen.shape[3] for v in data), default=0),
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
