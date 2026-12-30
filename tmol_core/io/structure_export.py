"""Host molecular export shared by all execution frontends."""

from types import SimpleNamespace
import warnings

import biotite.structure as struc
import numpy as np
from frozendict import frozendict

from tmol_core.chemical import _site_connections
from tmol_core.chemical.bond_orders import _chemical_bond_orders
from tmol_core.chemical.restypes import BondType as ChemBondType
from tmol_core.io.atom_array import template_array as _template_array
from tmol_core.weak_identity_cache import WeakIdentityLRU

_BT_BOND_CACHE = WeakIdentityLRU(capacity=1024)
_BT_CHARGE_CACHE = WeakIdentityLRU(capacity=1024)
_CO_EXPORT_CACHE = WeakIdentityLRU(capacity=64)
_VALENCES = {
    e: v
    for es, v in (
        (("H", "F"), (1,)),
        (("B",), (3,)),
        (("C", "SI"), (4,)),
        (("N",), (3,)),
        (("O",), (2,)),
        (("P", "AS"), (3, 5)),
        (("S", "SE", "TE"), (2, 4, 6)),
        (("CL", "I"), (1, 3, 5, 7)),
        (("BR",), (1, 3, 5)),
    )
    for e in es
}
_POOR = frozenset({"B", "AL"})
_ORDER_VAL = {"SINGLE": 1, "DOUBLE": 2, "TRIPLE": 3}
_CF_OPT_FIELDS = (
    ("res_labels", "residue_labels"),
    *(
        (k, k)
        for k in (
            "chain_labels",
            "residue_insertion_codes",
            "metal_origins",
            "residue_annotations",
        )
    ),
)


def _has_perfect_matching(nodes: set[int], adj: dict[int, set[int]]) -> bool:
    """Check for a perfect matching on the subgraph induced by ``nodes``."""
    if len(nodes) % 2:
        return False
    rem = set(nodes)

    def search() -> bool:
        if not rem:
            return True
        u = min(rem, key=lambda x: len(adj[x] & rem))
        if not (nbrs := adj[u] & rem):
            return False
        rem.remove(u)
        for v in sorted(nbrs):
            rem.remove(v)
            if search():
                return True
            rem.add(v)
        rem.add(u)
        return False

    return search()


def _solve_aromatic_charges(bt, atom_types_by_name, arom_adj, valence, charges):
    """Assign charges to aromatic components that cannot kekulize as neutral."""
    visited: set[int] = set()
    for start in sorted(arom_adj):
        if start in visited:
            continue
        comp, stack = [], [start]
        visited.add(start)
        while stack:
            comp.append(u := stack.pop())
            new = arom_adj[u] - visited
            visited |= new
            stack.extend(new)
        req, cands = set(), []
        for u in sorted(comp):
            atom = bt.atoms[u]
            elem = atom_types_by_name[atom.atom_type].element.upper()
            if not (allowed := _VALENCES.get(elem)):
                continue
            q = atom.formal_charge
            dq = 0 if q is None else (int(q) if elem in _POOR else -int(q))
            target = len(arom_adj[u]) + int(valence[u]) + dq
            if target not in allowed and (target + 1) in allowed:
                req.add(u)
            if q is None and elem in ("N", "O", "S", "P"):
                cands.append((0 if elem == "N" else 1, u))
        if not _has_perfect_matching(req, arom_adj):
            for _, u in sorted(cands):
                if _has_perfect_matching(req ^ {u}, arom_adj):
                    charges[u] = -1 if u in req else 1
                    break


def _bt_formal_charges(bt, chem_db, connected, by_name):
    a2i, n = bt.atom_to_idx, len(bt.atoms)
    charges, valence = np.zeros(n, np.int8), np.zeros(n, np.int32)
    is_metal = np.array([by_name[a.atom_type].is_metal for a in bt.atoms], bool)
    has_arom, arom_adj = np.zeros(n, bool), {}
    for key, order in _chemical_bond_orders(bt, chem_db).items():
        ia, ib = (a2i.get(x) for x in key)
        if ia is None or ib is None or is_metal[ia] or is_metal[ib]:
            continue
        if order == "AROMATIC":
            has_arom[ia] = has_arom[ib] = True
            arom_adj.setdefault(ia, set()).add(ib)
            arom_adj.setdefault(ib, set()).add(ia)
        else:
            v = _ORDER_VAL.get(order, 1)
            valence[ia] += v
            valence[ib] += v
    sites, counted = frozenset(_site_connections(bt)), set()
    for want in (True, False):
        for ci, c in enumerate(bt.connections):
            if (
                (ci in connected) != want
                or c.name in sites
                or (not c.kinematic and c.name.startswith("metal"))
            ):
                continue
            ia = a2i.get(c.atom)
            if ia is None or is_metal[ia] or (not want and ia in counted):
                continue
            o = ChemBondType(bt.connection_bond_types[ci]).name
            valence[ia] += 1 if o == "AROMATIC" else _ORDER_VAL.get(o, 1)
            counted.add(ia)
    for i, atom in enumerate(bt.atoms):
        at = by_name[atom.atom_type]
        if atom.formal_charge is not None:
            charges[i] = atom.formal_charge
        elif at.oxidation_state is not None:
            charges[i] = at.oxidation_state
        elif not is_metal[i] and not has_arom[i]:
            elem, v = at.element.upper(), int(valence[i])
            if (allowed := _VALENCES.get(elem)) and v not in allowed:
                lower = [x for x in allowed if x < v]
                ex = v - (max(lower) if lower else min(allowed))
                charges[i] = -ex if lower and elem in _POOR else ex
    if arom_adj:
        _solve_aromatic_charges(bt, by_name, arom_adj, valence, charges)
    return charges


def _cached_bt_chem(cache, bt, chem_db, extra_key, builder, *, check_conns=False):
    snap = (
        bt.atoms,
        bt.bonds,
        bt.io_bond_orders,
        bt.atom_to_idx,
        chem_db.atom_types,
        *((bt.connections, bt.metal_sites) if check_conns else ((), ())),
    )
    if (
        isinstance(snap[3], frozendict)
        and all(type(x) is tuple for i, x in enumerate(snap) if i != 3)
        and all(type(b) is tuple for b in snap[1])
        and all(type(o) is tuple for o in snap[2])
    ):
        cbt = bt.connection_bond_types if check_conns else ()
        orders = tuple(cbt.tolist() if hasattr(cbt, "tolist") else cbt)
        cached = cache.get_or_create_many(
            (bt, chem_db),
            (extra_key, orders, *(id(x) for x in snap)),
            lambda: (snap, builder()),
        )
        if all(a is b for a, b in zip(cached[0], snap)):
            return cached[1]
    return builder()


def _local_atom_indices(bts, bt_list, block_for_atom, structure, local_idx=None):
    if local_idx is not None:
        return local_idx
    a2i = [bts[i].atom_to_idx if i >= 0 else None for i in bt_list]
    blks = block_for_atom.tolist()
    return np.fromiter(
        (
            a2i[b].get(n, -1) if a2i[b] is not None else -1
            for b, n in zip(blks, structure.atom_name.tolist())
        ),
        dtype=np.intp,
        count=len(blks),
    )


def _charges_from_pose_stack(pose_stack, structure, block_for_atom, *, local_idx=None):
    pbt = pose_stack.packed_block_types
    bt_list = pose_stack.block_type_ind64[0].tolist()
    bts, max_a = pbt.active_block_types, pbt.max_n_atoms
    bt_to_row, rows, blk_row = {}, [], np.full(len(bt_list), -1, np.intp)
    irc_valid = (pose_stack.inter_residue_connections64[0][:, :, 0] >= 0).tolist()
    by_name_pair = None
    for blk, bi in enumerate(bt_list):
        if bi < 0:
            continue
        bt, rv = bts[bi], irc_valid[blk]
        conn = frozenset(ci for ci in range(len(bt.connections)) if rv[ci])
        if (rid := bt_to_row.get((bi, conn))) is None:
            db = pbt.chem_db

            def build(bt=bt, c=conn, db=db):
                nonlocal by_name_pair
                if by_name_pair is None or by_name_pair[0] is not db:
                    by_name_pair = (db, {a.name: a for a in db.atom_types})
                return _bt_formal_charges(bt, db, c, by_name_pair[1])

            vals = _cached_bt_chem(
                _BT_CHARGE_CACHE, bt, db, conn, build, check_conns=True
            )
            pad = np.zeros(max_a, np.int8)
            pad[: len(vals)] = vals
            rid = bt_to_row[(bi, conn)] = len(rows)
            rows.append(pad)
        blk_row[blk] = rid
    del by_name_pair
    charges = np.zeros(structure.array_length(), np.int8)
    if not rows:
        return charges
    loc = _local_atom_indices(bts, bt_list, block_for_atom, structure, local_idx)
    rfa = blk_row[block_for_atom]
    if (v := (rfa >= 0) & (loc >= 0)).any():
        charges[v] = np.vstack(rows)[rfa[v], loc[v]]
    return charges


def _with_metals_rejoined(structure, block_for_atom, origins):
    bfa, n_at = np.asarray(block_for_atom), structure.array_length()
    cands = []
    for blk, origin in enumerate(origins):
        if origin is None:
            continue
        if (
            not isinstance(origin, (tuple, list, np.ndarray))
            or getattr(origin, "ndim", 1) != 1
            or len(origin) != 4
            or isinstance(origin[0], (bool, np.bool_, np.timedelta64))
            or not isinstance(origin[0], (int, np.integer))
            or not all(isinstance(v, (str, np.str_)) for v in origin[1:])
        ):
            raise ValueError(f"Malformed metal origin at block {blk}: {origin!r}")
        if len(m := np.flatnonzero(bfa == blk)) == 1:
            rid, ic, rname, aname = origin
            cands.append((int(m[0]), (int(rid), str(ic), str(rname), str(aname))))
    if not cands:
        return structure, bfa
    non_metal = np.ones(n_at, bool)
    non_metal[[m for m, _ in cands]] = False
    matched = []
    for m, o in cands:
        rid, ic, rname, _ = o
        same_res = (
            (structure.chain_id == structure.chain_id[m])
            & (structure.res_id == rid)
            & (structure.ins_code == ic)
            & (structure.res_name == rname)
        )
        if len(orig_comp := np.flatnonzero(same_res & non_metal)):
            matched.append((m, o, orig_comp))
    if not matched:
        return structure, bfa
    for attr, idx in (("res_name", 2), ("atom_name", 3), ("ins_code", 1)):
        arr = getattr(structure, attr)
        if arr.dtype.kind == "U":
            need = max(len(o[idx]) for _, o, _ in matched)
            if need > arr.dtype.itemsize // 4:
                structure.set_annotation(attr, arr.astype(f"U{need}"))
    rejoined = np.zeros(n_at, bool)
    after, by_last = set(), {}
    bonds = None if structure.bonds is None else structure.bonds.as_array()
    for m, (rid, ic, rname, aname), orig_comp in matched:
        same_res = (
            (structure.chain_id == structure.chain_id[m])
            & (structure.res_id == rid)
            & (structure.ins_code == ic)
            & (structure.res_name == rname)
        )
        comp = np.flatnonzero(same_res & (non_metal | rejoined))
        structure.res_id[m], structure.res_name[m] = rid, rname
        structure.atom_name[m], structure.ins_code[m] = aname, ic
        structure.hetero[m] = structure.hetero[orig_comp[0]]
        rejoined[m] = True
        after.add(m)
        by_last.setdefault(int(orig_comp[-1]), []).append(m)
        if bonds is not None:
            inside = ((bonds[:, 0] == m) & np.isin(bonds[:, 1], comp)) | (
                (bonds[:, 1] == m) & np.isin(bonds[:, 0], comp)
            )
            bonds[inside, 2] = struc.BondType.SINGLE
    if not after:
        return structure, bfa
    if bonds is not None:
        structure.bonds = struc.BondList(n_at, bonds)
        del bonds
    order = [j for i in range(n_at) if i not in after for j in (i, *by_last.get(i, ()))]
    assert len(order) == n_at and len(set(order)) == n_at
    out = (
        structure[:, order]
        if isinstance(structure, struc.AtomArrayStack)
        else structure[order]
    )
    return out, bfa[order]


def _build_bt_bond_arrays(bt, chem_db):
    orders, a2i = _chemical_bond_orders(bt, chem_db), bt.atom_to_idx
    ab, btypes, extra = [], [], False
    for key, order in orders.items():
        btype = int(getattr(struc.BondType, order))
        ia, ib = (a2i.get(x) for x in key)
        if ia is not None and ib is not None:
            ab.append((ia, ib))
            btypes.append(btype)
        else:
            extra = True
    return (
        np.asarray(ab, np.intp).reshape(-1, 2),
        np.asarray(btypes, np.int64),
        orders if extra else None,
    )


def _collect_intra_bonds(bt_for_block, bt_list, pbt, export_idx, bfa, structure):
    bts, cache, has_extra, max_b = pbt.active_block_types, {}, False, 0
    for bi in bt_list:
        if bi >= 0 and bi not in cache:
            bt, db = bts[bi], pbt.chem_db
            e = cache[bi] = _cached_bt_chem(
                _BT_BOND_CACHE,
                bt,
                db,
                None,
                lambda bt=bt, db=db: _build_bt_bond_arrays(bt, db),
            )
            has_extra |= e[2] is not None
            max_b = max(max_b, int(e[0].shape[0]))
    n_intra, empty = np.zeros(len(bt_list), np.int64), np.empty(0, np.int64)
    if has_extra:
        nidx = {
            p: i for i, p in enumerate(zip(bfa.tolist(), structure.atom_name.tolist()))
        }
        ria, rib, rbt = [], [], []
        for blk, bi in enumerate(bt_list):
            if bi < 0:
                continue
            orders = cache[bi][2] or _chemical_bond_orders(bts[bi], pbt.chem_db)
            before = len(ria)
            for key, order in orders.items():
                i, j = (nidx.get((blk, x)) for x in key)
                if i is not None and j is not None:
                    ria.append(i)
                    rib.append(j)
                    rbt.append(int(getattr(struc.BondType, order)))
            n_intra[blk] = len(ria) - before
        return (*(np.asarray(v, np.int64) for v in (ria, rib, rbt)), n_intra)
    if max_b <= 0 or not (valid := np.flatnonzero(bt_for_block >= 0)).size:
        return empty, empty, empty, n_intra
    bt_src = np.full((len(bts), max_b, 2), -1, np.intp)
    bt_bt = np.zeros((len(bts), max_b), np.int64)
    for bi, (ab, btps, _) in cache.items():
        if k := ab.shape[0]:
            bt_src[bi, :k], bt_bt[bi, :k] = ab, btps
    v_bts = bt_for_block[valid]
    sa = bt_src[..., 0][v_bts]
    in_b = sa >= 0
    ia = np.where(in_b, export_idx[valid[:, None], np.maximum(sa, 0)], -1)
    del sa
    ib = np.where(
        in_b, export_idx[valid[:, None], np.maximum(bt_src[..., 1][v_bts], 0)], -1
    )
    del in_b, bt_src
    m = (ia >= 0) & (ib >= 0)
    n_intra[valid] = m.sum(axis=1)
    del valid
    return ia[m], ib[m], bt_bt[v_bts][m], n_intra


def _bonds_from_pose_stack(pose_stack, structure, block_for_atom, *, local_idx=None):
    btypes, conns = pose_stack.block_type_ind64, pose_stack.inter_residue_connections64
    if btypes.shape[0] > 1 and not (
        np.all(btypes == btypes[:1]) and np.all(conns == conns[:1])
    ):
        raise ValueError(
            "poses with different residue types or connections cannot share one bond table"
        )
    pbt, bt_arr = pose_stack.packed_block_types, btypes[0]
    bt_list, bts = bt_arr.tolist(), pbt.active_block_types
    export_idx = np.full((len(bt_list), pbt.max_n_atoms), -1, np.int64)
    loc = _local_atom_indices(bts, bt_list, block_for_atom, structure, local_idx)
    if (vloc := loc >= 0).any():
        export_idx[block_for_atom[vloc], loc[vloc]] = np.flatnonzero(vloc)
    ia, ib, ibt, n_intra_blk = _collect_intra_bonds(
        bt_arr, bt_list, pbt, export_idx, block_for_atom, structure
    )
    sites, coord_bt, irc0 = {}, int(struc.BondType.COORDINATION), conns[0]
    irows, iblks = [], []
    b_ids, c_ids = np.nonzero(irc0[:, :, 0] >= 0)
    for blk, ci in zip(b_ids.tolist(), c_ids.tolist()):
        if (bi := bt_list[blk]) < 0:
            continue
        p, pci = int(irc0[blk, ci, 0]), int(irc0[blk, ci, 1])
        if (p, pci) <= (blk, ci):
            continue
        pbi = bt_list[p]
        bt, other = bts[bi], bts[pbi]
        li = bt.atom_to_idx.get(bt.connections[ci].atom)
        lj = other.atom_to_idx.get(other.connections[pci].atom)
        if li is None or lj is None:
            continue
        i, j = int(export_idx[blk, li]), int(export_idx[p, lj])
        if i < 0 or j < 0:
            continue
        btype = None
        for cur_bt, cur_i, cc in ((bt, bi, ci), (other, pbi, pci)):
            if (sc := sites.get(cur_i)) is None:
                sc = sites[cur_i] = frozenset(_site_connections(cur_bt))
            if cur_bt.connections[cc].name in sc:
                btype = coord_bt
                break
        if btype is None:
            o = ChemBondType(bt.connection_bond_types[ci]).name
            btype = int(getattr(struc.BondType, "SINGLE" if o == "AROMATIC" else o))
        irows.append((i, j, btype))
        iblks.append(blk)
    ni, ne = ia.size, len(irows)
    if not ne:
        arr = np.column_stack((ia, ib, ibt))
    elif not ni:
        arr = np.asarray(irows, np.int64)
    else:
        iblk = np.asarray(iblks, np.intp)
        ne_blk = np.bincount(iblk, minlength=len(bt_list))
        arr = np.empty((ni + ne, 3), np.int64)
        ipos = np.arange(ni, dtype=np.intp) + np.repeat(
            np.cumsum(ne_blk) - ne_blk, n_intra_blk
        )
        epos = np.arange(ne, dtype=np.intp) + np.cumsum(n_intra_blk)[iblk]
        arr[ipos, 0], arr[ipos, 1], arr[ipos, 2] = ia, ib, ibt
        arr[epos] = np.asarray(irows, np.int64)
    return struc.BondList(structure.array_length(), arr)


def _renumbered_for_cif(structure):
    from tmol_core.io.atomworks_reader import _renumbered_decreasing_chains

    tmpl = _template_array(structure)
    res_id, ins_code, dec = _renumbered_decreasing_chains(tmpl)
    reasons = dict.fromkeys(dec, "numbering that decreases within a chain")
    if (neg_one := res_id == -1).any():
        bad = set(tmpl.chain_id[neg_one].tolist())
        for ch in dict.fromkeys(tmpl.chain_id.tolist()):
            if ch in bad and ch not in reasons:
                m = tmpl.chain_id == ch
                reasons[ch] = "a residue id of -1"
                res_id[m] += 1 - res_id[m].min()
    for ch, reason in reasons.items():
        warnings.warn(
            f"Renumbering chain {ch} of the output AtomArray: "
            f"biotite's CIF writer does not support {reason}"
        )
    if not reasons:
        return structure
    out = structure.copy()
    out.res_id, out.ins_code = res_id, ins_code
    return out


def _co_export_tables(co):
    classes = co.restype_io_equiv_classes
    sig = (
        co.max_n_canonical_atoms,
        tuple(classes),
        tuple(
            sorted((k, frozenset(v)) for k, v in co.restypes_virtual_atoms.items() if v)
        ),
    )

    def build():
        n_rt, max_a = len(classes), co.max_n_canonical_atoms
        an_map, el_map = co.restypes_ordered_atom_names, co.restypes_atom_elements
        wn = max((len(a) for r in classes for a in an_map[r]), default=1)
        we = max((len(e) for r in classes for e in el_map[r].values()), default=1)
        names, elems = np.full((n_rt, max_a), "", f"<U{wn}"), np.full(
            (n_rt, max_a), "", f"<U{we}"
        )
        v_real, v_all = np.zeros((n_rt, max_a), bool), np.zeros((n_rt, max_a), bool)
        for i, rn in enumerate(classes):
            if not (k := len(an := an_map[rn][:max_a])):
                continue
            emap, virt = el_map[rn], co.restypes_virtual_atoms.get(rn, frozenset())
            names[i, :k], elems[i, :k], v_all[i, :k] = an, [emap[a] for a in an], True
            v_real[i, :k] = [a not in virt for a in an] if virt else True
        return names, elems, v_real, v_all, np.asarray(classes, str)

    return _CO_EXPORT_CACHE.get_or_create(co, sig, build)


def atom_array_from_canonical_fields(fields, co, *, include_virtual_atoms=False):
    """Export a prepared canonical batch, including incomplete models."""
    from tmol_core.runtime import to_numpy

    opt = ("chain_labels", "atom_occupancy", "atom_b_factor", "metal_origins")
    host = SimpleNamespace(
        **{k: to_numpy(fields[k]) for k in ("coords", "res_types", "chain_id")},
        res_labels=fields.get("res_labels", fields.get("res_num")),
        residue_insertion_codes=fields.get("res_ins_codes"),
        residue_annotations=fields.get("residue_annotations"),
        **{k: fields.get(k) for k in opt},
    )
    return _biotite_from_canonical_form_impl(host, co, include_virtual_atoms)[0]


def _biotite_from_canonical_form_impl(
    cf, co, include_virtual_atoms, *, return_columns: bool = False
):
    atom_annots = [
        (k, v)
        for k, v in (("b_factor", cf.atom_b_factor), ("occupancy", cf.atom_occupancy))
        if v is not None
    ]
    n_poses, n_res, max_a = cf.coords.shape[:3]
    if n_poses == 0:
        out = struc.AtomArrayStack(0, 0)
        for name, vals in atom_annots:
            out.set_annotation(name, np.empty(0, vals.dtype))
        if cf.residue_annotations is not None:
            for name in cf.residue_annotations.dtype.names:
                dt = cf.residue_annotations.dtype.fields[name][0]
                out.set_annotation(name, np.empty(0, str if dt == object else dt))
        empty = np.empty(0, int)
        return (out, empty, empty) if return_columns else (out, empty)
    if n_poses > 1 and not _poses_have_identical_metadata(cf):
        raise ValueError(
            "Cannot convert CanonicalForm with multiple poses to biotite structure: "
            "poses have different metadata. Only coordinate differences are allowed for multi-pose conversion."
        )
    coords, res_types = cf.coords, cf.res_types[0]
    present = ~np.isnan(coords).any(axis=-1)
    mask = present[0] if n_poses == 1 else present.any(axis=0)
    co_names, co_elems, co_real, co_all, co_res = _co_export_tables(co)
    valid_res, keep = res_types >= 0, co_all if include_virtual_atoms else co_real
    nc = min(max_a, keep.shape[1])
    rows, cols = np.nonzero(
        mask[:, :nc] & valid_res[:, None] & keep[np.where(valid_res, res_types, 0), :nc]
    )
    rt_rows = res_types[rows]
    out = (
        struc.AtomArray(len(rows))
        if n_poses == 1
        else struc.AtomArrayStack(n_poses, len(rows))
    )
    sel = coords[:, rows, cols]
    if n_poses > 1:
        sel[~present[:, rows, cols]] = np.nan
    out.coord = sel[0] if n_poses == 1 else sel
    clabels = cf.chain_id.astype(str) if cf.chain_labels is None else cf.chain_labels
    rlabels = (
        np.arange(1, n_res + 1)[None, :] if cf.res_labels is None else cf.res_labels
    )
    for k, v in (
        ("atom_name", co_names[rt_rows, cols]),
        ("element", co_elems[rt_rows, cols]),
        ("res_name", co_res[rt_rows]),
        ("chain_id", np.asarray(clabels[0, rows], str)),
        ("res_id", rlabels[0, rows]),
    ):
        out.set_annotation(k, v)
    if cf.residue_insertion_codes is not None:
        out.set_annotation(
            "ins_code", np.asarray(cf.residue_insertion_codes[0, rows], str)
        )
    for name, vals in atom_annots:
        out.set_annotation(name, vals[0, rows, cols].copy())
    if cf.residue_annotations is not None:
        ann = cf.residue_annotations[0, rows]
        for name in ann.dtype.names:
            v = ann[name]
            out.set_annotation(name, v.astype(str) if v.dtype == object else v)
    return (out, rows, cols) if return_columns else (out, rows)


def _poses_have_identical_metadata(cf) -> bool:
    if cf.coords.shape[0] <= 1:
        return True
    if not (
        np.all(cf.chain_id[0] == cf.chain_id[1:])
        and np.all(cf.res_types[0] == cf.res_types[1:])
    ):
        return False
    fields = (
        cf.atom_b_factor,
        cf.atom_occupancy,
        *(getattr(cf, k) for k, _ in _CF_OPT_FIELDS),
    )
    return all(
        vals is None
        or all(
            np.array_equal(vals[0], r, equal_nan=vals.dtype.kind in "fc")
            for r in vals[1:]
        )
        for vals in fields
    )


def canonical_export_form(pose, co, chain_id):
    """Project detached host coordinates/metadata using shared canonical atom IDs."""
    from tmol_core.cache import AnnotationKey, PreparationCache
    from tmol_core.io.canonical import _create_bt_to_canonical_atom_mapping
    from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY

    pbt = pose.packed_block_types
    if (cache := getattr(pbt, "_export_preparations", None)) is None:
        cache = pbt._export_preparations = PreparationCache()

    def build_maps():
        classes, atom_map = _create_bt_to_canonical_atom_mapping(co, pbt)
        bts = pbt.active_block_types
        inv = np.full((len(bts), co.max_n_canonical_atoms), -1, np.intp)
        for i, bt in enumerate(bts):
            if n := len(bt.atoms):
                can = atom_map[i, :n]
                v = can >= 0
                inv[i, can[v]] = np.flatnonzero(v)
        return classes, atom_map, inv

    classes, atom_map, inv_map = cache.get_or_create(
        "canonical_atoms", AnnotationKey.from_sources(co, pbt.chem_db), build_maps
    )
    types = pose.block_type_ind64
    real, (poses, blocks) = types >= 0, types.shape
    counts = np.array([len(bt.atoms) for bt in pbt.active_block_types], np.intp)
    n_at = np.zeros(types.shape, np.intp)
    n_at[real] = counts[types[real]]
    p, b, a = np.nonzero(np.arange(pbt.max_n_atoms) < n_at[..., None])
    del n_at
    if np.any((can := atom_map[types[p, b], a]) < 0):
        raise ValueError(
            "pose atom has no identity in the requested canonical ordering"
        )
    src = pose.block_coord_offset[p, b] + a
    del a
    shape = (poses, blocks, co.max_n_canonical_atoms)
    coords = np.full((*shape, 3), np.nan, pose.coords.dtype)
    coords[p, b, can] = pose.coords[p, src]
    res_types = np.full((poses, blocks), -1, np.int32)
    res_types[real] = classes[types[real]]
    meta = pose.pdb_info
    vals = dict(
        coords=coords, res_types=res_types, chain_id=chain_id, _inv_atom_map=inv_map
    )
    for name, default in (
        ("atom_occupancy", DEFAULT_ATOM_OCCUPANCY),
        ("atom_b_factor", DEFAULT_ATOM_B_FACTOR),
    ):
        out = np.full(shape, default, np.float32)
        if (old := getattr(meta, name, None)) is not None:
            out[p, b, can] = old[p, src]
        vals[name] = out
    for name, field in _CF_OPT_FIELDS:
        v = getattr(meta, field, None)
        vals[name] = None if v is None else np.asarray(v)
    return SimpleNamespace(**vals)


def atom_array_from_host_pose(
    pose, co, chain_id, *, merge_fragments=True, include_virtual_atoms=False
):
    """Export real molecular atoms, declared bonds, metadata and original identities."""
    from tmol_core.ligand.fragment_imposition import recombine_fragmented_ligands

    cf = canonical_export_form(pose, co, chain_id)
    structure, blocks, cols = _biotite_from_canonical_form_impl(
        cf, co, include_virtual_atoms, return_columns=True
    )
    if cf.coords.shape[0] == 0:
        structure.bonds = struc.BondList(0)
        structure.set_annotation("charge", np.empty(0, np.int8))
        structure.set_annotation("is_polymer", np.empty(0, bool))
        return structure
    bt_for_atom = pose.block_type_ind64[0, blocks]
    loc = np.where(
        bt_for_atom >= 0, cf._inv_atom_map[np.maximum(bt_for_atom, 0), cols], -1
    )
    structure.bonds = _bonds_from_pose_stack(pose, structure, blocks, local_idx=loc)
    structure.set_annotation(
        "charge", _charges_from_pose_stack(pose, structure, blocks, local_idx=loc)
    )
    bts = pose.packed_block_types.active_block_types
    if "is_polymer" not in structure.get_annotation_categories():
        poly = np.array([bt.properties.polymer.is_polymer for bt in bts])
        structure.set_annotation("is_polymer", poly[bt_for_atom])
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
            bts,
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

    pbt = packed_block_types
    if co is None:
        co = default_ordering()
        known = set(co.restype_io_equiv_classes)
        if any(bt.io_equiv_class not in known for bt in pbt.active_block_types):
            co = ordering_cls.from_chemdb(pbt.chem_db)
    if chain_id is None:
        chain_id = chain_indices(
            block_type_ind,
            inter_residue_connections,
            connection_masks(pbt.active_block_types, pbt.max_n_conn),
        )
    host = SimpleNamespace(
        coords=coords,
        block_type_ind64=block_type_ind,
        block_coord_offset=block_coord_offset,
        inter_residue_connections64=inter_residue_connections,
        packed_block_types=pbt,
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
    keys = (
        "coords",
        "block_type_ind",
        "block_coord_offset",
        "inter_residue_connections",
    )
    return atom_array_from_pose_arrays(
        *(be.to_numpy(getattr(pose_stack, k)) for k in keys),
        pose_stack.packed_block_types,
        pose_stack.pdb_info,
        pose_stack.split_block_mapping,
        co=canonical_ordering,
        default_ordering=be.canonical_ordering_default,
        ordering_cls=be.canonical_ordering_cls(),
        merge_fragments=merge_fragments,
        include_virtual_atoms=include_virtual_atoms,
    )
