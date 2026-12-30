"""Read-only PoseStack queries: sequence, masks, PDB labels, and named torsions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import cache
import re
from typing import Any

import numpy as np

from tmol_core.chemical.atom_resolution import resolve_atom_id, torsion_atom_indices
from tmol_core.chemical.restypes import _three2one
from tmol_core.pose.bond_separation import _take_axis0
from tmol_core.pose.pose_stack import PoseStack
from tmol_core.runtime import Array, backend_for_array, to_numpy

_IndexSelection = int | np.integer | Iterable[int] | None
_RESIDUE_ID = re.compile(r"^(?P<number>-?\d+)(?P<insertion_code>[A-Za-z]*)$")
_RESIDUE_RANGE = re.compile(
    r"^(?P<n1>-?\d+)(?P<i1>[A-Za-z]*)(?:-(?P<n2>-?\d+)(?P<i2>[A-Za-z]*))?$"
)
_SELECTION_STRING = re.compile(r"^\[[^\[\]]*\](?:\s*,\s*\[[^\[\]]*\])*$")
_SELECTION_CLAUSE = re.compile(r"\[([^\[\]]*)\]")


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (int, np.integer, str))


def _as_list(x: Any, default: Any) -> list[Any]:
    return list(default) if x is None else ([x] if _is_scalar(x) else list(x))


def torsion_requests(
    active_types, block_type_ind, poses=None, blocks=None, names=None
):  # noqa: C901
    """Expand a selection into ``(pose, block, torsion index, name)`` tuples."""
    bti = to_numpy(block_type_ind)
    n_poses, n_blocks = bti.shape
    pl, bl = _as_list(poses, range(n_poses)), _as_list(blocks, range(n_blocks))
    nl = None if names is None else _as_list(names, ())
    paired = not (
        poses is None or blocks is None or _is_scalar(poses) or _is_scalar(blocks)
    )
    if paired and len(pl) != len(bl):
        raise ValueError("poses and blocks must be the same length")
    pairs = list(zip(pl, bl)) if paired else [(p, b) for p in pl for b in bl]
    if not pairs:
        return []
    paired_names = nl is not None and len(nl) == len(pairs) > 1
    if len(pairs) == 1:
        bt_inds = [int(bti[pairs[0]])]
    elif poses is None and blocks is None:
        bt_inds = bti.ravel().tolist()
    else:
        p, b = np.asarray(pl, np.intp), np.asarray(bl, np.intp)
        bt_inds = bti[p, b].tolist() if paired else bti[np.ix_(p, b)].ravel().tolist()

    requests, cache_bt = [], {}
    for i, ((pose, block), bt_ind) in enumerate(zip(pairs, bt_inds)):
        if bt_ind == -1:
            if blocks is None:
                continue
            raise ValueError(f"block {block} of pose {pose} is not a real block")
        if (entry := cache_bt.get(bt_ind)) is None:
            bt = active_types[bt_ind]
            inds = getattr(bt, "torsion_to_tidx", None)
            if inds is None:
                inds = {t.name: j for j, t in enumerate(bt.torsions)}
            entry = cache_bt[bt_ind] = (inds, tuple(inds.items()))
        tor_inds, all_tors = entry
        if nl is None:
            requests.extend((pose, block, tidx, name) for name, tidx in all_tors)
            continue
        for name in (nl[i],) if paired_names else nl:
            if (tidx := tor_inds.get(name)) is None:
                if blocks is None:
                    continue
                raise ValueError(
                    f"block type {active_types[bt_ind].name} has no torsion {name!r}"
                )
            requests.append((pose, block, tidx, name))
    return requests


def torsion_names_for_block(active_types, block_type_ind, pose: int, block: int):
    if (bt_ind := int(block_type_ind[pose, block])) == -1:
        raise ValueError(f"block {block} of pose {pose} is not a real block")
    return [tor.name for tor in active_types[bt_ind].torsions]


def format_named_torsions(requests, values, shape, poses, blocks, names):
    """Preserve scalar, name-dictionary and pose/block nested output contracts."""
    if _is_scalar(poses) and _is_scalar(blocks):
        if _is_scalar(names):
            return float(values[0])
        return {name: val for (_, _, _, name), val in zip(requests, values.tolist())}
    out: list[list[dict[str, float]]] = [
        [{} for _ in range(shape[1])] for _ in range(shape[0])
    ]
    for (pose, block, _, name), val in zip(requests, values.tolist()):
        out[pose][block][name] = val
    return out


def named_torsions_from_pose(
    pose_stack, block_type_ind_host, poses, blocks, names, degrees: bool, measure_fn
):
    bts = pose_stack.packed_block_types.active_block_types
    reqs = torsion_requests(bts, block_type_ind_host, poses, blocks, names)
    vals = measure_fn(pose_stack, reqs, degrees)
    return format_named_torsions(
        reqs, vals, block_type_ind_host.shape, poses, blocks, names
    )


def _type_row(types: Array, pose_index: int, be=None) -> np.ndarray:
    return (backend_for_array(types) if be is None else be).to_numpy(types[pose_index])


def _bti_row(types: Array, pose_index: int, be) -> np.ndarray:
    return (
        np.asarray(types)[pose_index]
        if be.name == "jax"
        else be.to_numpy(types[pose_index])
    )


def _idx_array(arr: Any, dev: Any, be: Any) -> Array:
    return be.from_numpy(np.asarray(arr, np.int32), device=dev, dtype=be.idx_dtype)


def get_sequence(pose_stack: PoseStack, pose: int = 0) -> str:
    """One-letter sequence of one pose's real (non-padding) blocks."""
    bts = pose_stack.packed_block_types.active_block_types
    return "".join(
        _three2one(bts[i].name3) or "X"
        for i in _type_row(pose_stack.block_type_ind, pose).tolist()
        if i >= 0
    )


def _type_mask(pose_stack: PoseStack, pred) -> Array:
    bti = pose_stack.block_type_ind
    be = backend_for_array(bti)
    flags = [pred(bt) for bt in pose_stack.packed_block_types.active_block_types]
    tbl = be.from_numpy(
        np.asarray(flags, bool), device=pose_stack.device, dtype=be.dtype("bool")
    )
    return (bti >= 0) & tbl[be.cast(be.clip_min(bti, 0), be.idx_dtype)]


def get_ligand_mask(pose_stack: PoseStack) -> Array:
    """Boolean mask shaped ``[n_poses, max_n_blocks]`` for non-polymer blocks."""
    return _type_mask(pose_stack, lambda bt: not bt.properties.polymer.is_polymer)


def get_polymer_type_mask(pose_stack: PoseStack, polymer_type: str | None) -> Array:
    """Boolean mask shaped ``[n_poses, max_n_blocks]`` matching ``polymer_type``."""
    return _type_mask(
        pose_stack, lambda bt: bt.properties.polymer.polymer_type == polymer_type
    )


def metal_blocks(pose_stack: PoseStack, pose: int) -> list[int]:
    """Indices of the blocks in one pose that carry metal sites."""
    bts = pose_stack.packed_block_types.active_block_types
    if not any(bt.metal_sites for bt in bts):
        return []
    return [
        b
        for b, i in enumerate(_type_row(pose_stack.block_type_ind, pose))
        if i >= 0 and bts[int(i)].metal_sites
    ]


def residue_label(pose_stack: PoseStack, pose: int, block: int) -> str:
    """``"chain resnum name3"`` for one block."""
    pdb, bt = pose_stack.pdb_info, pose_stack.block_type(pose, block)
    return f"{pdb.chain_labels[pose, block]} {int(pdb.residue_labels[pose, block])} {bt.name3}"


def atom_label(pose_stack: PoseStack, pose: int, atom: int) -> str:
    """``"chain resnum name3 atom"`` for a per-pose atom index."""
    be = backend_for_array(pose_stack.block_type_ind)
    row = _type_row(pose_stack.block_type_ind, pose, be)
    offs = be.to_numpy(pose_stack.block_coord_offset[pose])
    blk = int(np.flatnonzero((offs <= atom) & (row >= 0))[-1])
    bt = pose_stack.packed_block_types.active_block_types[int(row[blk])]
    return (
        f"{residue_label(pose_stack, pose, blk)} {bt.atoms[atom - int(offs[blk])].name}"
    )


def _selection_range(field, numbers, codes=None, *, chains=False):
    """Match a pose range, chain set, or author residue range with insertions."""
    negate, spec = field.startswith("~"), field.removeprefix("~")
    if spec == "*":
        return np.full(numbers.shape, not negate, bool)
    if chains:
        if not spec.isascii() or not spec.isalnum():
            raise ValueError(f"invalid chains field: {field!r}")
        sel = numbers == spec if len(spec) == 1 else np.isin(numbers, list(spec))
    elif codes is None:
        lo, dash, hi = spec.partition("-")
        hi = hi if dash else lo
        if not lo.isdecimal() or not hi.isdecimal():
            raise ValueError(f"invalid poses field: {field!r}")
        sel = (numbers >= int(lo)) & (numbers <= int(hi))
    else:
        if not (m := _RESIDUE_RANGE.fullmatch(spec)):
            raise ValueError(f"invalid residues field: {field!r}")
        # Author IDs sort as 12, 12A, 12B, 13. A bare 12 excludes its insertions.
        n1, i1 = int(m["n1"]), m["i1"]
        n2, i2 = (n1, i1) if m["n2"] is None else (int(m["n2"]), m["i2"])
        sel = ((numbers > n1) | ((numbers == n1) & (codes >= i1))) & (
            (numbers < n2) | ((numbers == n2) & (codes <= i2))
        )
    return ~sel if negate else sel


def select_blocks_from_pose_stack(
    pose_stack: PoseStack, selection_string: str
) -> Array:
    """Select real blocks by ``[poses,chains,residues]`` clauses (comma-unioned, ``*``/``~``)."""
    stripped = selection_string.strip()
    if not _SELECTION_STRING.fullmatch(stripped):
        raise ValueError(f"invalid selection string: {selection_string!r}")
    pdb = pose_stack.pdb_info
    mask = np.zeros((pose_stack.n_poses, pose_stack.max_n_blocks), bool)
    for clause in _SELECTION_CLAUSE.findall(stripped):
        if len(fields := clause.split(",")) != 3:
            raise ValueError(
                "selection clause must have 3 comma-separated fields "
                f"(poses, chains, residues): {clause!r}"
            )
        poses, chains, residues = map(str.strip, fields)
        rows: Any = slice(None)
        if poses != "*":
            rows = _selection_range(poses, np.arange(pose_stack.n_poses))
            if not rows.any():
                continue
        mask[rows] |= _selection_range(
            chains, pdb.chain_labels[rows], chains=True
        ) & _selection_range(
            residues, pdb.residue_labels[rows], pdb.residue_insertion_codes[rows]
        )
    types = pose_stack.block_type_ind
    return backend_for_array(types).from_numpy(mask, device=pose_stack.device) & (
        types >= 0
    )


def _num_info(dt: np.dtype, kind: str):
    """Return integer (``'i'``) or floating (``'f'``) info for NumPy and ml_dtypes."""
    fn = "iinfo" if kind == "i" else "finfo"
    if dt.kind in ("iu" if kind == "i" else "f"):
        try:
            return getattr(np, fn)(dt)
        except ValueError:
            pass
    if dt.kind == "V" or (kind == "f" and dt.kind == "f"):
        try:
            import ml_dtypes

            return getattr(ml_dtypes, fn)(dt)
        except (ImportError, ValueError, TypeError):
            pass
    return None


@cache
def _float_neg_zero_spec(float_dtype: np.dtype):
    width = np.dtype(float_dtype).itemsize
    if width not in (1, 2, 4, 8):
        raise TypeError(f"unsupported floating dtype width: {float_dtype}")
    udt = np.dtype(f"u{width}")
    pz, nz = np.asarray(0.0, float_dtype), np.asarray(-0.0, float_dtype)
    pz_b, nz_b = udt.type(pz.view(udt).item()), udt.type(nz.view(udt).item())
    return udt, pz_b, nz_b, bool(nz_b != pz_b and np.isfinite(nz.astype(np.float64)))


def _canonical_float_bits(arr: Any, finfo, dt: np.dtype | None = None, is_jax=False):
    """Bitwise float representation with -0.0 canonicalized to +0.0 (DAZ-safe)."""
    if is_jax:
        import jax
        import jax.numpy as jnp

        xp = jnp
    else:
        xp, dt = np, arr.dtype
    if getattr(finfo, "bits", 8) < 8:
        arr, dt = arr.astype(xp.float32), np.dtype(np.float32)
    udt, pz_b, nz_b, has_nz = _float_neg_zero_spec(dt)
    bits = (
        jax.lax.bitcast_convert_type(arr, udt)
        if is_jax
        else np.ascontiguousarray(arr).view(udt)
    )
    return xp.where(bits == nz_b, pz_b, bits) if has_nz else bits


def _exact_float_cast(raw: np.ndarray, qdt: np.dtype):
    """Resolve real float info for ``qdt`` and return exact-cast mask and cast array."""
    fdt = np.empty((), dtype=qdt).real.dtype if qdt.kind == "c" else qdt
    if (finfo := _num_info(fdt, "f")) is None:
        raise TypeError(f"unsupported residue_numbers dtype: {qdt}")
    f64_raw = raw.astype(np.float64)
    in_f = (f64_raw >= float(finfo.min)) & (f64_raw <= float(finfo.max))
    cast_f = np.where(in_f, raw, 0).astype(fdt)
    f64 = cast_f.astype(np.float64)
    rt_dt = np.uint64 if raw.dtype.kind == "u" else np.int64
    b = np.iinfo(rt_dt)
    in_b = in_f & np.isfinite(f64) & (f64 >= float(b.min)) & (f64 < float(b.max + 1))
    exact = in_b & (np.where(in_b, f64, 0.0).astype(rt_dt) == raw)
    return exact, cast_f, fdt, finfo


def _exact_raw_cast(raw: np.ndarray, qdt: np.dtype):
    """Cast integer host labels into ``qdt`` (or real float dtype) with an exactness mask."""
    if qdt.kind == "b":
        exact = (raw == 0) | (raw == 1)
        return exact, np.where(exact, raw, 0).astype(np.bool_), None
    if (ii := _num_info(qdt, "i")) is not None:
        lo, hi, rk = int(ii.min), int(ii.max), raw.dtype.kind
        if rk == "u":
            exact = (
                np.zeros(raw.shape, bool)
                if hi < 0
                else (raw >= np.uint64(max(0, lo))) & (raw <= np.uint64(hi))
            )
        elif rk == "i":
            exact = (raw >= max(lo, -(1 << 63))) & (raw <= min(hi, (1 << 63) - 1))
        else:
            exact = np.ones(raw.shape, bool)
        return exact, np.where(exact, raw, 0).astype(qdt), None
    exact, cast_f, fdt, fi = _exact_float_cast(raw, qdt)
    return exact, cast_f, (fdt, fi)


def _exact_label_equal(raw: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exact equality between integer host labels and any numeric query dtype."""
    qdt = q.dtype
    if qdt.kind == "b":
        return raw == q
    if qdt.kind in "iu" or _num_info(qdt, "i") is not None:
        a = raw.astype(np.int64) if raw.dtype.kind == "V" else raw
        b = q.astype(np.int64) if qdt.kind == "V" else q
        if (a.dtype.kind == "u") != (b.dtype.kind == "u"):
            u, s = (a, b) if a.dtype.kind == "u" else (b, a)
            return (s >= 0) & (u == np.where(s >= 0, s, 0).astype(np.uint64))
        return a == b
    exact, cast_f, fdt, fi = _exact_float_cast(raw, qdt)
    q_re = q.real if qdt.kind == "c" else q
    eq = exact & (_canonical_float_bits(cast_f, fi) == _canonical_float_bits(q_re, fi))
    if qdt.kind == "c":
        eq &= _canonical_float_bits(q.imag, fi) == _float_neg_zero_spec(fdt)[1]
    return eq


def _traced_first_match(matches: Array, n_blocks: int, dev, be) -> Array:
    sent, iota = _idx_array(n_blocks, dev, be), _idx_array(np.arange(n_blocks), dev, be)
    first = be.amin(be.where(matches, iota, sent), -1)
    return be.where(first < sent, first, _idx_array(-1, dev, be))


def _block_for_residue_label(
    pose_stack: PoseStack,
    pose_index: int,
    chain: str,
    residue_id: str,
    *,
    bti_row: np.ndarray | None = None,
) -> int:
    if not (m := _RESIDUE_ID.fullmatch(residue_id)):
        raise ValueError(f"invalid residue id: {residue_id!r}")
    pdb = pose_stack.pdb_info
    mask = (
        (pdb.chain_labels[pose_index] == chain)
        & (pdb.residue_labels[pose_index] == int(m["number"]))
        & (pdb.residue_insertion_codes[pose_index] == m["insertion_code"])
    )
    if bti_row is None:
        types = pose_stack.block_type_ind
        be = backend_for_array(types)
        if be.is_tracer(types):
            raise ValueError(
                "block_for_residue_label requires a concrete block_type_ind "
                "(cannot validate padding on a traced PoseStack under jax.jit); "
                "resolve scalar block indices outside jit, close over a concrete "
                "PoseStack, or use blocks_for_residue_labels"
            )
        bti_row = _bti_row(types, pose_index, be)
    if not len(hits := np.flatnonzero(mask & (bti_row >= 0))):
        raise ValueError(
            f"no block found for chain {chain!r} residue {residue_id!r} in pose {pose_index}"
        )
    return int(hits[0])


def block_for_residue_label(
    pose_stack: PoseStack, pose_index: int, chain: str, residue_id: str
) -> int:
    """Block index of one ``(chain, author residue label)``."""
    return _block_for_residue_label(pose_stack, pose_index, chain, residue_id)


def blocks_for_residue_labels(
    pose_stack: PoseStack, pose_index: int, chain: str, residue_numbers: Array
) -> Array:
    """Block index of each ``(chain, author residue number)`` label in a batch."""
    types, dev, pdb = pose_stack.block_type_ind, pose_stack.device, pose_stack.pdb_info
    be = backend_for_array(types)
    chain_mask = pdb.chain_labels[pose_index] == chain
    raw = np.asarray(pdb.residue_labels[pose_index])
    traced, n_blk = be.is_tracer(residue_numbers), int(types.shape[1])
    if traced:
        q = be.from_numpy(residue_numbers, device=dev)
    elif be.name == "jax":
        q = np.asarray(residue_numbers)
    else:
        q = be.to_numpy(residue_numbers)
    if not traced and not be.is_tracer(types):
        m = (
            (_bti_row(types, pose_index, be) >= 0)
            & _exact_label_equal(raw, q[..., None])
            & chain_mask
        )
        return be.from_numpy(
            np.where(m.any(-1), m.argmax(-1), -1), device=dev, dtype=be.idx_dtype
        )
    if not n_blk:
        return _idx_array(np.full(q.shape, -1, np.int32), dev, be)
    real = types[pose_index] >= 0
    if not traced:
        hm = chain_mask & _exact_label_equal(raw, q[..., None])
        return _traced_first_match(real & be.from_numpy(hm, device=dev), n_blk, dev, be)
    qdt = np.dtype(q.dtype)
    exact, safe, fspec = _exact_raw_cast(raw, qdt)
    if fspec is not None:
        fdt, fi = fspec
        if be.name == "jax":
            safe = _canonical_float_bits(np.where(exact, safe, np.zeros((), fdt)), fi)
            if qdt.kind == "c":
                import jax.numpy as jnp

                ri = _canonical_float_bits(
                    jnp.stack([q.real, q.imag], -1), fi, fdt, True
                )
                real = real & (ri[..., 1, None] == _float_neg_zero_spec(fdt)[1])
                q = ri[..., 0]
            else:
                q = _canonical_float_bits(q, fi, fdt, True)
        else:
            vals = safe.astype(qdt) if qdt.kind == "c" else safe
            safe = np.where(exact, vals, np.zeros((), qdt))
    cm = be.from_numpy(chain_mask & exact, device=dev)
    m = real & cm & (be.from_numpy(safe, device=dev) == q[..., None])
    return _traced_first_match(m, n_blk, dev, be)


def _atom_triples(
    pose_stack: PoseStack, atoms: Sequence[tuple[int, str, str, str]], single=False
) -> Array:
    be = backend_for_array(pose_stack.block_type_ind)
    bti = be.to_numpy(pose_stack.block_type_ind)

    def _one(pi, cid, rid, aid):
        blk = _block_for_residue_label(pose_stack, pi, cid, rid, bti_row=bti[pi])
        bt = pose_stack.packed_block_types.active_block_types[int(bti[pi, blk])]
        if aid not in bt.atom_to_idx:
            raise ValueError(
                f"residue type {bt.name} (chain {cid!r} residue {rid!r} in pose {pi}) has no atom {aid!r}"
            )
        return np.array([pi, blk, bt.atom_to_idx[aid]], np.int32)

    arr = np.stack([_one(*lbl) for lbl in atoms])
    out = arr[0] if single else arr
    return be.from_numpy(out, device=pose_stack.device, dtype=be.dtype("int32"))


def atom_for_residue_label(
    pose_stack: PoseStack, pose_ind: int, chain_id: str, res_id: str, atom_id: str
) -> Array:
    """``[pose, block, atom]`` triple for one atom addressed in PDB space."""
    return _atom_triples(pose_stack, ((pose_ind, chain_id, res_id, atom_id),), True)


def constraint_atoms_for_labels(
    pose_stack: PoseStack, atoms: Sequence[tuple[int, str, str, str]]
) -> Array:
    """``[len(atoms), 3]`` int32 atom indices for one constraint in PDB space."""
    if not 1 <= len(atoms) <= 4:
        raise ValueError(f"atoms must specify 1 to 4 atoms, got {len(atoms)}")
    return _atom_triples(pose_stack, atoms)


def get_torsion_names(pose_stack: PoseStack, pose: int, block: int) -> list[str]:
    """Names of the torsions defined on a block's type, in database order."""
    bts = pose_stack.packed_block_types.active_block_types
    return torsion_names_for_block(bts, pose_stack.block_type_ind, pose, block)


def get_named_torsions(
    pose_stack: PoseStack,
    poses: _IndexSelection = None,
    blocks: _IndexSelection = None,
    names: str | Iterable[str] | None = None,
    *,
    degrees: bool = True,
) -> float | dict[str, float] | list[list[dict[str, float]]]:
    """Measure named torsions on ``pose_stack``."""
    bti = to_numpy(pose_stack.block_type_ind)
    return named_torsions_from_pose(
        pose_stack, bti, poses, blocks, names, degrees, _measure_torsions
    )


def _torsion_requests(
    pose_stack: PoseStack, poses: Any, blocks: Any, names: Any
) -> list[Any]:
    bts = pose_stack.packed_block_types.active_block_types
    return torsion_requests(bts, pose_stack.block_type_ind, poses, blocks, names)


def _topo(ps: PoseStack):
    return (
        ps.block_type_ind,
        ps.block_coord_offset,
        ps.inter_residue_connections,
        ps.packed_block_types.atom_downstream_of_conn,
    )


def _resolve_uaid(pose_stack: PoseStack, pose: int, block: int, uaid: Any) -> int:
    """Flat ``(pose, atom)`` coordinate index for a uaid, or ``-1``."""
    return resolve_atom_id(
        pose, block, uaid, *_topo(pose_stack), pose_stack.max_n_pose_atoms
    )


def _measure_torsions(
    ps: PoseStack, requests: Sequence[Any], degrees: bool
) -> np.ndarray:
    if not requests:
        return np.empty(0, np.float64)
    be, bts = (
        backend_for_array(ps.coords),
        ps.packed_block_types.active_block_types,
    )
    inds = torsion_atom_indices(
        bts, requests, *map(be.to_numpy, _topo(ps)), ps.max_n_pose_atoms
    )
    return _measure_torsion_indices(ps, inds, degrees)


def _measure_torsion_indices(
    ps: PoseStack, inds: np.ndarray, degrees: bool
) -> np.ndarray:
    be, values = backend_for_array(ps.coords), np.full(len(inds), np.nan)
    ok = (inds != -1).all(axis=1)
    if ok.any():
        sel = be.from_numpy(inds[ok], device=ps.device, dtype=be.idx_dtype)
        pts = _take_axis0(ps.coords.reshape(-1, 3), sel.reshape(-1)).reshape(-1, 4, 3)
        res = be.coord_dihedrals(
            pts[:, 0], pts[:, 1], pts[:, 2], pts[:, 3], output_dtype=ps.coords.dtype
        )
        values[ok] = be.to_numpy(res).astype(np.float64).reshape(-1)
    return np.degrees(values) if degrees else values
