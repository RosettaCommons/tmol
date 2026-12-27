"""Read-only PoseStack queries: sequence, masks, PDB labels, and named torsions."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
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
_FLOAT_UINT_DTYPES = {
    1: np.dtype(np.uint8),
    2: np.dtype(np.uint16),
    4: np.dtype(np.uint32),
    8: np.dtype(np.uint64),
}


def _is_scalar(x: Any) -> bool:
    return isinstance(x, (int, np.integer, str))


def _as_list(x: Any, default: Any) -> list[Any]:
    return list(default) if x is None else ([x] if _is_scalar(x) else list(x))


def torsion_requests(
    active_types, block_type_ind, poses=None, blocks=None, names=None
):  # noqa: C901
    """Expand a selection into ``(pose, block, torsion index, name)`` tuples."""
    bti = to_numpy(block_type_ind)
    n_poses, max_n_blocks = bti.shape
    pose_list = _as_list(poses, range(n_poses))
    block_list = _as_list(blocks, range(max_n_blocks))
    name_list = None if names is None else _as_list(names, ())

    paired = (
        poses is not None
        and blocks is not None
        and not _is_scalar(poses)
        and not _is_scalar(blocks)
    )
    if paired:
        if len(pose_list) != len(block_list):
            raise ValueError("poses and blocks must be the same length")
        pairs = list(zip(pose_list, block_list))
    else:
        pairs = [(p, b) for p in pose_list for b in block_list]
    if not pairs:
        return []
    paired_names = (
        name_list
        if name_list is not None and len(name_list) == len(pairs) > 1
        else None
    )

    if len(pairs) == 1:
        bt_inds = [int(bti[pairs[0]])]
    elif paired:
        bt_inds = bti[
            np.asarray(pose_list, dtype=np.intp), np.asarray(block_list, dtype=np.intp)
        ].tolist()
    elif poses is None and blocks is None:
        bt_inds = bti.ravel().tolist()
    else:
        bt_inds = (
            bti[
                np.ix_(
                    np.asarray(pose_list, dtype=np.intp),
                    np.asarray(block_list, dtype=np.intp),
                )
            ]
            .ravel()
            .tolist()
        )
    requests = []
    append = requests.append
    cache: dict[int, tuple[Any, tuple[tuple[int, str], ...]]] = {}

    def _entry(bt_ind: int):
        hit = cache.get(bt_ind)
        if hit is None:
            bt = active_types[bt_ind]
            tor_inds = getattr(bt, "torsion_to_tidx", None)
            if tor_inds is None:
                tor_inds = {tor.name: j for j, tor in enumerate(bt.torsions)}
            hit = cache[bt_ind] = (
                tor_inds,
                tuple((j, name) for name, j in tor_inds.items()),
            )
        return hit

    for i, ((pose, block), bt_ind) in enumerate(zip(pairs, bt_inds)):
        if bt_ind == -1:
            if blocks is None:
                continue
            raise ValueError(f"block {block} of pose {pose} is not a real block")
        tor_inds, all_tors = _entry(bt_ind)
        if name_list is None:
            for tidx, name in all_tors:
                append((pose, block, tidx, name))
            continue
        for name in (paired_names[i],) if paired_names is not None else name_list:
            tidx = tor_inds.get(name)
            if tidx is None:
                if blocks is None:
                    continue
                raise ValueError(
                    f"block type {active_types[bt_ind].name} has no torsion {name!r}"
                )
            append((pose, block, tidx, name))
    return requests


def torsion_names_for_block(active_types, block_type_ind, pose: int, block: int):
    bt_ind = int(block_type_ind[pose, block])
    if bt_ind == -1:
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
    reqs = torsion_requests(
        pose_stack.packed_block_types.active_block_types,
        block_type_ind_host,
        poses,
        blocks,
        names,
    )
    vals = measure_fn(pose_stack, reqs, degrees)
    return format_named_torsions(
        reqs, vals, block_type_ind_host.shape, poses, blocks, names
    )


def get_sequence(pose_stack: PoseStack, pose: int = 0) -> str:
    """One-letter sequence of one pose's real (non-padding) blocks."""
    row = backend_for_array(pose_stack.block_type_ind).to_numpy(
        pose_stack.block_type_ind[pose]
    )
    types = pose_stack.packed_block_types.active_block_types
    return "".join(_three2one(types[int(i)].name3) or "X" for i in row if i >= 0)


def _type_mask(pose_stack: PoseStack, flags: Sequence[bool]) -> Array:
    backend = backend_for_array(pose_stack.block_type_ind)
    table = backend.from_numpy(
        np.asarray(flags, dtype=bool),
        device=pose_stack.device,
        dtype=backend.dtype("bool"),
    )
    bti = pose_stack.block_type_ind
    safe = backend.cast(backend.clip_min(bti, 0), backend.idx_dtype)
    return (bti >= 0) & table[safe]


def get_ligand_mask(pose_stack: PoseStack) -> Array:
    """Boolean mask shaped ``[n_poses, max_n_blocks]`` for non-polymer blocks."""
    return _type_mask(
        pose_stack,
        [
            not bt.properties.polymer.is_polymer
            for bt in pose_stack.packed_block_types.active_block_types
        ],
    )


def get_polymer_type_mask(pose_stack: PoseStack, polymer_type: str | None) -> Array:
    """Boolean mask shaped ``[n_poses, max_n_blocks]`` matching ``polymer_type``."""
    return _type_mask(
        pose_stack,
        [
            bt.properties.polymer.polymer_type == polymer_type
            for bt in pose_stack.packed_block_types.active_block_types
        ],
    )


def metal_blocks(pose_stack: PoseStack, pose: int) -> list[int]:
    """Indices of the blocks in one pose that carry metal sites."""
    types = pose_stack.packed_block_types.active_block_types
    if not any(bt.metal_sites for bt in types):
        return []
    row = backend_for_array(pose_stack.block_type_ind).to_numpy(
        pose_stack.block_type_ind[pose]
    )
    return [b for b, i in enumerate(row) if i >= 0 and types[int(i)].metal_sites]


def residue_label(pose_stack: PoseStack, pose: int, block: int) -> str:
    """``"chain resnum name3"`` for one block."""
    pdb = pose_stack.pdb_info
    bt = pose_stack.block_type(pose, block)
    return f"{pdb.chain_labels[pose, block]} {int(pdb.residue_labels[pose, block])} {bt.name3}"


def atom_label(pose_stack: PoseStack, pose: int, atom: int) -> str:
    """``"chain resnum name3 atom"`` for a per-pose atom index."""
    backend = backend_for_array(pose_stack.block_type_ind)
    row = backend.to_numpy(pose_stack.block_type_ind[pose])
    offsets = backend.to_numpy(pose_stack.block_coord_offset[pose])
    block = int(np.flatnonzero((offsets <= atom) & (row >= 0))[-1])
    bt = pose_stack.packed_block_types.active_block_types[int(row[block])]
    name = bt.atoms[atom - int(offsets[block])].name
    return f"{residue_label(pose_stack, pose, block)} {name}"


def _selection_range(field, numbers, codes=None):
    """Match an inclusive pose range or an author residue range with insertions."""
    negate = field.startswith("~")
    spec = field.removeprefix("~")
    if spec == "*":
        return np.full(numbers.shape, not negate, dtype=bool)
    if codes is None:
        low, dash, high = spec.partition("-")
        high = high if dash else low
        if not low.isdecimal() or not high.isdecimal():
            raise ValueError(f"invalid poses field: {field!r}")
        selected = (numbers >= int(low)) & (numbers <= int(high))
    else:
        match = _RESIDUE_RANGE.fullmatch(spec)
        if not match:
            raise ValueError(f"invalid residues field: {field!r}")
        # Author IDs sort as 12, 12A, 12B, 13. A bare 12 excludes its insertions.
        first = int(match["n1"])
        last = first if match["n2"] is None else int(match["n2"])
        i1 = match["i1"]
        i2 = i1 if match["n2"] is None else match["i2"]
        selected = ((numbers > first) | ((numbers == first) & (codes >= i1))) & (
            (numbers < last) | ((numbers == last) & (codes <= i2))
        )
    return ~selected if negate else selected


def _selection_chains(field, labels):
    negate = field.startswith("~")
    chains = field.removeprefix("~")
    if chains == "*":
        return np.full(labels.shape, not negate, dtype=bool)
    if not chains.isascii() or not chains.isalnum():
        raise ValueError(f"invalid chains field: {field!r}")
    selected = labels == chains if len(chains) == 1 else np.isin(labels, list(chains))
    return ~selected if negate else selected


def select_blocks_from_pose_stack(
    pose_stack: PoseStack, selection_string: str
) -> Array:
    """Select real blocks by pose index, PDB chain and author residue number.

    Each clause is ``[poses,chains,residues]``. Join clauses with commas for
    their union. In any field, ``*`` means all and ``~`` negates a selection.
    Pose indices start at zero. Pose and residue ranges include both ends.

    For example, ``[0,AB,5],[1,~C,10-20]`` selects residue 5 on chains A
    and B of pose 0 and residues 10 through 20 outside chain C of pose 1.
    A bare residue number excludes insertions. The range ``12-12B`` includes
    12, 12A and 12B, while ``12-13`` includes all insertions between 12 and 13.

    The Boolean result has shape ``[n_poses, max_n_blocks]`` on the pose device.
    """
    stripped = selection_string.strip()
    if not _SELECTION_STRING.fullmatch(stripped):
        raise ValueError(f"invalid selection string: {selection_string!r}")

    pdb = pose_stack.pdb_info
    mask = np.zeros((pose_stack.n_poses, pose_stack.max_n_blocks), dtype=bool)
    for clause in _SELECTION_CLAUSE.findall(stripped):
        fields = clause.split(",")
        if len(fields) != 3:
            raise ValueError(
                f"selection clause must have 3 comma-separated fields "
                f"(poses, chains, residues): {clause!r}"
            )
        poses, chains, residues = map(str.strip, fields)
        rows = slice(None)
        if poses != "*":
            rows = _selection_range(poses, np.arange(pose_stack.n_poses))
            if not rows.any():
                continue
        mask[rows] |= _selection_chains(
            chains, pdb.chain_labels[rows]
        ) & _selection_range(
            residues, pdb.residue_labels[rows], pdb.residue_insertion_codes[rows]
        )

    # PDB labels live on the host. Exclude padding on device to avoid a readback.
    types = pose_stack.block_type_ind
    backend = backend_for_array(types)
    return backend.from_numpy(mask, device=pose_stack.device) & (types >= 0)


def _host_np(arr: Any, backend) -> np.ndarray:
    """Read a concrete array on host without tracing concrete JAX arrays."""
    return np.asarray(arr) if backend.name == "jax" else backend.to_numpy(arr)


def _num_info(dt: np.dtype, kind: str):
    """Return integer (``'i'``) or floating (``'f'``) info for NumPy and ml_dtypes."""
    if dt.kind in ("i", "u") if kind == "i" else dt.kind == "f":
        try:
            return (np.iinfo if kind == "i" else np.finfo)(dt)
        except ValueError:
            pass
    if dt.kind == "V" or (kind == "f" and dt.kind == "f"):
        try:
            import ml_dtypes

            return (ml_dtypes.iinfo if kind == "i" else ml_dtypes.finfo)(dt)
        except (ImportError, ValueError, TypeError):
            return None
    return None


def _in_int_range(arr: np.ndarray, info) -> np.ndarray:
    """Exact elementwise range check before casting an integer array."""
    lo, hi = int(info.min), int(info.max)
    if arr.dtype.kind == "u":
        if hi < 0:
            return np.zeros(arr.shape, dtype=bool)
        return (arr >= np.uint64(max(0, lo))) & (arr <= np.uint64(hi))
    if arr.dtype.kind == "i":
        if lo >= 0:
            nonneg = arr >= 0
            return nonneg if hi >= np.iinfo(np.int64).max else nonneg & (arr <= hi)
        return (arr >= lo) & (arr <= hi)
    return np.ones(arr.shape, dtype=bool)


def _exact_int_equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Exact equality between integer arrays without uint64/int64 float promotion."""
    if a.dtype.kind == "V":
        a = a.astype(np.int64)
    if b.dtype.kind == "V":
        b = b.astype(np.int64)
    if {a.dtype.kind, b.dtype.kind} == {"u", "i"}:
        u, s = (a, b) if a.dtype.kind == "u" else (b, a)
        return (s >= 0) & (u == np.where(s >= 0, s, 0).astype(np.uint64))
    return a == b


def _float_neg_zero_spec(float_dtype: np.dtype):
    udt = _FLOAT_UINT_DTYPES.get(np.dtype(float_dtype).itemsize)
    if udt is None:
        raise TypeError(f"unsupported floating dtype width: {float_dtype}")
    pz, nz = np.asarray(0.0, dtype=float_dtype), np.asarray(-0.0, dtype=float_dtype)
    pz_bits, nz_bits = udt.type(pz.view(udt).item()), udt.type(nz.view(udt).item())
    has_neg_zero = bool(nz_bits != pz_bits and np.isfinite(nz.astype(np.float64)))
    return udt, pz_bits, nz_bits, has_neg_zero


def _canonical_float_bits(
    arr: Any, finfo, *, float_dtype: np.dtype | None = None, is_jax: bool = False
) -> Any:
    """Bitwise float representation with -0.0 canonicalized to +0.0 (DAZ-safe)."""
    if is_jax:
        import jax
        import jax.numpy as jnp

        xp, dt = jnp, float_dtype
    else:
        xp, dt = np, arr.dtype
    if getattr(finfo, "bits", 8) < 8:
        arr, dt = arr.astype(xp.float32), np.dtype(np.float32)
    udt, pz_bits, nz_bits, has_neg_zero = _float_neg_zero_spec(dt)
    bits = (
        jax.lax.bitcast_convert_type(arr, udt)
        if is_jax
        else np.ascontiguousarray(arr).view(udt)
    )
    return xp.where(bits == nz_bits, pz_bits, bits) if has_neg_zero else bits


def _exact_float_cast(
    raw_labels: np.ndarray, float_dtype: np.dtype, finfo
) -> tuple[np.ndarray, np.ndarray]:
    """Cast integer labels to float_dtype and flag exact round-trip entries."""
    f64_raw = raw_labels.astype(np.float64)
    in_f = (f64_raw >= float(finfo.min)) & (f64_raw <= float(finfo.max))
    cast_f = np.where(in_f, raw_labels, 0).astype(float_dtype)
    f64 = cast_f.astype(np.float64)
    lo, hi, rt_dt = (
        (0.0, 18446744073709551616.0, np.uint64)
        if raw_labels.dtype.kind == "u"
        else (-9223372036854775808.0, 9223372036854775808.0, np.int64)
    )
    in_bounds = in_f & np.isfinite(f64) & (f64 >= lo) & (f64 < hi)
    rt = np.where(in_bounds, f64, 0.0).astype(rt_dt)
    return in_bounds & (rt == raw_labels), cast_f


def _real_float_dtype(dt: np.dtype) -> tuple[np.dtype, Any]:
    real_dt = np.empty((), dtype=dt).real.dtype if dt.kind == "c" else dt
    return real_dt, _num_info(real_dt, "f")


def _prepare_traced_labels(
    raw_labels: np.ndarray, q_dtype: np.dtype
) -> tuple[np.ndarray, np.ndarray]:
    """Project integer host labels into q_dtype with an exact-representability mask."""
    if q_dtype.kind == "b":
        exact = (raw_labels == 0) | (raw_labels == 1)
        return exact, np.where(exact, raw_labels, 0).astype(np.bool_)
    if (iinfo := _num_info(q_dtype, "i")) is not None:
        exact = _in_int_range(raw_labels, iinfo)
        return exact, np.where(exact, raw_labels, 0).astype(q_dtype)
    fdt, finfo = _real_float_dtype(q_dtype)
    if finfo is not None:
        exact, cast_f = _exact_float_cast(raw_labels, fdt, finfo)
        vals = cast_f.astype(q_dtype) if q_dtype.kind == "c" else cast_f
        return exact, np.where(exact, vals, np.zeros((), dtype=q_dtype))
    raise TypeError(f"unsupported residue_numbers dtype: {q_dtype}")


def _exact_label_equal(raw_labels: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exact equality between integer host labels and any numeric query dtype."""
    q_dtype = q.dtype
    if q_dtype.kind == "b":
        exact = (raw_labels == 0) | (raw_labels == 1)
        return exact & (np.where(exact, raw_labels, 0).astype(np.bool_) == q)
    if _num_info(q_dtype, "i") is not None:
        return _exact_int_equal(raw_labels, q)
    fdt, finfo = _real_float_dtype(q_dtype)
    if finfo is not None:
        exact, cast_f = _exact_float_cast(raw_labels, fdt, finfo)
        q_real = q.real if q_dtype.kind == "c" else q
        eq = exact & (
            _canonical_float_bits(cast_f, finfo) == _canonical_float_bits(q_real, finfo)
        )
        if q_dtype.kind == "c":
            _, pz_bits, _, _ = _float_neg_zero_spec(fdt)
            eq = eq & (_canonical_float_bits(q.imag, finfo) == pz_bits)
        return eq
    raise TypeError(f"unsupported residue_numbers dtype: {q_dtype}")


def _traced_first_match(matches: Array, n_blocks: int, device, backend) -> Array:
    def to_idx(x):
        return backend.from_numpy(
            np.asarray(x, dtype=np.int32), device=device, dtype=backend.idx_dtype
        )

    sentinel = to_idx(n_blocks)
    first = backend.amin(
        backend.where(matches, to_idx(np.arange(n_blocks)), sentinel), -1
    )
    return backend.where(first < sentinel, first, to_idx(-1))


def _bti_row(types: Array, pose_index: int, backend) -> np.ndarray:
    return (
        np.asarray(types)[pose_index]
        if backend.name == "jax"
        else backend.to_numpy(types[pose_index])
    )


def _block_for_residue_label(
    pose_stack: PoseStack,
    pose_index: int,
    chain: str,
    residue_id: str,
    *,
    bti_row: np.ndarray | None = None,
) -> int:
    match = _RESIDUE_ID.fullmatch(residue_id)
    if not match:
        raise ValueError(f"invalid residue id: {residue_id!r}")
    pdb = pose_stack.pdb_info
    mask = (
        (pdb.chain_labels[pose_index] == chain)
        & (pdb.residue_labels[pose_index] == int(match.group("number")))
        & (pdb.residue_insertion_codes[pose_index] == match.group("insertion_code"))
    )
    if bti_row is None:
        types = pose_stack.block_type_ind
        backend = backend_for_array(types)
        if backend.is_tracer(types):
            raise ValueError(
                "block_for_residue_label requires a concrete block_type_ind "
                "(cannot validate padding on a traced PoseStack under jax.jit); "
                "resolve scalar block indices outside jit, close over a concrete "
                "PoseStack, or use blocks_for_residue_labels"
            )
        bti_row = _bti_row(types, pose_index, backend)
    matches = np.flatnonzero(mask & (bti_row >= 0))
    if not len(matches):
        raise ValueError(
            f"no block found for chain {chain!r} residue {residue_id!r} in pose {pose_index}"
        )
    return int(matches[0])


def block_for_residue_label(
    pose_stack: PoseStack, pose_index: int, chain: str, residue_id: str
) -> int:
    """Block index of one ``(chain, author residue label)``.

    Requires a concrete ``pose_stack.block_type_ind``; use
    :func:`blocks_for_residue_labels` for traced poses inside ``jax.jit``.
    """
    return _block_for_residue_label(pose_stack, pose_index, chain, residue_id)


def blocks_for_residue_labels(
    pose_stack: PoseStack, pose_index: int, chain: str, residue_numbers: Array
) -> Array:
    """Block index of each ``(chain, author residue number)`` label in a batch."""
    types = pose_stack.block_type_ind
    backend = backend_for_array(types)
    dev = pose_stack.device
    pdb = pose_stack.pdb_info
    chain_mask = pdb.chain_labels[pose_index] == chain
    raw_labels = np.asarray(pdb.residue_labels[pose_index])
    types_traced = backend.is_tracer(types)
    nums_traced = backend.is_tracer(residue_numbers)
    if not (types_traced or nums_traced):
        bti_row = _bti_row(types, pose_index, backend)
        q_np = _host_np(residue_numbers, backend)
        matches = (
            (bti_row >= 0)
            & _exact_label_equal(raw_labels, q_np[..., None])
            & chain_mask
        )
        blocks = np.where(matches.any(axis=-1), matches.argmax(axis=-1), -1)
        return backend.from_numpy(blocks, device=dev, dtype=backend.idx_dtype)

    n_blocks = int(types.shape[1])
    res_nums = (
        backend.from_numpy(residue_numbers, device=dev)
        if nums_traced
        else _host_np(residue_numbers, backend)
    )
    if n_blocks == 0:
        return backend.from_numpy(
            np.full(res_nums.shape, -1, dtype=np.int32),
            device=dev,
            dtype=backend.idx_dtype,
        )
    real = types[pose_index] >= 0
    if not nums_traced:
        host_matches = chain_mask & _exact_label_equal(raw_labels, res_nums[..., None])
        matches = real & backend.from_numpy(host_matches, device=dev)
        return _traced_first_match(matches, n_blocks, dev, backend)

    q_dtype = np.dtype(res_nums.dtype)
    fdt, fi = _real_float_dtype(q_dtype)
    if backend.name == "jax" and fi is not None:
        exact, cast_f = _exact_float_cast(raw_labels, fdt, fi)
        label_bits = _canonical_float_bits(
            np.where(exact, cast_f, np.zeros((), dtype=fdt)), fi
        )
        labels = backend.from_numpy(label_bits, device=dev)
        chain_ok = backend.from_numpy(chain_mask & exact, device=dev)
        if q_dtype.kind == "c":
            import jax.numpy as jnp

            ri_bits = _canonical_float_bits(
                jnp.stack([res_nums.real, res_nums.imag], axis=-1),
                fi,
                float_dtype=fdt,
                is_jax=True,
            )
            _, pz_bits, _, _ = _float_neg_zero_spec(fdt)
            matches = (
                real
                & chain_ok
                & (labels == ri_bits[..., 0][..., None])
                & (ri_bits[..., 1][..., None] == pz_bits)
            )
        else:
            q_bits = _canonical_float_bits(res_nums, fi, float_dtype=fdt, is_jax=True)
            matches = real & chain_ok & (labels == q_bits[..., None])
    else:
        exact, safe_labels = _prepare_traced_labels(raw_labels, q_dtype)
        matches = (
            real
            & backend.from_numpy(chain_mask & exact, device=dev)
            & (backend.from_numpy(safe_labels, device=dev) == res_nums[..., None])
        )
    return _traced_first_match(matches, n_blocks, dev, backend)


def _atom_triple_np(
    pose_stack: PoseStack,
    bti_np: np.ndarray,
    pose_ind: int,
    chain_id: str,
    res_id: str,
    atom_id: str,
) -> np.ndarray:
    block = _block_for_residue_label(
        pose_stack, pose_ind, chain_id, res_id, bti_row=bti_np[pose_ind]
    )
    bt = pose_stack.packed_block_types.active_block_types[int(bti_np[pose_ind, block])]
    if atom_id not in bt.atom_to_idx:
        raise ValueError(
            f"residue type {bt.name} (chain {chain_id!r} residue {res_id!r} "
            f"in pose {pose_ind}) has no atom {atom_id!r}"
        )
    return np.array([pose_ind, block, bt.atom_to_idx[atom_id]], dtype=np.int32)


def atom_for_residue_label(
    pose_stack: PoseStack, pose_ind: int, chain_id: str, res_id: str, atom_id: str
) -> Array:
    """``[pose, block, atom]`` triple for one atom addressed in PDB space."""
    backend = backend_for_array(pose_stack.block_type_ind)
    triple = _atom_triple_np(
        pose_stack,
        backend.to_numpy(pose_stack.block_type_ind),
        pose_ind,
        chain_id,
        res_id,
        atom_id,
    )
    return backend.from_numpy(
        triple, device=pose_stack.device, dtype=backend.dtype("int32")
    )


def constraint_atoms_for_labels(
    pose_stack: PoseStack, atoms: Sequence[tuple[int, str, str, str]]
) -> Array:
    """``[len(atoms), 3]`` int32 atom indices for one constraint in PDB space."""
    if not 1 <= len(atoms) <= 4:
        raise ValueError(f"atoms must specify 1 to 4 atoms, got {len(atoms)}")
    backend = backend_for_array(pose_stack.block_type_ind)
    bti_np = backend.to_numpy(pose_stack.block_type_ind)
    indices = np.stack([_atom_triple_np(pose_stack, bti_np, *lbl) for lbl in atoms])
    return backend.from_numpy(
        indices, device=pose_stack.device, dtype=backend.dtype("int32")
    )


def get_torsion_names(pose_stack: PoseStack, pose: int, block: int) -> list[str]:
    """Names of the torsions defined on a block's type, in database order."""
    return torsion_names_for_block(
        pose_stack.packed_block_types.active_block_types,
        pose_stack.block_type_ind,
        pose,
        block,
    )


def get_named_torsions(
    pose_stack: PoseStack,
    poses: _IndexSelection = None,
    blocks: _IndexSelection = None,
    names: str | Iterable[str] | None = None,
    *,
    degrees: bool = True,
) -> float | dict[str, float] | list[list[dict[str, float]]]:
    """Measure named torsions on ``pose_stack``."""
    bti_np = backend_for_array(pose_stack.block_type_ind).to_numpy(
        pose_stack.block_type_ind
    )
    return named_torsions_from_pose(
        pose_stack, bti_np, poses, blocks, names, degrees, _measure_torsions
    )


def _torsion_requests(
    pose_stack: PoseStack, poses: Any, blocks: Any, names: Any
) -> list[Any]:
    return torsion_requests(
        pose_stack.packed_block_types.active_block_types,
        backend_for_array(pose_stack.block_type_ind).to_numpy(
            pose_stack.block_type_ind
        ),
        poses,
        blocks,
        names,
    )


def _resolve_uaid(pose_stack: PoseStack, pose: int, block: int, uaid: Any) -> int:
    """Flat ``(pose, atom)`` coordinate index for a uaid, or ``-1``."""
    return resolve_atom_id(
        pose,
        block,
        uaid,
        pose_stack.block_type_ind,
        pose_stack.block_coord_offset,
        pose_stack.inter_residue_connections,
        pose_stack.packed_block_types.atom_downstream_of_conn,
        pose_stack.max_n_pose_atoms,
    )


def _measure_torsions(
    pose_stack: PoseStack, requests: Sequence[Any], degrees: bool
) -> np.ndarray:
    if not requests:
        return np.empty(0, dtype=np.float64)
    backend = backend_for_array(pose_stack.coords)
    pbt = pose_stack.packed_block_types
    inds = torsion_atom_indices(
        pbt.active_block_types,
        requests,
        backend.to_numpy(pose_stack.block_type_ind),
        backend.to_numpy(pose_stack.block_coord_offset),
        backend.to_numpy(pose_stack.inter_residue_connections),
        backend.to_numpy(pbt.atom_downstream_of_conn),
        pose_stack.max_n_pose_atoms,
    )
    return _measure_torsion_indices(pose_stack, inds, degrees)


def _measure_torsion_indices(
    pose_stack: PoseStack, inds: np.ndarray, degrees: bool
) -> np.ndarray:
    backend = backend_for_array(pose_stack.coords)
    values = np.full(len(inds), np.nan)
    ok = (inds != -1).all(axis=1)
    if ok.any():
        flat = pose_stack.coords.reshape(-1, 3)
        sel = backend.from_numpy(
            inds[ok], device=pose_stack.device, dtype=backend.idx_dtype
        )
        measured = backend.coord_dihedrals(
            _take_axis0(flat, sel[:, 0]),
            _take_axis0(flat, sel[:, 1]),
            _take_axis0(flat, sel[:, 2]),
            _take_axis0(flat, sel[:, 3]),
            output_dtype=pose_stack.coords.dtype,
        )
        values[ok] = backend.to_numpy(measured).astype(np.float64).reshape(-1)
    return np.degrees(values) if degrees else values
