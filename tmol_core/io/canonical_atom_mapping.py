"""Mature canonical atom identities, validation and neutral-terminal mapping."""

from types import SimpleNamespace

import numpy


def _is_plain_native_unicode(arr: numpy.ndarray) -> bool:
    dt = arr.dtype
    return dt.kind == "U" and dt.fields is None and dt.subdtype is None and dt.isnative


def _pack_ascii_u64(arr: numpy.ndarray) -> numpy.ndarray | None:
    """Pack fixed-width native Unicode strings (<=8 Latin-1 chars) into uint64 keys."""
    if arr.ndim != 1 or not _is_plain_native_unicode(arr):
        return None
    width = arr.dtype.itemsize // 4
    if width == 0:
        return numpy.zeros(arr.shape[0], dtype=numpy.uint64)
    view = numpy.ascontiguousarray(arr).view(numpy.uint32).reshape(arr.shape[0], width)
    n_cols = min(width, 8)
    if (width > 8 and numpy.any(view[:, 8:] != 0)) or numpy.any(
        view[:, :n_cols] >= 256
    ):
        return None
    codes = view[:, 0].astype(numpy.uint64)
    for col in range(1, n_cols):
        codes |= view[:, col].astype(numpy.uint64) << numpy.uint64(8 * col)
    return codes


def _prepare_key_index(
    sorted_keys: list[str],
) -> tuple[numpy.ndarray, numpy.ndarray | None, numpy.ndarray | None]:
    keys_arr = numpy.array(sorted_keys, dtype=str)
    codes = _pack_ascii_u64(keys_arr) if sorted_keys else None
    if codes is None:
        return keys_arr, None, None
    order = numpy.argsort(codes)
    return keys_arr, codes[order], order


def _search_index(
    sorted_arr: numpy.ndarray, query: numpy.ndarray, order: numpy.ndarray | None = None
) -> numpy.ndarray:
    n_keys = len(sorted_arr)
    pos = numpy.searchsorted(sorted_arr, query)
    clipped = numpy.minimum(pos, n_keys - 1)
    found = (pos < n_keys) & (sorted_arr[clipped] == query)
    return numpy.where(found, pos if order is None else order[clipped], n_keys)


def _lookup_keys(
    keys_arr: numpy.ndarray,
    sorted_u64: numpy.ndarray | None,
    u64_order: numpy.ndarray | None,
    query: numpy.ndarray,
) -> numpy.ndarray:
    if not len(keys_arr):
        return numpy.zeros(len(query), dtype=numpy.intp)
    if sorted_u64 is not None and u64_order is not None:
        q_u64 = _pack_ascii_u64(query)
        if q_u64 is not None:
            return _search_index(sorted_u64, q_u64, u64_order)
    return _search_index(keys_arr, query)


_MAX_DENSE_LUT_CELLS = 256 * 256
_MAX_LUT_RESTYPES = 256
_MAX_LUT_ATOMS_PER_RES = 256
_MAX_FAST_STR_LEN = 16
_MAX_FAST_U_ITEMSIZE = _MAX_FAST_STR_LEN * 4
_PLAIN_RES_ID_KINDS = ("i", "u", "U", "S")


def _is_fast_key(value: object) -> bool:
    return (
        type(value) is str and len(value) <= _MAX_FAST_STR_LEN and "\x00" not in value
    )


def _build_call_lut(
    mapping_by_res: dict, uniq_res: list[str]
) -> (
    tuple[numpy.ndarray, numpy.ndarray | None, numpy.ndarray | None, numpy.ndarray]
    | None
):
    """Build a compact canonical-index LUT over only the residue types in this call."""
    n_res = len(uniq_res)
    if (
        type(mapping_by_res) is not dict
        or len(mapping_by_res) > _MAX_LUT_RESTYPES
        or n_res > _MAX_LUT_RESTYPES
        or any(type(k) is not str for k in mapping_by_res)
    ):
        return None
    atom_set: set[str] = set()
    res_mappings: list[dict | None] = []
    for rn in uniq_res:
        if not _is_fast_key(rn):
            return None
        if rn not in mapping_by_res:
            res_mappings.append(None)
            continue
        m = mapping_by_res[rn]
        if (
            type(m) is not dict
            or len(m) > _MAX_LUT_ATOMS_PER_RES
            or n_res * (len(m) + 1) > _MAX_DENSE_LUT_CELLS
        ):
            return None
        for ak in m:
            if not _is_fast_key(ak):
                return None
            atom_set.add(ak)
        if n_res * (len(atom_set) + 1) > _MAX_DENSE_LUT_CELLS:
            return None
        res_mappings.append(m)

    atom_key_list = sorted(atom_set)
    atom_to_col = {ak: col for col, ak in enumerate(atom_key_list)}
    lut = numpy.full((n_res, len(atom_key_list) + 1), -1, dtype=numpy.int64)
    for row, m in enumerate(res_mappings):
        if not m:
            continue
        for ak, raw_idx in m.items():
            if type(raw_idx) is not int or raw_idx >= 65536:
                return None
            if raw_idx >= 0:
                lut[row, atom_to_col[ak]] = raw_idx
    return (*_prepare_key_index(atom_key_list), lut)


def _has_duplicate_pairs(
    valid_res_inds: numpy.ndarray,
    valid_atom_inds: numpy.ndarray,
) -> bool:
    """Return True if any ``(res_idx, atom_idx)`` pair appears more than once."""
    if valid_res_inds.dtype.kind in ("i", "u"):
        rmin = int(valid_res_inds.min())
        rmax = int(valid_res_inds.max())
        stride = int(valid_atom_inds.max()) + 1
        span = rmax - rmin + 1
        if span * stride <= max(4 * valid_atom_inds.size, 65536):
            if valid_res_inds.dtype.kind == "u" and valid_res_inds.dtype.itemsize >= 8:
                res_off = (valid_res_inds - valid_res_inds.dtype.type(rmin)).astype(
                    numpy.intp
                )
            else:
                res_off = (
                    valid_res_inds.astype(numpy.int64, copy=False) - numpy.int64(rmin)
                ).astype(numpy.intp, copy=False)
            seen = numpy.zeros(span * stride, dtype=bool)
            seen[res_off * stride + valid_atom_inds.astype(numpy.intp, copy=False)] = (
                True
            )
            return int(numpy.count_nonzero(seen)) != valid_atom_inds.size

    order = numpy.lexsort((valid_atom_inds, valid_res_inds))
    s_res = valid_res_inds[order]
    s_at = valid_atom_inds[order]
    return bool(numpy.any((s_res[:-1] == s_res[1:]) & (s_at[:-1] == s_at[1:])))


def _raise_duplicate_atom(idx, resname, res_idx, atname):
    raise ValueError(
        f"Multiple input atoms map to canonical atom {idx} of "
        f"{resname} at residue index {res_idx} ({atname}). "
        "Resolve alternate locations and preserve residue identifiers "
        "and insertion codes before constructing a pose."
    )


def _raise_unmapped_heavy_atoms(unmapped):
    details = ", ".join(
        f"{resname} at residue index {res}: {name}"
        for res, resname, name in sorted(unmapped)
    )
    raise ValueError(
        "Heavy atoms are absent from the selected chemical definitions: "
        f"{details}. Supply a matching chemical definition or correct the "
        "input atom names; these atoms cannot be silently discarded."
    )


def _raise_first_duplicate(valid_atom_mask, cidx, res_inds_arr, res_arr, at_arr):
    seen_by_res: dict[int, int] = {}
    for i in numpy.flatnonzero(valid_atom_mask):
        res_idx, idx = int(res_inds_arr[i]), int(cidx[i])
        bit, mask = 1 << idx, seen_by_res.get(res_idx, 0)
        if mask & bit:
            _raise_duplicate_atom(idx, res_arr[i], res_idx, at_arr[i])
        seen_by_res[res_idx] = mask | bit


_UNSET = object()


def _to_list(arr):
    return arr.tolist() if isinstance(arr, numpy.ndarray) else arr


def _map_atoms_to_canonical_baseline(
    co, atom_res_inds, res_names, atom_names, elements, mapping_by_res=_UNSET
):
    """Exact baseline loop for non-standard dtypes, length mismatches, or huge LUTs."""
    valid = [False] * len(res_names)
    valid_inds: list[int] = []
    valid_append = valid_inds.append
    unmapped, elem_list = set(), None
    res_list, at_list, res_ind_list = (
        _to_list(res_names),
        _to_list(atom_names),
        _to_list(atom_res_inds),
    )
    if mapping_by_res is _UNSET:
        mapping_by_res = co.restypes_atom_index_mapping
    empty: dict = {}
    last_resname = last_res_idx = None
    mapping, cur_seen_mask, seen_by_res = empty, 0, {}

    for i, (resname, atname, res_idx) in enumerate(
        zip(res_list, at_list, res_ind_list)
    ):
        if resname != last_resname:
            last_resname = resname
            mapping = mapping_by_res.get(resname, empty)
        idx = mapping.get(atname, -1)
        if idx >= 0:
            if type(idx) is not int:
                idx = int(idx)
            if res_idx != last_res_idx:
                if last_res_idx is not None:
                    seen_by_res[last_res_idx] = cur_seen_mask
                last_res_idx, cur_seen_mask = res_idx, seen_by_res.get(res_idx, 0)
            bit = 1 << idx
            if cur_seen_mask & bit:
                _raise_duplicate_atom(idx, resname, res_idx, atname)
            cur_seen_mask |= bit
            valid[i] = True
            valid_append(idx)
        else:
            if elem_list is None:
                elem_list = _to_list(elements)
            if str(elem_list[i]).strip().upper() not in ("H", "D"):
                unmapped.add((int(res_idx), str(resname), str(atname)))

    if unmapped:
        _raise_unmapped_heavy_atoms(unmapped)

    valid_atom_mask = numpy.array(valid, dtype=bool)
    return (
        valid_atom_mask,
        numpy.array(valid_inds, dtype=numpy.int64),
        atom_res_inds[valid_atom_mask],
    )


def _is_native_valid_unicode(
    arr: numpy.ndarray, *, max_itemsize: int | None = None
) -> bool:
    return (
        _is_plain_native_unicode(arr)
        and arr.flags.c_contiguous
        and (max_itemsize is None or arr.dtype.itemsize <= max_itemsize)
        and (
            arr.dtype.itemsize == 0
            or arr.size == 0
            or int(arr.view(numpy.uint32).max()) <= 0x10FFFF
        )
    )


def _is_numpy_owned(arr: numpy.ndarray) -> bool:
    cur = arr
    while not cur.flags.owndata:
        base = cur.base
        if type(base) is not numpy.ndarray:
            return False
        cur = base
    return True


def _plain_mapping_dict(co) -> dict | None:
    from tmol_core.io.canonical_ordering import CanonicalOrdering

    co_type = type(co)
    if co_type is not CanonicalOrdering and co_type is not SimpleNamespace:
        return None
    co_dict = co.__dict__
    if (
        type(co_dict) is not dict
        or any(type(k) is not str for k in co_dict)
        or "restypes_atom_index_mapping" not in co_dict
    ):
        return None
    mapping = co_dict["restypes_atom_index_mapping"]
    return mapping if type(mapping) is dict else None


def map_atoms_to_canonical(co, atom_res_inds, res_names, atom_names, elements):
    """Map Biotite atom names to canonical ordering indices.

    Returns (valid_atom_mask, valid_atom_inds, valid_res_inds).
    """

    def baseline(m=_UNSET):
        return _map_atoms_to_canonical_baseline(
            co, atom_res_inds, res_names, atom_names, elements, m
        )

    if (
        type(atom_res_inds) is not numpy.ndarray
        or atom_res_inds.ndim != 1
        or atom_res_inds.dtype.kind not in ("i", "u")
        or type(res_names) is not numpy.ndarray
        or res_names.ndim != 1
        or not _is_native_valid_unicode(res_names, max_itemsize=_MAX_FAST_U_ITEMSIZE)
        or type(atom_names) is not numpy.ndarray
        or atom_names.ndim != 1
        or not _is_native_valid_unicode(atom_names, max_itemsize=_MAX_FAST_U_ITEMSIZE)
        or type(elements) is not numpy.ndarray
        or elements.ndim != 1
        or (
            elements.dtype.kind != "S"
            and not _is_native_valid_unicode(
                elements, max_itemsize=_MAX_FAST_U_ITEMSIZE
            )
        )
    ):
        return baseline()

    n_atoms = len(res_names)
    mapping_by_res = _plain_mapping_dict(co)
    if (
        n_atoms == 0
        or mapping_by_res is None
        or any(len(a) != n_atoms for a in (atom_names, atom_res_inds, elements))
    ):
        return baseline()

    run_starts = None
    if n_atoms > 1:
        change = numpy.empty(n_atoms, dtype=bool)
        change[0] = True
        change[1:] = res_names[1:] != res_names[:-1]
        run_starts = numpy.flatnonzero(change)

    res_to_row: dict[str, int] = {}
    uniq_res: list[str] = []
    run_ids_list: list[int] = []
    append_id = run_ids_list.append
    n_runs = n_atoms if run_starts is None else int(run_starts.size)
    for start in range(0, n_runs, 4096):
        sl = slice(start, start + 4096)
        chunk = (
            res_names[sl] if run_starts is None else res_names[run_starts[sl]]
        ).tolist()
        for rn in chunk:
            row = res_to_row.get(rn)
            if row is None:
                row = len(uniq_res)
                if row >= _MAX_LUT_RESTYPES:
                    del append_id, chunk, res_to_row, uniq_res, run_ids_list, run_starts
                    return baseline()
                res_to_row[rn] = row
                uniq_res.append(rn)
            append_id(row)

    built = _build_call_lut(mapping_by_res, uniq_res)
    if built is None:
        del append_id, res_to_row, uniq_res, run_ids_list, run_starts
        return baseline(mapping_by_res)
    atom_keys, atom_u64, atom_order, lut = built

    run_ids = numpy.array(run_ids_list, dtype=numpy.intp)
    if run_starts is not None:
        run_lens = numpy.empty(run_starts.size, dtype=numpy.intp)
        run_lens[:-1] = run_starts[1:] - run_starts[:-1]
        run_lens[-1] = n_atoms - run_starts[-1]
        res_ids = numpy.repeat(run_ids, run_lens)
    else:
        res_ids = run_ids

    cidx = lut[res_ids, _lookup_keys(atom_keys, atom_u64, atom_order, atom_names)]
    valid_atom_mask = cidx >= 0
    all_valid = bool(valid_atom_mask.all())
    valid_atom_inds = cidx if all_valid else cidx[valid_atom_mask]
    valid_res_inds_check = (
        atom_res_inds if all_valid else atom_res_inds[valid_atom_mask]
    )

    if valid_atom_inds.size > 1 and _has_duplicate_pairs(
        valid_res_inds_check, valid_atom_inds
    ):
        _raise_first_duplicate(
            valid_atom_mask, cidx, atom_res_inds, res_names, atom_names
        )

    if not all_valid:
        unmapped = {
            (int(atom_res_inds[i]), str(res_names[i]), str(atom_names[i]))
            for i in numpy.flatnonzero(~valid_atom_mask)
            if str(elements[i]).strip().upper() not in ("H", "D")
        }
        if unmapped:
            _raise_unmapped_heavy_atoms(unmapped)

    return (
        valid_atom_mask,
        valid_atom_inds,
        atom_res_inds.copy() if all_valid else valid_res_inds_check,
    )


def _map_neutral_terminal_hydrogens_baseline(
    co,
    atom_res_inds,
    res_names,
    atom_names,
    variants,
    valid_atom_mask,
    valid_atom_inds,
):
    """Exact baseline loop for masked, non-scalar, or non-standard inputs."""
    from tmol_core.chemical import NEUTRAL_TERMINUS_VAR_BASE

    neutral = variants >= NEUTRAL_TERMINUS_VAR_BASE
    if not numpy.any(neutral):
        return valid_atom_inds
    for atom in numpy.flatnonzero(neutral & (atom_names == "H")):
        mapping = co.restypes_atom_index_mapping[res_names[atom]]
        residue = atom_res_inds == atom_res_inds[atom]
        if (
            "H1" in mapping
            and valid_atom_mask[atom]
            and not numpy.any(residue & (atom_names == "H1"))
        ):
            pos = int(numpy.count_nonzero(valid_atom_mask[:atom]))
            valid_atom_inds[pos] = mapping["H1"]
    return valid_atom_inds


def map_neutral_terminal_hydrogens(
    co,
    atom_res_inds,
    res_names,
    atom_names,
    variants,
    valid_atom_mask,
    valid_atom_inds,
):
    """Map supplied CCD H into neutral amino H1 unless H1 was supplied itself."""
    from tmol_core.chemical import NEUTRAL_TERMINUS_VAR_BASE

    inputs = (atom_res_inds, res_names, atom_names, variants, valid_atom_mask)

    def fallback():
        return _map_neutral_terminal_hydrogens_baseline(co, *inputs, valid_atom_inds)

    if not (
        type(atom_res_inds) is numpy.ndarray
        and type(res_names) is numpy.ndarray
        and type(atom_names) is numpy.ndarray
        and type(variants) is numpy.ndarray
        and type(valid_atom_mask) is numpy.ndarray
        and type(valid_atom_inds) is numpy.ndarray
        and atom_res_inds.ndim == 1
        and res_names.shape == atom_res_inds.shape
        and atom_names.shape == atom_res_inds.shape
        and valid_atom_mask.shape == atom_res_inds.shape
        and valid_atom_inds.ndim == 1
        and variants.ndim <= 1
        and (
            variants.ndim == 0
            or variants.size == 1
            or variants.shape == atom_res_inds.shape
        )
        and atom_res_inds.dtype.kind in _PLAIN_RES_ID_KINDS
        and atom_res_inds.dtype.itemsize <= _MAX_FAST_U_ITEMSIZE
        and (atom_res_inds.dtype.kind != "U" or _is_native_valid_unicode(atom_res_inds))
        and _is_native_valid_unicode(res_names, max_itemsize=_MAX_FAST_U_ITEMSIZE)
        and _is_native_valid_unicode(atom_names, max_itemsize=_MAX_FAST_U_ITEMSIZE)
        and variants.dtype.kind in ("i", "u", "f", "b")
        and valid_atom_mask.dtype.kind in ("b", "i", "u")
        and valid_atom_inds.dtype.kind in ("i", "u", "b")
        and _is_numpy_owned(valid_atom_inds)
        and all(
            _is_numpy_owned(arr) and not numpy.may_share_memory(valid_atom_inds, arr)
            for arr in inputs
        )
    ):
        return fallback()

    neutral = variants >= NEUTRAL_TERMINUS_VAR_BASE
    if not numpy.any(neutral):
        return valid_atom_inds

    if neutral.ndim == 0 or neutral.size == 1:
        candidates = numpy.flatnonzero(atom_names == "H")
    else:
        neutral_atoms = numpy.flatnonzero(neutral)
        candidates = neutral_atoms[atom_names[neutral_atoms] == "H"]
    if not candidates.size:
        return valid_atom_inds

    mapping_by_res = _plain_mapping_dict(co)
    if mapping_by_res is None or any(type(k) is not str for k in mapping_by_res):
        return fallback()

    validated_inner: dict[str, int | None] = {}
    cand_h1: list[int | None] = []
    for rn in res_names[candidates].tolist():
        if rn not in validated_inner:
            if rn not in mapping_by_res:
                return fallback()
            mapping = mapping_by_res[rn]
            if type(mapping) is not dict or any(type(ak) is not str for ak in mapping):
                return fallback()
            h1_val = mapping.get("H1")
            if "H1" in mapping and type(h1_val) is not int:
                return fallback()
            validated_inner[rn] = h1_val if "H1" in mapping else None
        cand_h1.append(validated_inner[rn])

    valid_mask_arr = numpy.asarray(valid_atom_mask, dtype=bool)
    valid_pos = numpy.cumsum(valid_mask_arr, dtype=numpy.intp) - 1
    is_sorted = atom_res_inds.size <= 1 or bool(
        numpy.all(atom_res_inds[:-1] <= atom_res_inds[1:])
    )
    if is_sorted:
        cand_res = atom_res_inds[candidates]
        starts = numpy.searchsorted(atom_res_inds, cand_res, side="left")
        stops = numpy.searchsorted(atom_res_inds, cand_res, side="right")
        h1_res = None
    else:
        starts = stops = None
        h1_res = set(atom_res_inds[atom_names == "H1"].tolist())

    for idx_i, atom in enumerate(candidates):
        h1_val = cand_h1[idx_i]
        if h1_val is None or not valid_mask_arr[atom]:
            continue
        has_h1 = (
            bool(numpy.any(atom_names[starts[idx_i] : stops[idx_i]] == "H1"))
            if is_sorted
            else atom_res_inds[atom] in h1_res
        )
        if not has_h1:
            valid_atom_inds[int(valid_pos[atom])] = h1_val
    return valid_atom_inds
