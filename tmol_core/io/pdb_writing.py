"""Shared NumPy PDB atom-record extraction and formatting for Torch and JAX."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, TextIO, Union

import numpy as np

from tmol_core.io.pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY

ATOM_RECORD_DTYPE = np.dtype(
    [
        ("record_name", str, 6),
        ("modeli", int),
        ("chaini", int),
        ("resi", int),
        ("atomi", int),
        ("model", str, 64),
        ("chain", str, 4),
        ("resn", str, 3),
        ("atomn", str, 4),
        ("x", float),
        ("y", float),
        ("z", float),
        ("location", str, 1),
        ("insert", str, 1),
        ("occupancy", float),
        ("b", float),
    ]
)


def _atom_record_dtype(chain_width: int = 4) -> np.dtype:
    width = max(4, int(chain_width))
    if width == 4:
        return ATOM_RECORD_DTYPE
    return np.dtype(
        [
            (
                ("chain", str, width)
                if name == "chain"
                else (name, ATOM_RECORD_DTYPE.fields[name][0])
            )
            for name in ATOM_RECORD_DTYPE.names
        ]
    )


def format_atom_name(name: str) -> str:
    name = name.strip()
    if not name:
        return "    "
    return f" {name:<3}" if name[0] in "HCNOS" and len(name) < 4 else f"{name:<4}"


def default_chain_labels(max_n_chains: int) -> np.ndarray:
    assert max_n_chains <= 26 * 27
    return np.array(
        [
            chr(i + 65) if i < 26 else chr(i // 26 + 64) + chr(i % 26 + 65)
            for i in range(max_n_chains)
        ],
        dtype=object,
    )


def _lookup_2d(table, p: int, r: int):
    return (
        None
        if table is None or p >= len(table) or r >= len(table[p])
        else (table[p][r] or None)
    )


def _apply_split_block_mapping_to_records(
    res: np.ndarray,
    rec_p: np.ndarray,
    rec_b: np.ndarray,
    active_block_types,
    split_block_mapping,
) -> None:
    entries_by_pose: Dict[int, list] = {}
    for e in split_block_mapping.entries:
        entries_by_pose.setdefault(int(e.pose_ind), []).append(e)
    for pose_i, pose_entries in entries_by_pose.items():
        pose_mask = rec_p == pose_i
        if not pose_mask.any():
            continue
        orig_pose_chains = res["chain"][pose_mask].copy()
        for e in pose_entries:
            mask = pose_mask & (rec_b == e.block_ind)
            res["resn"][mask] = active_block_types[e.orig_block_type_ind].name
            res["resi"][mask] = e.orig_residue_label
            res["chain"][mask] = e.orig_chain_label
            res["insert"][mask] = e.orig_ins_code
        new_pose_chains = res["chain"][pose_mask]
        changed = new_pose_chains != orig_pose_chains
        if not changed.any():
            continue
        pose_chainis = res["chaini"][pose_mask].copy()
        untouched = ~changed
        chain_to_id: Dict[str, int] = {}
        for ch, cid in zip(new_pose_chains[untouched], pose_chainis[untouched]):
            chain_to_id.setdefault(str(ch), int(cid))
        next_cid = int(pose_chainis[untouched].max()) + 1 if untouched.any() else 0
        for idx in np.flatnonzero(changed):
            ch = str(new_pose_chains[idx])
            if ch not in chain_to_id:
                chain_to_id[ch] = next_cid
                next_cid += 1
            pose_chainis[idx] = chain_to_id[ch]
        res["chaini"][pose_mask] = pose_chainis


def structured_atom_records(
    active_block_types,
    n_atoms_per_type: np.ndarray,
    max_n_atoms: int,
    chain_ind_for_block: np.ndarray,
    block_types: np.ndarray,
    coords: np.ndarray,
    block_coord_offset: np.ndarray,
    residue_labels: Optional[np.ndarray],
    residue_insertion_codes: Optional[np.ndarray],
    chain_labels: Optional[np.ndarray],
    atom_occupancy: np.ndarray,
    atom_b_factor: np.ndarray,
    *,
    split_block_mapping=None,
    merge_fragments: bool = True,
) -> np.ndarray:
    """Build a structured ``ATOM_RECORD_DTYPE`` NumPy array from host pose arrays."""
    chain_ind = np.asarray(chain_ind_for_block, dtype=np.int64)
    bti = np.asarray(block_types, dtype=np.int64)
    coords = np.asarray(coords)
    offsets = np.asarray(block_coord_offset, dtype=np.int64)
    n_atoms_bt = np.asarray(n_atoms_per_type, dtype=np.int64)
    occ, bfac = np.asarray(atom_occupancy), np.asarray(atom_b_factor)

    assert coords.shape[0] == chain_ind.shape[0] == bti.shape[0] == offsets.shape[0]
    assert bti.shape[1] == offsets.shape[1] == chain_ind.shape[1]

    n_poses, max_n_blocks = offsets.shape
    max_n_pose_atoms = coords.shape[1]
    real = bti != -1
    real_p, real_b = np.nonzero(real)

    n_block_atoms = np.where(real, n_atoms_bt[np.maximum(bti, 0)], 0)
    block_for_atom = np.zeros((n_poses, max_n_pose_atoms), dtype=np.int64)
    block_for_atom[real_p, offsets[real_p, real_b]] = 1
    block_for_atom = np.cumsum(block_for_atom, axis=1) - 1

    n_pose_atoms = n_block_atoms.sum(axis=1)
    n_total = int(n_pose_atoms.sum())
    atom_real = np.arange(max_n_pose_atoms)[None, :] < n_pose_atoms[:, None]
    p_atom = np.repeat(np.arange(n_poses, dtype=np.int64), n_pose_atoms)
    b_atom = block_for_atom[atom_real]
    local_atom = (
        np.arange(max_n_pose_atoms, dtype=np.int64)[None, :]
        - offsets[np.arange(n_poses, dtype=np.int64)[:, None], block_for_atom]
    )[atom_real]
    pose_offsets = np.cumsum(n_pose_atoms) - n_pose_atoms
    c_atom = chain_ind[p_atom, b_atom]
    max_chains = int(chain_ind.max()) + 1 if chain_ind.size else 1

    if chain_labels is None:
        default_chains = default_chain_labels(max_chains)
        atom_chains = default_chains[c_atom]
        chain_width = max((len(str(c)) for c in default_chains), default=4)
    else:
        atom_chains = chain_labels[p_atom, b_atom]
        chain_width = max(
            (len(str(c)) for c in chain_labels[real_p, real_b]), default=4
        )
    if (
        merge_fragments
        and split_block_mapping is not None
        and split_block_mapping.entries
    ):
        chain_width = max(
            chain_width,
            *(len(str(e.orig_chain_label)) for e in split_block_mapping.entries),
        )

    res = np.empty(n_total, dtype=_atom_record_dtype(chain_width))
    res["record_name"] = "ATOM  "
    res["modeli"], res["chaini"] = p_atom, c_atom
    if residue_labels is not None:
        res_labels_arr = np.asarray(residue_labels)
        if res_labels_arr.dtype.kind not in ("i", "u"):
            raise TypeError(
                f"residue_labels must have an integer dtype, got {res_labels_arr.dtype}"
            )
        selected_resi = res_labels_arr[p_atom, b_atom]
        if selected_resi.size and res_labels_arr.dtype.kind == "u":
            hi = int(selected_resi.max())
            if hi > np.iinfo(np.int64).max:
                raise OverflowError(f"residue_labels value {hi} exceeds int64 range")
        res["resi"] = selected_resi
    else:
        n_bpc = np.zeros((n_poses, max_chains), dtype=np.int64)
        np.add.at(n_bpc, (real_p, chain_ind[real_p, real_b]), 1)
        b_off = np.zeros_like(n_bpc)
        b_off[:, 1:] = np.cumsum(n_bpc[:, :-1], axis=1)
        res["resi"] = b_atom - b_off[p_atom, c_atom] + 1
    res["atomi"] = np.arange(n_total, dtype=int) + 1 - pose_offsets[p_atom]
    res["model"] = p_atom + 1
    res["chain"] = atom_chains

    n_types = len(active_block_types)
    bt_names = np.array([bt.name3 for bt in active_block_types])
    bt_atom_names = np.empty((n_types, max_n_atoms), dtype=object)
    bt_virtual = np.zeros((n_types, max_n_atoms), dtype=bool)
    for i, bt in enumerate(active_block_types):
        for j, at in enumerate(bt.atoms):
            bt_atom_names[i, j] = at.name
        for name in bt.properties.virtual:
            bt_virtual[i, bt.atom_to_idx[name]] = True

    bt_atom = bti[p_atom, b_atom]
    res["resn"], res["atomn"] = bt_names[bt_atom], bt_atom_names[bt_atom, local_atom]
    xyz = coords[atom_real]
    res["x"], res["y"], res["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    res["insert"] = (
        residue_insertion_codes[p_atom, b_atom]
        if residue_insertion_codes is not None
        else " "
    )
    res["occupancy"], res["b"] = occ[atom_real], bfac[atom_real]

    keep = ~bt_virtual[bt_atom, local_atom]
    rec_p, rec_b = p_atom, b_atom
    if not keep.all():
        res = res[keep]
        rec_p = p_atom[keep]
        rec_b = b_atom[keep]
        res["atomi"] = np.arange(len(res)) - np.searchsorted(rec_p, rec_p) + 1

    if (
        merge_fragments
        and split_block_mapping is not None
        and split_block_mapping.entries
    ):
        _apply_split_block_mapping_to_records(
            res, rec_p, rec_b, active_block_types, split_block_mapping
        )
    return res


def _restore_fragment_dict_identities(records, block_inds, pose, pose_index):
    mapping = pose.split_block_mapping
    if mapping is None or not mapping.entries:
        return
    by_block = {e.block_ind: e for e in mapping.entries if e.pose_ind == pose_index}
    if not by_block:
        return
    active_block_types = pose.packed_block_types.active_block_types
    changed_indices = []
    for i, (rec, block_ind) in enumerate(zip(records, block_inds)):
        entry = by_block.get(block_ind)
        if entry is None:
            continue
        old_chain = str(rec["chain"])
        new_chain = str(entry.orig_chain_label)
        orig_name = str(active_block_types[entry.orig_block_type_ind].name)
        rec.update(
            resn=orig_name[:3],
            resi=int(entry.orig_residue_label),
            chain=new_chain,
            insert=str(entry.orig_ins_code),
        )
        if new_chain != old_chain:
            changed_indices.append(i)
    if not changed_indices:
        return
    changed_set = set(changed_indices)
    chain_to_id: Dict[str, int] = {}
    max_untouched = -1
    for i, r in enumerate(records):
        if i in changed_set:
            continue
        cid = int(r["chaini"])
        chain_to_id.setdefault(str(r["chain"]), cid)
        if cid > max_untouched:
            max_untouched = cid
    next_cid = max_untouched + 1
    for i in changed_indices:
        ch = str(records[i]["chain"])
        if ch not in chain_to_id:
            chain_to_id[ch] = next_cid
            next_cid += 1
        records[i]["chaini"] = chain_to_id[ch]


def dict_atom_records(
    pose_stack: Any, pose_index: Optional[int] = None, *, merge_fragments: bool = True
) -> List[Dict[str, Any]]:
    """Build per-atom PDB record dicts preserving float64 coords, element, and HETATM."""
    pbt = pose_stack.packed_block_types
    elements = {at.name: at.element for at in pbt.chem_db.atom_types}
    bti = np.asarray(pose_stack.block_type_ind)
    coords = np.asarray(pose_stack.coords)
    offsets = np.asarray(pose_stack.block_coord_offset, dtype=np.int32)
    n_atoms_bt = np.asarray(pbt.n_atoms, dtype=np.int32)

    info = getattr(pose_stack, "pdb_info", None)
    chain_id = getattr(info, "chain_labels", None)
    if chain_id is None:
        chain_id = getattr(info, "chain_id", None)
    res_num = getattr(info, "residue_labels", None)
    if res_num is None:
        res_num = getattr(info, "res_num", None)
    res_num = None if res_num is None else np.asarray(res_num)
    if res_num is not None and res_num.dtype.kind in ("f", "c", "b"):
        raise TypeError(
            f"residue_labels must have an integer dtype, got {res_num.dtype}"
        )
    res_name = getattr(info, "res_name", None)
    rec_type = getattr(info, "atom_record_type", None)
    insertion = getattr(info, "residue_insertion_codes", None)
    occupancy = getattr(info, "atom_occupancy", None)
    b_factor = getattr(info, "atom_b_factor", None)

    records: List[Dict[str, Any]] = []
    for p in range(bti.shape[0]) if pose_index is None else (int(pose_index),):
        first = len(records)
        block_inds: List[int] = []
        chains: Dict[str, int] = {}
        atom_i = res_i = 0
        for r in range(bti.shape[1]):
            bt_ind = int(bti[p, r])
            if bt_ind < 0:
                continue
            bt = pbt.active_block_types[bt_ind]
            n_at = int(n_atoms_bt[bt_ind])
            c_str = str(_lookup_2d(chain_id, p, r) or "A")
            c_int = chains.setdefault(c_str, len(chains))
            if (
                res_num is not None
                and res_num.shape[0] > p
                and res_num.shape[1] > r
                and str(res_num[p, r]).strip()
            ):
                resi = int(res_num[p, r])
            else:
                res_i += 1
                resi = res_i
            resn = str(
                _lookup_2d(res_name, p, r)
                or getattr(bt, "name3", "")
                or getattr(bt, "name", "")
            )[:3]
            rtypes = _lookup_2d(rec_type, p, r)
            ins, start = " " if insertion is None else insertion[p, r], int(
                offsets[p, r]
            )
            for a in range(n_at):
                atom = bt.atoms[a]
                if atom.name in bt.properties.virtual:
                    continue
                block_inds.append(r)
                atom_i += 1
                flat = start + a
                x, y, z = coords[p, flat]
                records.append(
                    {
                        "record_name": (
                            "HETATM"
                            if rtypes is not None
                            and a < len(rtypes)
                            and str(rtypes[a]).upper() == "HETATM"
                            else "ATOM  "
                        ),
                        "modeli": p,
                        "chaini": c_int,
                        "resi": resi,
                        "atomi": atom_i,
                        "model": str(p + 1),
                        "chain": c_str,
                        "resn": resn,
                        "atomn": atom.name,
                        "x": float(x),
                        "y": float(y),
                        "z": float(z),
                        "location": " ",
                        "insert": ins,
                        "occupancy": (
                            DEFAULT_ATOM_OCCUPANCY
                            if occupancy is None
                            else float(occupancy[p, flat])
                        ),
                        "b": (
                            DEFAULT_ATOM_B_FACTOR
                            if b_factor is None
                            else float(b_factor[p, flat])
                        ),
                        "element": elements[atom.atom_type],
                    }
                )
        if merge_fragments:
            _restore_fragment_dict_identities(
                records[first:], block_inds, pose_stack, p
            )
    return records


def format_atom_line(r: Dict[str, Any]) -> str:
    rec = str(r.get("record_name", "ATOM  ")).ljust(6)[:6]
    atomn = format_atom_name(str(r.get("atomn", "")))
    loc = (str(r.get("location", "")) or " ")[:1]
    resn = str(r.get("resn", "UNK"))[:3].rjust(3)
    chain = str(r.get("chain", "A")) or "A"
    if len(chain) > 1:
        raise ValueError(
            f"PDB format supports single-character chain IDs only, got {chain!r}"
        )
    ins = (str(r.get("insert", "")) or " ")[:1]
    elem = str(r.get("element", "")).rjust(2)[:2]
    return (
        f"{rec}{int(r['atomi']) % 100000:>5d} {atomn}{loc:1s}{resn:3s} {chain:1s}"
        f"{int(r['resi']):>4d}{ins:1s}   {float(r['x']):>8.3f}{float(r['y']):>8.3f}"
        f"{float(r['z']):>8.3f}{float(r.get('occupancy', DEFAULT_ATOM_OCCUPANCY)):>6.2f}"
        f"{float(r.get('b', DEFAULT_ATOM_B_FACTOR)):>6.2f}          {elem:>2s}\n"
    )


def pdb_string_from_records(records: List[Dict[str, Any]], multi_model: bool) -> str:
    lines: List[str] = []
    cur_m = cur_c = None
    for rec in records:
        mi, ci = int(rec["modeli"]), int(rec["chaini"])
        if cur_m != mi:
            if cur_m is not None and multi_model:
                lines.extend(("TER\n", "ENDMDL\n"))
            cur_m, cur_c = mi, ci
            if multi_model:
                lines.append(f"MODEL     {mi + 1:>4d}\n")
        elif ci != cur_c:
            lines.append("TER\n")
            cur_c = ci
        lines.append(format_atom_line(rec))
    if cur_m is not None and multi_model:
        lines.extend(("TER\n", "ENDMDL\n"))
    lines.append("END\n")
    return "".join(lines)


def write_dict_pdb(
    pose_stack: Any,
    path_or_file: Union[str, Path, TextIO],
    pose_index: Optional[int] = 0,
    *,
    merge_fragments: bool = True,
) -> None:
    pdb_str = pdb_string_from_records(
        dict_atom_records(
            pose_stack, pose_index=pose_index, merge_fragments=merge_fragments
        ),
        multi_model=pose_index is None,
    )
    if hasattr(path_or_file, "write"):
        path_or_file.write(pdb_str)
    else:
        Path(path_or_file).write_text(pdb_str)
