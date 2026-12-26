"""Mature canonical atom identities, validation and neutral-terminal mapping."""

import numpy


def map_atoms_to_canonical(co, atom_res_inds, res_names, atom_names, elements):
    """Map Biotite atom names to canonical ordering indices.

    Returns (valid_atom_mask, valid_atom_inds, valid_res_inds).
    """
    n_atoms = len(res_names)
    atom_inds = [-1] * n_atoms
    valid = [False] * n_atoms
    unmapped = set()
    res_list = res_names.tolist() if isinstance(res_names, numpy.ndarray) else res_names
    at_list = (
        atom_names.tolist() if isinstance(atom_names, numpy.ndarray) else atom_names
    )
    res_ind_list = (
        atom_res_inds.tolist()
        if isinstance(atom_res_inds, numpy.ndarray)
        else atom_res_inds
    )
    elem_list = None
    mapping_by_res = co.restypes_atom_index_mapping
    empty: dict = {}
    last_resname = None
    mapping = empty
    last_res_idx = None
    cur_seen: set[int] | None = None
    seen_by_res: dict[int, set[int]] = {}

    for i in range(n_atoms):
        resname = res_list[i]
        if resname != last_resname:
            last_resname = resname
            mapping = mapping_by_res.get(resname, empty)
        atname = at_list[i]
        idx = mapping.get(atname, -1)
        if idx >= 0:
            atom_inds[i] = idx
            valid[i] = True
            res_idx = int(res_ind_list[i])
            if res_idx != last_res_idx:
                last_res_idx = res_idx
                cur_seen = seen_by_res.get(res_idx)
                if cur_seen is None:
                    cur_seen = set()
                    seen_by_res[res_idx] = cur_seen
            if idx in cur_seen:
                raise ValueError(
                    f"Multiple input atoms map to canonical atom {idx} of "
                    f"{resname} at residue index {res_idx} ({atname}). "
                    "Resolve alternate locations and preserve residue identifiers "
                    "and insertion codes before constructing a pose."
                )
            cur_seen.add(idx)
        else:
            if elem_list is None:
                elem_list = (
                    elements.tolist()
                    if isinstance(elements, numpy.ndarray)
                    else elements
                )
            if str(elem_list[i]).strip().upper() not in ("H", "D"):
                unmapped.add((int(res_ind_list[i]), str(resname), str(atname)))

    if unmapped:
        details = ", ".join(
            f"{resname} at residue index {res}: {name}"
            for res, resname, name in sorted(unmapped)
        )
        raise ValueError(
            "Heavy atoms are absent from the selected chemical definitions: "
            f"{details}. Supply a matching chemical definition or correct the "
            "input atom names; these atoms cannot be silently discarded."
        )

    valid_atom_mask = numpy.array(valid, dtype=bool)
    atom_inds_arr = numpy.array(atom_inds, dtype=numpy.int64)
    return (
        valid_atom_mask,
        atom_inds_arr[valid_atom_mask],
        atom_res_inds[valid_atom_mask],
    )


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

    neutral = variants >= NEUTRAL_TERMINUS_VAR_BASE
    for atom in numpy.flatnonzero(neutral & (atom_names == "H")):
        mapping = co.restypes_atom_index_mapping[res_names[atom]]
        residue = atom_res_inds == atom_res_inds[atom]
        if "H1" in mapping and not numpy.any(residue & (atom_names == "H1")):
            valid_atom_inds[valid_atom_mask.nonzero()[0] == atom] = mapping["H1"]
    return valid_atom_inds
