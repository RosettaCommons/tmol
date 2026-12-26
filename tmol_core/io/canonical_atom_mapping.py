"""Mature canonical atom identities, validation and neutral-terminal mapping."""

import numpy


def map_atoms_to_canonical(co, atom_res_inds, res_names, atom_names, elements):
    """Map Biotite atom names to canonical ordering indices.

    Returns (valid_atom_mask, valid_atom_inds, valid_res_inds).
    """
    n_atoms = len(res_names)
    valid = [False] * n_atoms
    valid_inds: list[int] = []
    valid_append = valid_inds.append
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
    cur_seen_mask = 0
    seen_by_res: dict[int, int] = {}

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
                last_res_idx = res_idx
                cur_seen_mask = seen_by_res.get(res_idx, 0)
            bit = 1 << idx
            if cur_seen_mask & bit:
                raise ValueError(
                    f"Multiple input atoms map to canonical atom {idx} of "
                    f"{resname} at residue index {res_idx} ({atname}). "
                    "Resolve alternate locations and preserve residue identifiers "
                    "and insertion codes before constructing a pose."
                )
            cur_seen_mask |= bit
            valid[i] = True
            valid_append(idx)
        else:
            if elem_list is None:
                elem_list = (
                    elements.tolist()
                    if isinstance(elements, numpy.ndarray)
                    else elements
                )
            if str(elem_list[i]).strip().upper() not in ("H", "D"):
                unmapped.add((int(res_idx), str(resname), str(atname)))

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
    return (
        valid_atom_mask,
        numpy.array(valid_inds, dtype=numpy.int64),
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
