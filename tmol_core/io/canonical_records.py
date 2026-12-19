"""Strict canonical mapping of host atom records, independent of execution."""

import biotite.structure as struc
import numpy as np

from tmol_core.runtime import backend_for_array, to_numpy
from .pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY
from .pdb_parsing import _records_from_biotite
from .structure_context import (
    _SOLVENT_RESIDUE_NAMES,
    _format_unknown_residues,
    _validate_unknown_residues_policy,
    handle_unknown_residues,
)


def _polymer_gaps(co, types, chains, coords, threshold):
    from tmol_core.io.polymer_gaps import break_polymer_gaps

    flags = np.zeros((coords.shape[1], 2), bool)
    break_polymer_gaps(
        flags,
        np.empty((0, 4), np.int64),
        np.empty(0, bool),
        coords,
        types[0],
        chains[0],
        co,
        threshold,
    )
    return np.broadcast_to(flags, (*coords.shape[:2], 2)).copy()


def _canonical_form_from_records(
    records,
    canonical_ordering,
    *,
    missing_density_distance_threshold=2.4,
    return_atom_mapping=False,
    prepared_atom_indices=None,
    unknown_residues="drop",
    _warn_unknown=True,
):
    _validate_unknown_residues_policy(unknown_residues)
    atom_names, res_names = records["atom_name"], records["res_name"]
    chain_ids_raw, res_nums_raw = records["chain_id"], records["res_num"]
    insert_raw, coords_raw = records["insert"], records["coords"]
    occ_raw, bfac_raw = records["occupancy"], records["b_factor"]
    n_records = len(atom_names)
    rec_names = records.get("record_name")
    alt_locs = records.get("alt_loc")

    unique_residues, unique_chains = {}, {}
    unknown_by_name, seen_unknown = {}, set()
    res_ind_per_atom = np.full(n_records, -1, dtype=np.int32)
    keep_atom = np.zeros(n_records, dtype=bool)
    first_for_res = []
    for i in range(n_records):
        if rec_names is not None and str(rec_names[i]).strip() not in (
            "ATOM",
            "HETATM",
            "",
        ):
            continue
        resn = str(res_names[i]).strip()
        if resn in _SOLVENT_RESIDUE_NAMES:
            continue
        if alt_locs is not None and str(alt_locs[i]).strip() not in ("", "A", "1"):
            continue
        ck = str(chain_ids_raw[i])
        ik = str(insert_raw[i]).strip() if insert_raw is not None else ""
        rk = (ck, int(res_nums_raw[i]), ik)
        if canonical_ordering.restype_index(resn) < 0:
            if rk not in seen_unknown:
                seen_unknown.add(rk)
                unknown_by_name.setdefault(resn, []).append(
                    f"{ck}:{int(res_nums_raw[i])}{ik}"
                )
            continue
        unique_chains.setdefault(ck, len(unique_chains))
        if rk not in unique_residues:
            unique_residues[rk] = len(unique_residues)
            first_for_res.append(i)
        res_ind_per_atom[i] = unique_residues[rk]
        keep_atom[i] = True

    handle_unknown_residues(
        unknown_by_name, unknown_residues, warn=_warn_unknown, stacklevel=4
    )
    n_res = len(unique_residues)
    if not n_res:
        if unknown_by_name:
            raise ValueError(
                "No supported residues remain after omitting unrecognized residues: "
                f"{_format_unknown_residues(unknown_by_name)}."
            )
        raise ValueError("PDB contains no supported residues")
    max_at = max(1, canonical_ordering.max_n_canonical_atoms)

    coords = np.full((1, n_res, max_at, 3), np.nan, np.float32)
    atom_present = np.zeros((1, n_res, max_at), bool)
    chain_id = np.full((1, n_res), -1, np.int32)
    res_types = np.full((1, n_res), -1, np.int32)
    res_num_arr = np.zeros((1, n_res), np.int32)
    res_name_arr = np.full((1, n_res), "", dtype=object)
    chain_labels = np.full((1, n_res), "", dtype=object)
    res_ins_codes = np.full((1, n_res), "", dtype=object)
    occ_arr = np.ones((1, n_res, max_at), np.float32)
    bfac_arr = np.zeros((1, n_res, max_at), np.float32)

    for r, i in enumerate(first_for_res):
        resn, ck = str(res_names[i]).strip(), str(chain_ids_raw[i])
        res_types[0, r] = canonical_ordering.restype_index(resn)
        chain_id[0, r] = unique_chains[ck]
        res_num_arr[0, r] = int(res_nums_raw[i])
        res_name_arr[0, r], chain_labels[0, r] = resn, ck
        res_ins_codes[0, r] = str(insert_raw[i]) if insert_raw is not None else ""

    if prepared_atom_indices is not None:
        keep_atom &= prepared_atom_indices >= 0
    canon_idx = np.full(n_records, -1, np.int64)
    for i in np.flatnonzero(keep_atom):
        r = int(res_ind_per_atom[i])
        resn, aname = str(res_names[i]).strip(), str(atom_names[i]).strip()
        aind = (
            canonical_ordering.atom_index(resn, aname)
            if prepared_atom_indices is None
            else int(prepared_atom_indices[i])
        )
        if aind < 0:
            raise ValueError(f"{resn} atom {aname} is not in the chemical atom set")
        canon_idx[i] = aind
        coords[0, r, aind] = coords_raw[i]
        atom_present[0, r, aind] = np.isfinite(coords_raw[i]).all()
        occ_arr[0, r, aind] = float(occ_raw[i])
        bfac_arr[0, r, aind] = float(bfac_raw[i])

    form = dict(
        res_gap=_polymer_gaps(
            canonical_ordering,
            res_types,
            chain_id,
            coords,
            missing_density_distance_threshold,
        ),
        coords=coords,
        atom_is_present=atom_present,
        chain_id=chain_id,
        res_types=res_types,
        res_num=res_num_arr,
        res_name=res_name_arr,
        chain_labels=chain_labels,
        res_ins_codes=res_ins_codes,
        atom_occupancy=occ_arr,
        atom_b_factor=bfac_arr,
    )
    if return_atom_mapping:
        return form, (res_ind_per_atom, keep_atom, canon_idx[keep_atom])
    return form


def canonical_form_from_biotite(
    atoms, co, *, missing_density_distance_threshold=2.4, unknown_residues="drop"
):
    """Map unprepared AtomArrays using supplied canonical identities."""
    _validate_unknown_residues_policy(unknown_residues)
    from . import structure_context as metadata_policy
    from .atom_array import (
        covalent_bonds_from_biotite,
        metal_coordination_from_biotite,
        with_metal_coordination_typed,
    )
    from .atom_metadata import populate_optional_atom_metadata
    from .polymer_gaps import break_polymer_gaps, orient_polymer_gap_flags

    def _pose_rows(rows):
        return np.concatenate(
            [
                np.column_stack((np.full(len(rows), p, np.int64), rows))
                for p in range(len(models))
            ]
        )

    atoms = with_metal_coordination_typed(atoms)
    models = list(atoms) if isinstance(atoms, struc.AtomArrayStack) else [atoms]
    if not models:
        raise ValueError("structure contains no models")
    mapped = [
        _canonical_form_from_records(
            _records_from_biotite(m),
            co,
            missing_density_distance_threshold=0,
            return_atom_mapping=True,
            unknown_residues=unknown_residues,
            _warn_unknown=(idx == 0),
        )
        for idx, m in enumerate(models)
    ]
    forms = [f for f, _ in mapped]
    combined = {k: np.concatenate([f[k] for f in forms], axis=0) for k in forms[0]}
    residues, valid, slots = mapped[0][1]
    bfac, occ = populate_optional_atom_metadata(
        atoms,
        len(models),
        len(combined["res_types"][0]),
        co.max_n_canonical_atoms,
        residues[valid],
        slots,
        valid,
    )
    combined.update(atom_b_factor=bfac, atom_occupancy=occ)
    kept_template = models[0][valid]
    for key, src in (
        ("metal_origins", metadata_policy._metal_origins(kept_template)),
        ("residue_annotations", metadata_policy._residue_annotations(kept_template)),
    ):
        if src is not None:
            combined[key] = np.broadcast_to(src, (len(models), *src.shape)).copy()
    types, chains = combined["res_types"][0], combined["chain_id"][0]
    bonds, disulfides, inferred = covalent_bonds_from_biotite(
        models[0], co, residues, types, valid, slots
    )
    gaps = np.zeros((len(types), 2), bool)
    bonds = break_polymer_gaps(
        gaps,
        bonds,
        inferred,
        combined["coords"],
        types,
        chains,
        co,
        missing_density_distance_threshold,
    )
    orient_polymer_gap_flags(gaps, chains, types, bonds, co)
    combined["res_gap"] = np.broadcast_to(gaps, (len(models), *gaps.shape)).copy()
    combined["covalent_bonds"] = _pose_rows(bonds)
    if disulfides is not None:
        combined["disulfides"] = _pose_rows(disulfides)
    combined["metal_coordination"] = _pose_rows(
        metal_coordination_from_biotite(models[0], residues, valid, slots)
    )
    return combined


class CanonicalResidueOrder:
    """One stable permutation for canonical arrays, PDB metadata and bond tables.

    Only the residue mask and small index tables need to be on the host. Coordinate
    gathers stay on their original device so gradients flow to the input residues.
    """

    def __init__(self, types):
        real = to_numpy(types) != -1
        self.dense = real.all()
        if self.dense:
            self.order = self.inverse = np.broadcast_to(
                np.arange(real.shape[1]), real.shape
            )
            return
        self.order = np.argsort(~real, axis=1, kind="stable")
        self.kept = np.take_along_axis(real, self.order, axis=1)
        self.inverse = np.where(real, np.cumsum(real, axis=1) - 1, -1)
        self.poses = np.arange(real.shape[0])[:, None]
        self.indices = None

    def take(self, values, fill=...):
        """Gather along the residue axis, optionally replacing padding."""
        if values is None:
            return None
        if isinstance(values, np.ndarray):
            if self.dense:
                return values.copy()
            result = values[self.poses, self.order]
            if fill is not ...:
                result[~self.kept] = fill
            return result
        backend = backend_for_array(values)
        if self.dense:
            return backend.clone(values)
        if self.indices is None:
            self.indices = tuple(
                backend.from_numpy(a, device=values.device)
                for a in (self.poses, self.order, self.kept)
            )
        poses, order, kept = self.indices
        result = values[poses, order]
        if fill is ...:
            return result
        mask = kept.reshape(kept.shape + (1,) * (values.ndim - 2))
        return backend.where(mask, result, fill)

    def remap(self, rows, columns, name="bond endpoints"):
        """Update only residue columns of a pose-indexed connection table."""
        if rows is None:
            return None
        result = to_numpy(rows).copy()
        for column in columns:
            indices = self.inverse[result[:, 0], result[:, column]]
            if (indices < 0).any():
                raise ValueError(f"{name} cannot refer to residue padding")
            result[:, column] = indices
        if isinstance(rows, np.ndarray):
            return result
        return backend_for_array(rows).from_numpy(result, device=rows.device)


def left_justify_canonical_form(
    chain_id,
    res_types,
    coords,
    atom_is_present=None,
    disulfides=None,
    cyclic_bonds=None,
    covalent_bonds=None,
    res_not_connected=None,
    res_labels=None,
    res_ins_codes=None,
    chain_labels=None,
    atom_occupancy=None,
    atom_b_factor=None,
    *,
    layout=None,
):
    """Move absent residues to the right, retaining the canonical width."""
    if layout is None:
        layout = CanonicalResidueOrder(res_types)
    return (
        layout.take(chain_id, -1),
        layout.take(res_types, -1),
        layout.take(coords, float("nan")),
        layout.take(atom_is_present, False),
        layout.remap(disulfides, (1, 2)),
        layout.remap(cyclic_bonds, (1, 2)),
        layout.remap(covalent_bonds, (1, 3)),
        layout.take(res_not_connected, False),
        layout.take(res_labels, 0),
        layout.take(res_ins_codes, ""),
        layout.take(chain_labels, ""),
        layout.take(atom_occupancy, DEFAULT_ATOM_OCCUPANCY),
        layout.take(atom_b_factor, DEFAULT_ATOM_B_FACTOR),
    )


def left_justify_canonical_host(
    cf,
    types,
    coords,
    present,
    chains,
    labels,
    numbers,
    disconnected,
    gaps,
    *,
    compact_padding,
    extract_rows,
):
    """Stable host compaction of canonical residues, bond tables and logical chains."""
    shape = types.shape
    layout = CanonicalResidueOrder(types)
    order = layout.order
    for key, width, endpoints in (
        ("disulfides", 3, (1, 2)),
        ("cyclic_bonds", 3, (1, 2)),
        ("covalent_bonds", 5, (1, 3)),
        ("metal_connections", 5, (1, 3)),
        ("metal_sites", 3, (1,)),
        ("metal_coordination", 5, (1, 3)),
    ):
        if cf.get(key) is not None:
            rows = extract_rows(cf, key, width, shape, endpoints)
            cf[key] = layout.remap(rows, endpoints, key)

    if cf.get("protonation_variants") is not None:
        state = np.asarray(cf["protonation_variants"])
        if (
            state.shape != shape
            or state.dtype.kind not in "iu"
            or np.any(state > np.iinfo(np.int32).max)
            or (state.dtype.kind == "i" and np.any(state < -1))
        ):
            raise ValueError(
                "protonation_variants requires int32 states or -1 with the residue shape"
            )
        cf["protonation_variants"] = layout.take(state).astype(np.int32, copy=False)

    types, coords, present, chains, labels, numbers, disconnected, gaps = map(
        layout.take,
        (types, coords, present, chains, labels, numbers, disconnected, gaps),
    )
    real = types >= 0
    changed = (
        (chains[:, 1:] != chains[:, :-1])
        | disconnected[:, :-1, 1]
        | disconnected[:, 1:, 0]
    )
    if not compact_padding:
        changed |= np.diff(order, axis=1) != 1
    chain_indices = (
        np.cumsum(
            np.concatenate((np.ones((shape[0], 1), bool), changed), axis=1), axis=1
        ).astype(np.int32)
        - 1
    )
    chain_indices[~real] = -1
    return (
        order,
        types,
        coords,
        present,
        chains,
        labels,
        numbers,
        disconnected,
        gaps,
        real,
        chain_indices,
    )
