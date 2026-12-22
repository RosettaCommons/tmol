"""Stable compaction of canonical residues, metadata and connections."""

import numpy as np

from tmol_core.runtime import backend_for_array, to_numpy
from .pdb_info import DEFAULT_ATOM_B_FACTOR, DEFAULT_ATOM_OCCUPANCY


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
