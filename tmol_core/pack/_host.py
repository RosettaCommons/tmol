"""Private NumPy preparation and native CPU Dunbrack chi sampling."""

from dataclasses import replace
from functools import partial
from typing import NamedTuple

import numpy as np

from tmol_core._host_ops import HostCall, bind_host
from tmol_core.geometry import numpy_coord_dihedrals
from tmol_core.scoring.dunbrack import prepare_dunbrack_tables
from .chi import DEFAULT_CHI_SAMPLE_LIMIT
from .dunbrack import (
    DunbrackSamplingMetadata,
    pack_dunbrack_sampler_metadata,
    prepare_dunbrack_sampler_residue,
)
from .kinematics import annotate_residue_rotamer_kinematics
from .palette import prepare_packer_palette
from .sampling_request import (
    apply_frozen_chi,
    prepare_dunbrack_sampling_request,
    sampling_output_rows,
    sampling_table_arrays,
)
from .task import prepare_packing_task_rows


class ChiSamples(NamedTuple):
    counts: np.ndarray
    owners: np.ndarray
    defining_atoms: np.ndarray
    chi: np.ndarray


def _sampler_metadata(types, library, invoke):
    meta = DunbrackSamplingMetadata.from_database(library)
    annotate = partial(
        prepare_dunbrack_sampler_residue,
        metadata=meta,
        # Dunbrack uses the full budget for expanded chi on both frontends.
        expanded_limit=DEFAULT_CHI_SAMPLE_LIMIT,
        limit=DEFAULT_CHI_SAMPLE_LIMIT,
        prepare_kinematics=partial(
            annotate_residue_rotamer_kinematics,
            inverse_kinematics=partial(invoke, HostCall.INVERSE_KINEMATICS),
        ),
    )
    return pack_dunbrack_sampler_metadata(
        types, list(map(annotate, types)), list(map(meta.defines_rotamers, types))
    )


def _with_frozen_chi(req, coords):
    """Keep replay independent of prior coordinates, including unresolved chi."""
    if not req.frozen_requests:
        if req.has_allowed and req.validate_frozen_chi:
            apply_frozen_chi(req, np.empty(0, coords.dtype))
        return req
    idx = req.frozen_atom_indices
    valid = (idx >= 0).all(axis=1)
    values = np.full(len(idx), np.nan, dtype=coords.dtype)
    if valid.any():
        atoms = coords[idx[valid]]
        values[valid] = numpy_coord_dihedrals(
            *atoms.swapaxes(0, 1), output_dtype=coords.dtype
        )
    req = replace(
        req, non_dunbrack_expansion_for_bbt=req.non_dunbrack_expansion_for_bbt.copy()
    )
    apply_frozen_chi(req, values)
    return req


class PreparedDunbrackSampler:
    """Prepare a fixed repacking task, then sample chi radians on new coordinates."""

    def __init__(self, pose, database, host, *, block_mask=None):
        pbt, ids = pose.packed_block_types, pose.block_type_ind
        types = pbt.active_block_types
        if pbt.chem_db is not database.chemical:
            raise ValueError("sampling requires the prepared pose's chemical database")
        if not ids.size or np.any(ids < 0) or np.any(ids >= len(types)):
            raise ValueError("sampling requires nonempty unpadded host poses")
        real = ids >= 0
        mask = real if block_mask is None else np.asarray(block_mask)
        if mask.dtype != np.bool_ or mask.shape != ids.shape:
            raise ValueError(f"block_mask must be boolean with shape {ids.shape}")
        self._shape, self._dtype = pose.coords.shape, pose.coords.dtype
        self._invoke = bind_host(partial(getattr, host.lib))
        library = database.scoring.dunbrack
        metadata = self._metadata = _sampler_metadata(types, library, self._invoke)
        palette = prepare_packer_palette(pbt.chem_db, types)
        choices = palette.allowed_types[ids]
        rows = self.rows = prepare_packing_task_rows(
            real, choices, palette.repack_mask[ids]
        )
        request = self._request = prepare_dunbrack_sampling_request(
            types,
            metadata,
            ids,
            pose.block_coord_offset,
            pose.inter_residue_connections,
            pbt.atom_downstream_of_conn,
            self._shape[1],
            rows.cons_bt_pose,
            rows.cons_bt_block,
            rows.cons_bt_block_type,
            rows.cons_bt_which_block_type,
            rows.is_cons_bt_allowed,
            mask,
            np.broadcast_to(np.zeros(4, np.int32), (*choices.shape, 4)),
            real_dtype=self._dtype,
        )
        if request.bbt_to_gbt.size:
            tables = prepare_dunbrack_tables(
                library, lambda values: list(map(host.spline, values))
            )
            self._tables = sampling_table_arrays(tables, self._dtype)

    def sample(self, coords: np.ndarray) -> ChiSamples:
        """Return counts per considered choice, owners and per-conformer chi."""
        coords = np.asarray(coords)
        if coords.shape != self._shape or coords.dtype != self._dtype:
            raise ValueError("coordinate shape and dtype must match the prepared pose")
        if not np.isfinite(coords).all():
            raise ValueError("sampling requires finite coordinates")
        flat = coords.reshape(-1, 3)
        req = _with_frozen_chi(self._request, flat)
        if not req.bbt_to_gbt.size:
            shape = (0, req.max_n_chi)
            return ChiSamples(
                np.zeros(req.n_gbt, np.int32),
                np.empty(0, np.int32),
                np.empty(shape, np.int32),
                np.empty(shape, coords.dtype),
            )
        counts, _, identities, chi = self._invoke(
            HostCall.SAMPLE_CHI, flat, *self._tables, *req.kernel_args, 0
        )
        rows = sampling_output_rows(self._metadata, req, counts, identities)
        if (pad := req.max_n_chi - chi.shape[1]) > 0:
            chi = np.pad(chi, ((0, 0), (0, pad)))
        return ChiSamples(*rows, chi)
