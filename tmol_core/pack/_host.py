"""Private NumPy preparation and native CPU Dunbrack rotamer assembly."""

from dataclasses import replace
from functools import cached_property, partial
from typing import NamedTuple

import numpy as np

from tmol_core._host_ops import HostCall, bind_host
from tmol_core.array import check_int32, host_offsets
from tmol_core.geometry import numpy_coord_dihedrals
from tmol_core.scoring.dunbrack import prepare_dunbrack_tables
from tmol_core.scoring.score_function import validate_offload
from .annealing import (
    DEFAULT_ANNEAL_TRAJECTORIES,
    cpu_seed_stream,
    next_cpu_seed,
    search_seed,
    validate_anneal_trajectories,
)
from .chi import (
    DEFAULT_CHI_SAMPLE_LIMIT,
    chi4_by_defining_atom,
    ring_chi_phi_c_corrections,
)
from .conformer_layout import prepare_conformer_layout
from .conformer_merge import prepare_conformer_merge, prepare_conformer_origins
from .conformer_policy import fallback_mask
from .dunbrack import (
    DunbrackSamplingMetadata,
    pack_dunbrack_sampler_metadata,
    prepare_dunbrack_sampler_residue,
)
from .fingerprint import (
    annotate_residue_type_with_sampler_fingerprints,
    fingerprint_mapping_layout,
    pack_fingerprint_rows,
)
from .kinematics import annotate_residue_rotamer_kinematics, pack_rotamer_kinematics
from .palette import prepare_packer_palette
from .pose_imposition import plan_pose_imposition
from .rotamer_set import RotamerSet
from .samplers import matches_pose_chemistry
from .sampling_request import (
    apply_frozen_chi,
    prepare_dunbrack_sampling_request,
    sampling_output_rows,
    sampling_table_arrays,
)
from .streaming import interaction_graph_chunk_size
from .task import prepare_packing_task_rows


def pack_sparse(
    host,
    counts,
    indices=None,
    values=None,
    *,
    pages=None,
    seed,
    bump_check=False,
    n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
    offload=False,
):
    """Return scores and batch-global assignments for unpadded host poses."""
    validate_offload(offload)
    if counts.ndim != 2 or counts.dtype != np.int32:
        raise ValueError("expected int32 rotamer counts shaped [poses, blocks]")
    if pages is None:
        if values is None or values.ndim != 1 or values.dtype != np.float32:
            raise ValueError("expected float32 sparse energies shaped [entries]")
        if (
            indices is None
            or indices.shape != (3, values.size)
            or indices.dtype != np.int32
        ):
            raise ValueError("expected int32 indices shaped [3, entries]")
    return host.pack(
        counts,
        indices,
        values,
        search_seed(seed),
        interaction_graph_chunk_size("cpu"),
        validate_anneal_trajectories(n_anneal_trajectories),
        bump_check,
        offload is True,
        pages=pages,
    )


def impose_rotamers(pose, rotamers, selected):
    """Gather Cartesian coordinates and preserve any selected protonation changes."""
    _, types, offsets, source, target, capacity, changed = plan_pose_imposition(
        pose.block_type_ind,
        selected,
        rotamers.block_type_ind_for_rot,
        pose.packed_block_types.n_atoms,
        rotamers.coord_offset_for_rot,
        pose.block_coord_offset,
        pose.coords.shape[1],
        len(rotamers.coords),
    )
    if changed:
        # The repacking palette preserves connection ports, but a tautomer
        # change still requires a new block layout for scoring and sampling.
        pose = replace(
            pose, block_type_ind=types.astype(np.int32), block_coord_offset=offsets
        )
    coords = np.zeros((len(types), capacity, 3), pose.coords.dtype)
    coords.reshape(-1, 3)[target] = rotamers.coords[source]
    return replace(pose, coords=coords)


class ChiSamples(NamedTuple):
    counts: np.ndarray
    owners: np.ndarray
    defining_atoms: np.ndarray
    chi: np.ndarray


def _sampler_metadata(types, meta, invoke):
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
    """Prepare a fixed repacking task, then sample angles or build coordinates."""

    def __init__(self, pose, database, host, *, block_mask=None):
        self._pose, self._database, self._host = pose, database, host
        pbt, ids = pose.packed_block_types, pose.block_type_ind
        types = pbt.active_block_types
        if not matches_pose_chemistry(pbt, database):
            raise ValueError("sampling requires the prepared pose's chemical database")
        if not ids.size or np.any(ids < 0) or np.any(ids >= len(types)):
            raise ValueError("sampling requires nonempty unpadded host poses")
        real = ids >= 0
        mask = real if block_mask is None else np.asarray(block_mask)
        if mask.dtype != np.bool_ or mask.shape != ids.shape:
            raise ValueError(f"block_mask must be boolean with shape {ids.shape}")
        self._shape, self._dtype = pose.coords.shape, pose.coords.dtype
        self._pbt, self._ids = pbt, ids.copy()
        pose_base = np.arange(ids.shape[0])[:, None] * self._shape[1]
        self._coord_offsets = (pose.block_coord_offset + pose_base).ravel()
        self._target = None
        self._invoke = bind_host(partial(getattr, host.lib))
        library = database.scoring.dunbrack
        self._policy = DunbrackSamplingMetadata.from_database(library)
        metadata = self._metadata = _sampler_metadata(types, self._policy, self._invoke)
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

    @cached_property
    def _geometry(self):
        """Prepare static atom ownership and source geometry on first assembly."""
        pbt = self._pbt
        types, width = pbt.active_block_types, pbt.max_n_atoms
        inverse = partial(self._invoke, HostCall.INVERSE_KINEMATICS)
        for rt in types:
            annotate_residue_rotamer_kinematics(rt, inverse)
            annotate_residue_type_with_sampler_fingerprints(
                rt, (self._policy,), pbt.chem_db
            )
        rows, mapping, _ = fingerprint_mapping_layout(types)
        fp = pack_fingerprint_rows(rows, mapping)
        packed = pack_rotamer_kinematics(types)
        layout = partial(prepare_conformer_layout, packed, width, pbt.n_atoms)
        source = layout(self._ids.ravel(), self._coord_offsets)
        tables = (
            fp.source_fingerprint,
            fp.source_atom_mapping,
            fp.atom_mapping,
            packed.kinforest_idx,
            ring_chi_phi_c_corrections(types, width).astype(self._dtype),
            chi4_by_defining_atom(types, width),
        )
        ideal = packed.dofs_ideal.reshape(-1, 9).astype(self._dtype, copy=False)
        return layout, source, ideal, tables

    def _assemble(self, flat, samples, types, selected):
        layout, source, ideal, tables = self._geometry
        # A probability threshold crossing can change the number of conformers.
        # Retain only the most recent target forest, never the live coordinates.
        key = types.tobytes()
        cached = self._target
        if cached is None or cached[0] != key:
            target = layout(types)
            scan = (
                target.forest.T.copy(),
                target.nodes,
                target.scans,
                check_int32(target.gens),
            )
            cached = self._target = (
                key,
                check_int32(target.offsets),
                check_int32(target.ideal_indices),
                scan,
            )
        _, offsets, ideal_indices, scan = cached
        kin = np.empty((source.total + 1, 3), dtype=self._dtype)
        kin[0] = 0
        kin[1:] = flat[source.forest[0, 1:]]
        src = self.rows.global_block_ind_for_considered_block_types[samples.owners]
        coords = self._invoke(
            HostCall.CONFORMER_COORDS,
            ideal,
            ideal_indices,
            self._invoke(HostCall.INVERSE_KINEMATICS, kin, *source.inverse_indices),
            self._ids.ravel()[src],
            source.offsets[src],
            types[selected],
            offsets[selected],
            *tables,
            types,
            offsets,
            selected,
            samples.defining_atoms,
            samples.chi,
            *scan,
        )
        return coords, offsets.copy()

    def build_rotamers(
        self, coords: np.ndarray, *, include_current=False
    ) -> RotamerSet:
        """Sample, reconstruct and retain the current state at uncovered blocks."""
        samples = self.sample(coords)
        flat = np.asarray(coords).reshape(-1, 3)
        rows = self.rows
        physical = rows.global_block_ind_for_considered_block_types
        covered = np.zeros(self._ids.size, bool)
        np.logical_or.at(covered, physical, samples.counts > 0)
        original = rows.cons_bt_block_type == self._ids.ravel()[physical]
        copy = (
            original
            if include_current
            else fallback_mask(original, False, False, covered[physical], True)
        )
        copies = (copy.astype(np.int32), np.flatnonzero(copy).astype(np.int32))
        # A current-state sampler follows the Dunbrack samples for each block.
        merge = prepare_conformer_merge(((samples.counts, samples.owners), copies))
        selected, copied = merge.destinations
        types = check_int32(rows.cons_bt_block_type[merge.considered])
        n_atoms = self._pbt.n_atoms[types]
        if selected.size:
            xyz, offsets = self._assemble(flat, samples, types, selected)
        else:
            offsets = check_int32(host_offsets(n_atoms))
            xyz = np.empty((n_atoms.sum(), 3), dtype=self._dtype)
        sources = self._coord_offsets[physical[merge.considered[copied]]]
        for r, src in zip(copied, sources, strict=True):
            start, n = offsets[r], n_atoms[r]
            xyz[start : start + n] = flat[src : src + n]
        origins = prepare_conformer_origins(
            self._ids.shape, rows.cons_bt_pose, rows.cons_bt_block, merge.considered
        )
        return RotamerSet(
            **origins.layout_indices(types, n_atoms),
            coords=xyz,
            block_type_ind_for_rot=types,
            coord_offset_for_rot=offsets,
            max_n_rots_per_pose=int(origins.n_rots_for_pose.max()),
        )

    def pack(
        self,
        coords,
        *,
        seed,
        include_current=False,
        bump_check=False,
        n_anneal_trajectories=DEFAULT_ANNEAL_TRAJECTORIES,
        offload=None,
    ):
        """Repack live host coordinates with the same CPU seed stream as JAX."""
        return self._pack(
            coords,
            cpu_seed_stream(search_seed(seed)),
            include_current=include_current,
            bump_check=bump_check,
            n_anneal_trajectories=n_anneal_trajectories,
            offload=offload,
        )

    def _pack(self, coords, rng, *, include_current, fa_rep_weight=None, **options):
        from ._host_scoring import prepare_rotamer_score

        pose = replace(self._pose, coords=np.asarray(coords))
        rot = self.build_rotamers(coords, include_current=include_current)
        score = prepare_rotamer_score(
            pose,
            rot,
            self._database,
            self._host,
            fa_rep_weight=fa_rep_weight,
            offload=options.get("offload"),
        )
        if score.stream and not options.get("bump_check"):
            options["pages"] = score.pages(rot.coords)
            indices = values = None
        else:
            values, indices = score(rot.coords)
        _, selected = pack_sparse(
            self._host,
            rot.n_rots_for_block,
            indices,
            values,
            seed=next_cpu_seed(rng),
            **options,
        )
        return impose_rotamers(pose, rot, selected)
