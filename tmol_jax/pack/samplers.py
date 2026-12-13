"""Consolidated JAX conformer samplers and rotamer kinematics helpers."""

from __future__ import annotations

from collections import OrderedDict
import copy
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import attr
import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.cache import AnnotationKey, PreparationCache
from tmol_core.chemical.packed import PackedBlockTypesData
from tmol_core.database.content_hash import _content_hash, is_deeply_immutable
from tmol_core.kinematics.scan_ordering import (
    repeat_local_kinforest,
    repeat_local_scan_plan,
)
from tmol_core.pack.chi import (
    DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT,
    DEFAULT_CHI_SAMPLE_LIMIT,
    checked_sample_count,
    sidechain_roots_for_chis,
)
from tmol_core.pack.conjugated import (
    cached_group_sampling_topology,
    collect_anchor_library_chi,
    conjugation_connections,
    enumerate_group_conformers,
    find_conjugated_groups,
    group_sample_layout,
    group_sampling_plans,
    group_task_rows,
    group_torsion_nodes,
    has_conjugation_connection,
    register_conjugated_group_sampler,
)
from tmol_core.pack.dunbrack import (
    DunbrackSamplingMetadata,
    pack_dunbrack_sampler_metadata,
    prepare_dunbrack_sampler_residue,
)
from tmol_core.pack.fingerprint import (
    annotate_residue_type_with_sampler_fingerprints,
    fingerprint_mapping_layout,
    pack_fingerprint_rows,
)
from tmol_core.pack.kinematics import (
    annotate_residue_rotamer_kinematics,
    pack_rotamer_kinematics,
    prepare_block_group_rotamer_kinematics,
)
from tmol_core.pack.na_sampling import (
    CHI_STEPS,
    MAX_SYN_WELL,
    annotate_na_sampler_residue,
    na_chi_counts,
    na_chi_fill,
    na_sampling_pucker,
    pack_na_sampler_params,
)
from tmol_core.pack.opth import (
    annotate_opth_residue,
    opth_builds_residue,
    opth_sampling_counts,
    opth_sampling_fill,
    pack_opth_metadata,
)
from tmol_core.pack.samplers import (  # noqa: F401
    ChiSampler,
    ConformerSampler,
    ConjugatedSCSampler,
    FallbackSampler,
    FixedAAChiSampler,
    IncludeCurrentSampler,
    SidechainSampler,
    _selection_inputs,
)
from tmol_core.pack.sampling_request import build_dunbrack_request
from tmol_core.pack.task import chi_sample_budget
from tmol_core.pose.query import _measure_torsions, _torsion_requests
from tmol_core.scoring.na_torsion import N_BASE_PER_POLYMER, SYN_MEAN
from tmol_core.scoring.na_torsion_params import prepare_na_torsion_parameters
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax.kinematics.pose import NativePosePlanner
from tmol_jax.score._native import atom_downstream_of_conn, coordinate_energy, register
from tmol_jax.score.constraint import torsion
from tmol_jax.score.terms import _prepare_dunbrack_snapshot
from ._native import SamplingStorage, _sampling_put, sample_chi

_SAMPLING_STORAGE = WeakIdentityLRU(capacity=8)
_DUNBRACK_META = WeakIdentityLRU(capacity=8)


# ---------------------------------------------------------------------------
# Rotamer kinematics & atom copy plan
# ---------------------------------------------------------------------------


def annotate_residue_kinematics(restype):
    return annotate_residue_rotamer_kinematics(
        restype, NativePosePlanner().inverse_kinematics
    )


def prepare_rotamer_kinematics(packed_block_types):
    pbt = packed_block_types
    if not hasattr(pbt, "rotamer_kinforest"):
        for block in pbt.active_block_types:
            annotate_residue_kinematics(block)
        packed = pack_rotamer_kinematics(pbt.active_block_types)
        pbt.rotamer_kinforest = attr.evolve(
            packed, dofs_ideal=jax.device_put(packed.dofs_ideal, pbt.n_atoms.device)
        )
    return pbt.rotamer_kinforest


def prepare_block_group_kinematics(block_types, links, *, anchor=0):
    return prepare_block_group_rotamer_kinematics(
        block_types,
        links,
        anchor=anchor,
        inverse_kinematics=NativePosePlanner().inverse_kinematics,
    )


def prepare_atom_copy_plan(packed_block_types, samplers):
    pbt = packed_block_types
    samplers = tuple(samplers)
    prepare_rotamer_kinematics(pbt)
    for block in pbt.active_block_types:
        annotate_residue_type_with_sampler_fingerprints(block, samplers, pbt.chem_db)
    rows, sampler_mapping, key = fingerprint_mapping_layout(pbt.active_block_types)
    key = replace(key, settings=(*key.settings, pbt.n_atoms.device))
    if not hasattr(pbt, "_atom_copy_cache"):
        pbt._atom_copy_cache = PreparationCache()

    def prepare():
        host = pack_fingerprint_rows(rows, sampler_mapping)
        return attr.evolve(
            host,
            **{
                name: jax.device_put(getattr(host, name), pbt.n_atoms.device)
                for name in (
                    "atom_mapping",
                    "source_atom_mapping",
                    "source_fingerprint",
                )
            },
        )

    return attr.evolve(
        pbt._atom_copy_cache.get_or_create("mapping", key, prepare),
        sampler_mapping=sampler_mapping,
    )


# ---------------------------------------------------------------------------
# DunbrackChiSampler
# ---------------------------------------------------------------------------


def _sampling_result(
    counts, identities, chi, selected, types, defining, *, n_gbt, max_n_chi
):
    device = chi.device
    c_h, id_h = np.asarray(counts), np.asarray(identities)
    sel_h, typ_h, def_h = np.asarray(selected), np.asarray(types), np.asarray(defining)
    out_counts = np.zeros(n_gbt, dtype=np.int32)
    out_counts[sel_h] = c_h
    c_dev, id_dev, def_dev = jax.device_put(
        (out_counts, sel_h[id_h], def_h[typ_h[id_h]]), device
    )
    if chi.shape[1] < max_n_chi:
        chi = jax.device_put(
            np.pad(np.asarray(chi), ((0, 0), (0, max_n_chi - chi.shape[1]))), device
        )
    return c_dev, id_dev, def_dev, chi


class DunbrackChiSampler(ChiSampler):
    """Prepare and sample library or explicit chi on native CPU/CUDA."""

    _cast_chi_to_coords_dtype = False
    samples_after_other_samplers = False

    def __init__(
        self,
        tables,
        *,
        expanded_limit=DEFAULT_CHI_SAMPLE_LIMIT,
        limit=DEFAULT_CHI_SAMPLE_LIMIT,
    ):
        self._initialize(expanded_limit=expanded_limit, limit=limit)
        self._tables = self._snapshot_tables(tables)
        self.metadata = DunbrackSamplingMetadata(
            self._tables.all_table_indices,
            self._tables.scoring_db_aux["nchi_for_table_set"],
            self._tables.sampling_db["n_rotamers_for_tableset"],
        )

    @staticmethod
    def _snapshot_tables(tables):
        tables = copy.deepcopy(tables)
        for mapping in (tables.scoring_db, tables.scoring_db_aux, tables.sampling_db):
            for value in mapping.values():
                if isinstance(value, np.ndarray):
                    value.setflags(write=False)
        return tables

    def _initialize(
        self, *, expanded_limit=DEFAULT_CHI_SAMPLE_LIMIT, limit=DEFAULT_CHI_SAMPLE_LIMIT
    ):
        self._tables = self._pending_library = self._snapshot_hash = None
        self._parameter_database = self._native_storage = None
        self._metadata_cache = PreparationCache()
        self.expanded_limit, self.limit = chi_sample_budget(expanded_limit, limit)

    @classmethod
    def from_database(cls, parameter_database, **limits):
        sampler = cls.__new__(cls)
        sampler._initialize(**limits)
        raw = parameter_database.scoring.dunbrack
        if is_deeply_immutable(raw):
            library = raw
            sampler.metadata = _DUNBRACK_META.get_or_create(
                raw, (), lambda: DunbrackSamplingMetadata.from_database(raw)
            )
        else:
            library = copy.deepcopy(raw)
            sampler.metadata = DunbrackSamplingMetadata.from_database(library)
        sampler._snapshot_hash = _content_hash(library)
        sampler._pending_library = library
        sampler._parameter_database = parameter_database
        return sampler

    @property
    def tables(self):
        if self._tables is None:
            self._tables = _prepare_dunbrack_snapshot(
                self._parameter_database.scoring.dunbrack,
                self._pending_library,
                self._snapshot_hash,
            )
            self._pending_library = None
        return self._tables

    @classmethod
    def sampler_name(cls):
        return "DunbrackChiSampler"

    def defines_rotamers_for_residue_type(self, restype):
        return self.metadata.defines_rotamers(restype)

    def first_sc_atoms_for_residue_type(self, restype):
        return self.metadata.sidechain_roots(restype)

    def annotate_residue_type(self, restype):
        return prepare_dunbrack_sampler_residue(
            restype,
            self.metadata,
            expanded_limit=self.expanded_limit,
            limit=self.limit,
            prepare_kinematics=annotate_residue_kinematics,
        )

    def _host_metadata(self, pbt):
        types = pbt.active_block_types
        key = AnnotationKey.from_sources(
            self.metadata,
            pbt.chem_db,
            *types,
            settings=(self.expanded_limit, self.limit),
        )
        return self._metadata_cache.get_or_create(
            "sampling",
            key,
            lambda: pack_dunbrack_sampler_metadata(
                types,
                [self.annotate_residue_type(rt) for rt in types],
                [self.defines_rotamers_for_residue_type(rt) for rt in types],
            ),
        )

    def sample_chi_for_poses(self, pose_stack, task):
        _, task, _, sampler_index = _selection_inputs(
            self, pose_stack, task, check_database=True
        )
        pbt, device = pose_stack.packed_block_types, pose_stack.coords.device
        configured = self
        if task.chi_sample_budget is not None:
            configured = copy.copy(self)
            configured.expanded_limit, configured.limit = task.chi_sample_budget
        metadata = configured._host_metadata(pbt)

        def _measure_frozen(indices):
            measured = np.full(len(indices), np.nan, dtype=pose_stack.coords.dtype)
            valid = np.all(indices >= 0, axis=1)
            if np.any(valid):
                atoms = pose_stack.coords.reshape(-1, 3)[
                    jax.device_put(indices[valid], device)
                ]
                measured[valid] = np.asarray(torsion(atoms)).reshape(-1)
            return measured

        request = build_dunbrack_request(
            pose_stack,
            task,
            metadata,
            sampler_index,
            atom_downstream_of_conn(pbt),
            to_numpy=np.asarray,
            real_dtype=pose_stack.coords.dtype,
            measure_frozen=_measure_frozen,
        )
        with jax.default_device(device):
            if not len(request.bbt_to_gbt):
                return (
                    jnp.zeros(request.n_gbt, dtype=jnp.int32),
                    jnp.zeros(0, dtype=jnp.int32),
                    jnp.zeros((0, request.max_n_chi), dtype=jnp.int32),
                    jnp.zeros((0, request.max_n_chi), dtype=pose_stack.coords.dtype),
                )
            if self._native_storage is None:
                self._native_storage = _SAMPLING_STORAGE.get_or_create(
                    self.tables, (), lambda: SamplingStorage(self.tables)
                )
            counts, _, identities, chi = sample_chi(
                self._native_storage,
                pose_stack.coords.reshape(-1, 3),
                *(
                    getattr(request, name)
                    for name in (
                        "n_dihe_for_block",
                        "dihedral_offset_for_block",
                        "dihedral_atom_inds",
                        "bubl_and_rottable_set_for_bbt",
                        "chi_expansion_for_bbt",
                        "non_dunbrack_expansion_for_bbt",
                        "non_dunbrack_expansion_counts_for_bbt",
                        "prob_cumsum_limit_for_bbt",
                        "n_chi_for_bbt",
                    )
                ),
                max_samples_per_restype=max(task.chi_sample_budget or (0,)),
            )
            indices = jax.device_put(
                tuple(
                    np.asarray(v, dtype=np.int32)
                    for v in (
                        request.bbt_to_gbt,
                        request.block_type_ind_for_bbt,
                        metadata.chi_defining_atom,
                    )
                ),
                device,
            )
            return _sampling_result(
                counts,
                identities,
                chi,
                *indices,
                n_gbt=request.n_gbt,
                max_n_chi=request.max_n_chi,
            )


# ---------------------------------------------------------------------------
# OptHSampler
# ---------------------------------------------------------------------------


@partial(jax.jit, static_argnames=("pose_shape",))
def _measure_opth(coords, atoms, physical, *, pose_shape):
    register("tmol_precise_torsion")
    measured = coordinate_energy(
        "tmol_precise_torsion", coords.reshape(-1, 3)[atoms], ()
    )
    return (
        jnp.zeros((np.prod(pose_shape),), jnp.float32)
        .at[physical]
        .set(measured.astype(jnp.float32))
        .reshape(pose_shape)
    )


class OptHSampler(IncludeCurrentSampler):
    """Sample proton chi and NHQ flips using the common sampler."""

    def __init__(
        self, flip_NHQ=True, chi_sample_expanded_limit=100, chi_sample_limit=1000
    ):
        object.__setattr__(self, "flip_NHQ", bool(flip_NHQ))
        object.__setattr__(
            self,
            "budget",
            chi_sample_budget(chi_sample_expanded_limit, chi_sample_limit),
        )
        object.__setattr__(self, "_annotations", {})
        object.__setattr__(self, "_storage", None)

    def annotate_residue_type(self, restype, budget=None):
        budget = budget or self.budget
        key = (id(restype), budget)
        if key not in self._annotations:
            self._annotations[key] = (
                restype,
                annotate_opth_residue(restype, *budget, annotate_residue_kinematics),
            )
        return self._annotations[key][1]

    def defines_rotamers_for_residue_type(self, restype):
        return opth_builds_residue(self.annotate_residue_type(restype), self.flip_NHQ)

    def first_sc_atoms_for_residue_type(self, restype):
        cache = self.annotate_residue_type(restype)
        chis = [cs.chi_dihedral for cs in restype.chi_samples if cs.is_proton]
        if self.flip_NHQ and cache.nhq_chi_col >= 0:
            chis.append(f"chi{cache.nhq_chi_col + 1}")
        return sidechain_roots_for_chis(restype, chis)

    def _metadata(self, pbt, device, budget):
        key = (id(pbt), device, budget, self.flip_NHQ)
        if self._storage is None or self._storage[:4] != key:
            host = pack_opth_metadata(
                [
                    self.annotate_residue_type(bt, budget)
                    for bt in pbt.active_block_types
                ],
                pbt.max_n_atoms,
                self.flip_NHQ,
            )
            cache = {
                f.name: _sampling_put(getattr(host, f.name), device)
                for f in attr.fields(type(host))
            }
            object.__setattr__(self, "_storage", (*key, pbt, cache, host))
        return self._storage[5:]

    def create_samples_for_poses(self, pose, task):
        _, task, _, sampler = _selection_inputs(self, pose, task)
        allowed = task.per_block_conformer_sampler_allowed[:, :, sampler]
        for i, other in enumerate(task.conformer_samplers):
            if other.sampler_name() == "DunbrackChiSampler" and bool(
                jnp.any(allowed & task.per_block_conformer_sampler_allowed[:, :, i])
            ):
                raise RuntimeError(
                    "OptHSampler and DunbrackChiSampler cannot both be assigned to the same block"
                )
        budget = task.chi_sample_budget or self.budget
        _, host = self._metadata(pose.packed_block_types, pose.device, budget)
        (
            c_types_h,
            c_poses_h,
            c_blocks_h,
            orig_types_h,
            c_allowed_h,
            s_allowed_h,
            orig_offsets_h,
        ) = jax.device_get(
            (
                task.cons_bt_block_type,
                task.cons_bt_pose,
                task.cons_bt_block,
                pose.block_type_ind,
                task.is_cons_bt_allowed,
                allowed,
                pose.block_coord_offset,
            )
        )
        c_types, c_poses, c_blocks, orig_types = (
            np.asarray(x, dtype=np.int64)
            for x in (c_types_h, c_poses_h, c_blocks_h, orig_types_h)
        )
        counts, measure = opth_sampling_counts(
            c_types,
            c_poses,
            c_blocks,
            orig_types,
            np.asarray(c_allowed_h, dtype=bool),
            np.asarray(s_allowed_h, dtype=bool),
            host.n_samples_for_bt_by_orig_bt,
            host.nhq_chi_col,
            self.flip_NHQ,
        )
        checked_sample_count(
            len(counts),
            int(counts.sum()),
            int(counts.min(initial=0)),
            int(counts.max(initial=0)),
            *budget,
        )
        if host.expanded_samples.size + orig_types.size >= 1 << 31:
            raise OverflowError("OptH parameter source indices exceed int32")
        physical = np.unique(c_poses[measure] * pose.max_n_blocks + c_blocks[measure])
        if len(physical):
            p, b = physical // pose.max_n_blocks, physical % pose.max_n_blocks
            atoms = (
                p[:, None] * pose.max_n_atoms_per_pose
                + np.asarray(orig_offsets_h)[p, b, None]
                + host.nhq_chi_4atoms[orig_types[p, b]]
            )
            with jax.default_device(pose.device):
                flips = np.asarray(
                    _measure_opth(
                        pose.coords,
                        jax.device_put(atoms.astype(np.int32), pose.device),
                        jax.device_put(physical.astype(np.int32), pose.device),
                        pose_shape=orig_types.shape,
                    )
                )
        else:
            flips = np.zeros(orig_types.shape, dtype=np.float32)
        owners, chi_atoms, values, _ = opth_sampling_fill(
            c_types,
            c_poses,
            c_blocks,
            orig_types,
            host.nhq_chi_col,
            host.nhq_chi_atom,
            host.is_his,
            host.has_proton_chi,
            host.chi_defining_atom,
            host.n_samples_per_chi,
            host.expanded_samples,
            flips,
            counts,
        )
        counts_dev, owners_dev, chi_atoms_dev, values_dev = jax.device_put(
            (
                counts.astype(np.int32),
                owners,
                chi_atoms,
                values.astype(pose.coords.dtype),
            ),
            pose.device,
        )
        return (
            counts_dev,
            owners_dev,
            dict(
                chi_defining_atom_for_rotamer=chi_atoms_dev,
                chi_for_rotamers=values_dev,
                opth_dof_initialization=True,
            ),
        )


# ---------------------------------------------------------------------------
# NaChiRotamerSampler
# ---------------------------------------------------------------------------


class NaChiRotamerSampler(ChiSampler):
    """Sample DNA/RNA glycosidic and proton chi with the scoring distributions."""

    _cast_chi_to_coords_dtype = True
    samples_after_other_samplers = False

    def __init__(
        self,
        params,
        element_for_atom_type,
        *,
        chi_sample_level=0,
        sample_syn=True,
        expanded_limit=DEFAULT_CHI_SAMPLE_LIMIT,
        limit=DEFAULT_CHI_SAMPLE_LIMIT,
    ):
        if chi_sample_level not in CHI_STEPS:
            raise ValueError("NA chi sample level must be in 0..4")
        self.params = copy.deepcopy(params)
        self.element_for_atom_type = dict(element_for_atom_type)
        self.chi_sample_level, self.sample_syn = chi_sample_level, bool(sample_syn)
        self.expanded_limit, self.limit = chi_sample_budget(expanded_limit, limit)
        self._parameter_database = self._storage = None
        self._annotations = {}
        for value in self.params.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)

    @classmethod
    def from_database(cls, parameter_database, **options):
        sampler = cls(
            prepare_na_torsion_parameters(parameter_database.scoring.na_torsion),
            {a.name: a.element for a in parameter_database.chemical.atom_types},
            **options,
        )
        sampler._parameter_database = parameter_database
        return sampler

    @classmethod
    def sampler_name(cls):
        return "NaChiRotamerSampler"

    def annotate_residue_type(self, restype, budget=None):
        budget = budget or (self.expanded_limit, self.limit)
        key = (id(restype), budget)
        if key not in self._annotations:
            self._annotations[key] = (
                restype,
                annotate_na_sampler_residue(
                    restype,
                    self.element_for_atom_type,
                    *budget,
                    annotate_residue_kinematics,
                ),
            )
        return self._annotations[key][1]

    def _host_metadata(self, pbt, budget):
        if self._storage is None or self._storage[:2] != (id(pbt), budget):
            host = pack_na_sampler_params(
                [
                    self.annotate_residue_type(bt, budget)
                    for bt in pbt.active_block_types
                ]
            )
            self._storage = (id(pbt), budget, pbt, host)
        return self._storage[3]

    def defines_rotamers_for_residue_type(self, restype):
        return self.annotate_residue_type(restype)["base"] >= 0

    def first_sc_atoms_for_residue_type(self, restype):
        return sidechain_roots_for_chis(
            restype, ("chi1",) + tuple(c.chi_dihedral for c in restype.chi_samples)
        )

    def sample_chi_for_poses(self, pose, task):
        _, task, _, sampler_index = _selection_inputs(
            self, pose, task, check_database=True
        )
        pbt, device = pose.packed_block_types, pose.device
        budget = task.chi_sample_budget or (self.expanded_limit, self.limit)
        host = self._host_metadata(pbt, budget)
        (
            coords_h,
            types_h,
            offsets_h,
            c_poses_h,
            c_blocks_h,
            c_types_h,
            c_allowed_h,
            s_allowed_h,
        ) = jax.device_get(
            (
                pose.coords,
                pose.block_type_ind,
                pose.block_coord_offset,
                task.cons_bt_pose,
                task.cons_bt_block,
                task.cons_bt_block_type,
                task.is_cons_bt_allowed,
                task.per_block_conformer_sampler_allowed,
            )
        )
        coords_np = np.asarray(coords_h)
        types_np, offsets_np, c_poses, c_blocks, c_types = (
            np.asarray(x, dtype=np.int64)
            for x in (types_h, offsets_h, c_poses_h, c_blocks_h, c_types_h)
        )
        ring_table = host["ring"]
        rings = (
            ring_table[np.maximum(types_np, 0)]
            if ring_table.shape[0]
            else np.full((*types_np.shape, 5), -1, dtype=np.int64)
        )
        valid = (rings >= 0) & (types_np[..., None] >= 0)
        flat = (
            np.maximum(offsets_np[..., None] + rings, 0)
            + np.arange(types_np.shape[0], dtype=np.int64)[:, None, None]
            * coords_np.shape[1]
        )
        pucker = na_sampling_pucker(
            coords_np.reshape(-1, 3),
            flat.reshape(-1, 5),
            valid.reshape(-1, 5),
            float(self.params["pucker_temperature"]),
        )[c_poses * types_np.shape[1] + c_blocks]
        active = (
            np.asarray(s_allowed_h, dtype=bool)[c_poses, c_blocks, sampler_index]
            & np.asarray(c_allowed_h, dtype=bool)
            & host["builds_bt"][c_types]
        )
        steps = np.asarray(CHI_STEPS[self.chi_sample_level], dtype=np.float32)
        counts = na_chi_counts(
            c_types,
            host["base"],
            pucker,
            host["n_combos"],
            active,
            self.params["well_chi_syn"],
            steps,
            sample_syn=self.sample_syn,
            bases_per_polymer=N_BASE_PER_POLYMER,
            max_syn_well=MAX_SYN_WELL,
        )
        checked_sample_count(
            counts.size,
            int(counts.sum()),
            int(counts.min(initial=0)),
            int(counts.max(initial=0)),
            *budget,
        )
        owners, atoms, chi, _ = na_chi_fill(
            c_types,
            host["base"],
            pucker,
            host["n_combos"],
            host["chi_atom"],
            host["proton"],
            self.params["chi_means"],
            self.params["sdev_chi"],
            steps,
            counts,
            bases_per_polymer=N_BASE_PER_POLYMER,
            syn_mean=SYN_MEAN,
        )
        return jax.device_put((counts.astype(np.int32), owners, atoms, chi), device)


# ---------------------------------------------------------------------------
# ConjugatedChiSampler & group registration
# ---------------------------------------------------------------------------


def conjugated_groups(pose):
    pbt = pose.packed_block_types
    types = pbt.active_block_types
    return find_conjugated_groups(
        np.asarray(pose.block_type_ind),
        np.asarray(pose.inter_residue_connections),
        conjugation_connections(
            types, PackedBlockTypesData.join_kinematic_connections(types)
        ),
        np.asarray(pbt.n_conn),
        np.asarray([bt.properties.polymer.is_polymer for bt in types]),
    )


def _group_geom(tree, count, device):
    from .rotamers import ConformerGeometry

    nodes, scans, gens = repeat_local_scan_plan(tree, count)
    return ConformerGeometry(
        SimpleNamespace(
            total=len(tree.id) * count,
            forest=repeat_local_kinforest(tree, count).T,
            nodes=nodes,
            scans=scans,
            gens=gens,
        ),
        device,
    )


class ConjugatedChiSampler(IncludeCurrentSampler):
    """Sample linked covalent-group members together."""

    def __init__(
        self,
        chi_sample_expanded_limit=DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT,
        chi_sample_limit=DEFAULT_CHI_SAMPLE_LIMIT,
        library_sampler=None,
        include_current=True,
    ):
        object.__setattr__(self, "chi_sample_expanded_limit", chi_sample_expanded_limit)
        object.__setattr__(self, "chi_sample_limit", chi_sample_limit)
        object.__setattr__(self, "library_sampler", library_sampler)
        object.__setattr__(self, "include_current", include_current)

    def defines_rotamers_for_residue_type(self, restype):
        return has_conjugation_connection(restype)

    def _sampling_plans(self, pose, block_types, allowed_rows=None):
        pbt = pose.packed_block_types
        return group_sampling_plans(
            conjugated_groups(pose),
            pbt.active_block_types,
            block_types,
            allowed_rows,
            include_anchor=self.library_sampler is not None,
            topology_for_group=lambda g, f: cached_group_sampling_topology(
                pbt, g, block_types[g.pose, list(g.blocks)], f
            ),
        )

    @staticmethod
    def _angles(pose, group, columns):
        requests = [
            req
            for owner, name, _b, _c in columns
            for req in _torsion_requests(pose, group.pose, group.blocks[owner], name)
        ]
        return _measure_torsions(pose, requests, degrees=False)

    def group_conformers(self, pose, anchor_chi=None, budget=None, *, plans=None):
        if plans is None:
            plans = self._sampling_plans(pose, np.asarray(pose.block_type_ind))
        expanded, limit = budget or (
            self.chi_sample_expanded_limit,
            self.chi_sample_limit,
        )
        return enumerate_group_conformers(
            plans,
            anchor_chi,
            expanded,
            limit,
            include_anchor=self.library_sampler is not None,
            include_current=self.include_current,
            measure_angles=lambda g, cols: self._angles(pose, g, cols),
        )

    def anchor_library_chi(self, pose, task, plans):
        return collect_anchor_library_chi(
            self.library_sampler,
            pose,
            task,
            plans,
            block_type_ind=np.asarray(pose.block_type_ind),
            mask_to_device=lambda arr: jax.device_put(arr, pose.device),
            to_numpy=np.asarray,
        )

    def _group_geometry(self, pose, group, count):
        pbt = pose.packed_block_types
        types = tuple(int(pose.block_type_ind[group.pose, b]) for b in group.blocks)
        cache = getattr(pbt, "_group_geometry", None)
        if cache is None:
            pbt._group_geometry = cache = OrderedDict()
        key = (types, group.links, count, pose.device)
        if key not in cache:
            tree, offsets = prepare_block_group_kinematics(
                [pbt.active_block_types[i] for i in types], group.links
            )
            cache[key] = (
                tree,
                offsets,
                _group_geom(tree, 1, pose.device),
                _group_geom(tree, count, pose.device),
            )
            if len(cache) > 32:
                cache.popitem(last=False)
        cache.move_to_end(key)
        return cache[key]

    def group_coordinates(self, pose, group, columns, conformers):
        n_atoms = sum(pose.block_type(group.pose, b).n_atoms for b in group.blocks)
        chunk = max(1, 4096 // n_atoms)
        if len(conformers) > chunk:
            return jnp.concatenate(
                [
                    self.group_coordinates(
                        pose, group, columns, conformers[i : i + chunk]
                    )
                    for i in range(0, len(conformers), chunk)
                ]
            )
        if not len(conformers):
            return jnp.empty((0, n_atoms, 3), pose.coords.dtype, device=pose.device)
        tree, offsets, one, many = self._group_geometry(pose, group, len(conformers))
        coordinates = jnp.concatenate(
            [
                pose.coords[
                    group.pose,
                    int(pose.block_coord_offset[group.pose, b]) : int(
                        pose.block_coord_offset[group.pose, b]
                    )
                    + pose.block_type(group.pose, b).n_atoms,
                ]
                for b in group.blocks
            ]
        )
        current = self._angles(pose, group, columns).astype(pose.coords.dtype)
        nodes = group_torsion_nodes(tree, columns, int(offsets[-1]))
        with jax.default_device(pose.device):
            dofs = one.inverse(coordinates)
            stacked = jnp.broadcast_to(dofs, (len(conformers),) + dofs.shape)
            stacked = stacked.at[:, nodes, 3].set(
                dofs[nodes, 3] + (jnp.asarray(conformers, pose.coords.dtype) - current)
            )
            flat = jnp.concatenate((dofs[:1], stacked[:, 1:].reshape(-1, 9)))
            return many.forward(flat).reshape(len(conformers), n_atoms, 3)

    def create_samples_for_poses(self, pose, task):
        _, task, _, index = _selection_inputs(self, pose, task)
        types = np.asarray(pose.block_type_ind)
        allowed = group_task_rows(
            np.asarray(task.cons_bt_pose),
            np.asarray(task.cons_bt_block),
            np.asarray(task.cons_bt_block_type),
            np.asarray(task.is_cons_bt_allowed),
            np.asarray(task.per_block_conformer_sampler_allowed[..., index]),
        )
        plans = self._sampling_plans(pose, types, allowed)
        groups = self.group_conformers(
            pose,
            self.anchor_library_chi(pose, task, plans),
            task.chi_sample_budget,
            plans=plans,
        )
        counts, choices, rows, correlated = group_sample_layout(
            plans,
            [len(s) for _, _, s in groups],
            allowed,
            types,
            len(task.cons_bt_pose),
        )
        folded = [self.group_coordinates(pose, *entry) for entry in groups]
        pieces = [
            folded[gi][
                :,
                plans[gi]
                .topology.offsets[owner] : plans[gi]
                .topology.offsets[owner + 1],
            ].reshape(-1, 3)
            for gi, owner, _gbt, _first in rows
        ]
        with jax.default_device(pose.device):
            coordinates = (
                jnp.concatenate(pieces)
                if pieces
                else jnp.empty((0, 3), pose.coords.dtype)
            )
        return (
            jax.device_put(counts, pose.device),
            jax.device_put(choices, pose.device),
            dict(conformer_coordinates=coordinates, correlated_gbts=correlated),
        )


def add_conjugated_group_sampler(task, sampler=None, exclude=()):
    pose = task.pose_stack
    return register_conjugated_group_sampler(
        task,
        conjugated_groups(pose),
        pose.block_type_ind.shape,
        sampler=sampler,
        exclude=exclude,
        make_sampler=lambda library: ConjugatedChiSampler(library_sampler=library),
        mask_to_device=lambda arr: arr,
        is_passthrough_sampler=lambda other: type(other)
        in (FallbackSampler, IncludeCurrentSampler),
        library_predicate=lambda s: isinstance(s, DunbrackChiSampler),
    )
