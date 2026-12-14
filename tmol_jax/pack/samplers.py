"""Consolidated JAX conformer samplers and rotamer kinematics helpers."""

from __future__ import annotations

from collections import OrderedDict
import copy
from types import SimpleNamespace

import attr
import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.cache import AnnotationKey, PreparationCache
from tmol_core.database.content_hash import _content_hash, is_deeply_immutable
from tmol_core.kinematics.scan_ordering import (
    repeat_local_kinforest,
    repeat_local_scan_plan,
)
from tmol_core.pack.chi import DEFAULT_CHI_SAMPLE_LIMIT
from tmol_core.pack.conjugated import (
    group_torsion_nodes,
    register_conjugated_group_sampler,
)
from tmol_core.pack.dunbrack import (
    DunbrackSamplingMetadata,
    pack_dunbrack_sampler_metadata,
    prepare_dunbrack_sampler_residue,
)
from tmol_core.pack.fingerprint import prepare_pbt_atom_copy_plan
from tmol_core.pack.kinematics import (
    annotate_residue_rotamer_kinematics,
    prepare_block_group_rotamer_kinematics,
    prepare_pbt_rotamer_kinematics,
)
from tmol_core.pack.na_sampling import CHI_STEPS
from tmol_core.pack.samplers import (  # noqa: F401
    ChiSampler,
    ConformerSampler,
    ConjugatedChiSamplerBase,
    ConjugatedSCSampler,
    FallbackSampler,
    FixedAAChiSampler,
    IncludeCurrentSampler,
    NaChiSamplerBase,
    OptHSamplerBase as OptHSampler,
    SidechainSampler,
    _selection_inputs,
    conjugated_groups_for_pose as conjugated_groups,
)
from tmol_core.pack.sampling_request import build_dunbrack_request
from tmol_core.pack.task import chi_sample_budget
from tmol_core.scoring.na_torsion_params import prepare_na_torsion_parameters
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax.kinematics.pose import NativePosePlanner
from tmol_jax.score._native import atom_downstream_of_conn
from tmol_jax.score.constraint import torsion
from tmol_jax.score.terms import _prepare_dunbrack_snapshot
from ._native import SamplingStorage, sample_chi

_SAMPLING_STORAGE = WeakIdentityLRU(capacity=8)
_DUNBRACK_META = WeakIdentityLRU(capacity=8)


def annotate_residue_kinematics(restype):
    return annotate_residue_rotamer_kinematics(
        restype, NativePosePlanner().inverse_kinematics
    )


def prepare_rotamer_kinematics(packed_block_types):
    return prepare_pbt_rotamer_kinematics(
        packed_block_types, inverse_kinematics=NativePosePlanner().inverse_kinematics
    )


def prepare_block_group_kinematics(block_types, links, *, anchor=0):
    return prepare_block_group_rotamer_kinematics(
        block_types,
        links,
        anchor=anchor,
        inverse_kinematics=NativePosePlanner().inverse_kinematics,
    )


def prepare_atom_copy_plan(packed_block_types, samplers):
    return prepare_pbt_atom_copy_plan(
        packed_block_types,
        samplers,
        inverse_kinematics=NativePosePlanner().inverse_kinematics,
        idx_dtype_name="int32",
    )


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
                *request.kernel_args,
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


@attr.s(auto_attribs=True, frozen=True)
class NaChiRotamerSampler(NaChiSamplerBase):
    """Sample DNA/RNA glycosidic and proton chi with the scoring distributions."""

    params: dict
    element_for_atom_type: dict
    chi_sample_level: int = 0
    sample_syn: bool = True
    chi_sample_expanded_limit: int = DEFAULT_CHI_SAMPLE_LIMIT
    chi_sample_limit: int = DEFAULT_CHI_SAMPLE_LIMIT
    _parameter_database: object = attr.ib(
        default=None, init=False, repr=False, eq=False
    )

    def __attrs_post_init__(self):
        if self.chi_sample_level not in CHI_STEPS:
            raise ValueError("NA chi sample level must be in 0..4")
        copied = copy.deepcopy(self.params)
        for value in copied.values():
            if isinstance(value, np.ndarray):
                value.setflags(write=False)
        exp, lim = chi_sample_budget(
            self.chi_sample_expanded_limit, self.chi_sample_limit
        )
        object.__setattr__(self, "params", copied)
        object.__setattr__(
            self, "element_for_atom_type", dict(self.element_for_atom_type)
        )
        object.__setattr__(self, "sample_syn", bool(self.sample_syn))
        object.__setattr__(self, "chi_sample_expanded_limit", exp)
        object.__setattr__(self, "chi_sample_limit", lim)

    @classmethod
    def from_database(
        cls,
        parameter_database,
        *,
        chi_sample_level=0,
        sample_syn=True,
        expanded_limit=DEFAULT_CHI_SAMPLE_LIMIT,
        limit=DEFAULT_CHI_SAMPLE_LIMIT,
    ):
        sampler = cls(
            prepare_na_torsion_parameters(parameter_database.scoring.na_torsion),
            {a.name: a.element for a in parameter_database.chemical.atom_types},
            chi_sample_level=chi_sample_level,
            sample_syn=sample_syn,
            chi_sample_expanded_limit=expanded_limit,
            chi_sample_limit=limit,
        )
        object.__setattr__(sampler, "_parameter_database", parameter_database)
        return sampler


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


@attr.s(auto_attribs=True)
class ConjugatedChiSampler(ConjugatedChiSamplerBase):
    """Sample linked covalent-group members together."""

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
        current = self._measure_group_angles(pose, group, columns).astype(
            pose.coords.dtype
        )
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
        _, plans, groups, counts, choices, rows, correlated = self._plan_group_samples(
            pose, task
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
