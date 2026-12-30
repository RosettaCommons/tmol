"""Consolidated JAX conformer samplers and rotamer kinematics helpers."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any  # noqa: F401 - inherited constructor annotations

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
from tmol_core.pack.chi import (
    DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT,
    DEFAULT_CHI_SAMPLE_LIMIT,
)
from tmol_core.pack.conjugated import (
    _lru_cache_on,
    group_torsion_nodes,
    register_conjugated_group_sampler,
)
from tmol_core.pack.dunbrack import (
    DunbrackSamplingMetadata,
    pack_dunbrack_sampler_metadata,
    prepare_dunbrack_sampler_residue,
)
from tmol_core.pack.fingerprint import prepare_sampler_fingerprints
from tmol_core.pack.kinematics import (
    annotate_residue_rotamer_kinematics,
    prepare_block_group_rotamer_kinematics,
    prepare_pbt_rotamer_kinematics,
)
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
from tmol_jax.database import ParameterDatabase
from tmol_jax.kinematics.pose import NativePosePlanner
from tmol_jax.score._native import atom_downstream_of_conn
from tmol_jax.score.constraint import torsion
from tmol_jax.score.terms import _prepare_dunbrack_snapshot
from ._native import SamplingStorage, sample_chi

_LIMIT = DEFAULT_CHI_SAMPLE_LIMIT
_EXPANDED_LIMIT = DEFAULT_CHI_SAMPLE_EXPANDED_LIMIT
_SAMPLING_STORAGE = WeakIdentityLRU(capacity=8)
_DUNBRACK_META = WeakIdentityLRU(capacity=8)


def _inverse_kin():
    return NativePosePlanner().inverse_kinematics


def annotate_residue_kinematics(restype):
    return annotate_residue_rotamer_kinematics(restype, _inverse_kin())


def prepare_rotamer_kinematics(packed_block_types):
    return prepare_pbt_rotamer_kinematics(
        packed_block_types, inverse_kinematics=_inverse_kin()
    )


def prepare_block_group_kinematics(block_types, links, *, anchor=0):
    return prepare_block_group_rotamer_kinematics(
        block_types, links, anchor=anchor, inverse_kinematics=_inverse_kin()
    )


def prepare_atom_copy_plan(packed_block_types, samplers):
    keyed = (
        DunbrackChiSampler,
        OptHSampler,
        NaChiRotamerSampler,
        ConjugatedChiSampler,
    )
    return prepare_sampler_fingerprints(
        packed_block_types, samplers, packed_block_types.chem_db, keyed_types=keyed
    )


class DunbrackChiSampler(ChiSampler):
    """Prepare and sample library or explicit chi on native CPU/CUDA."""

    _cast_chi_to_coords_dtype = False
    samples_after_other_samplers = False

    def __init__(self, tables, *, expanded_limit=_LIMIT, limit=_LIMIT):
        self._initialize(expanded_limit=expanded_limit, limit=limit)
        self._tables = copy.deepcopy(tables).freeze_arrays()
        t = self._tables
        self.metadata = DunbrackSamplingMetadata(
            t.all_table_indices,
            t.scoring_db_aux["nchi_for_table_set"],
            t.sampling_db["n_rotamers_for_tableset"],
        )

    def _initialize(self, *, expanded_limit=_LIMIT, limit=_LIMIT):
        self._tables = self._pending_library = self._snapshot_hash = None
        self._parameter_database = self._native_storage = None
        self._metadata_cache = PreparationCache()
        self.expanded_limit, self.limit = chi_sample_budget(expanded_limit, limit)

    @classmethod
    def from_database(cls, parameter_database, **limits):
        """Snapshot Dunbrack tables for placement on the pose device at sampling."""
        sampler = cls.__new__(cls)
        sampler._initialize(**limits)
        raw = parameter_database.scoring.dunbrack
        if is_deeply_immutable(raw):
            library = raw
            meta = _DUNBRACK_META.get_or_create(
                raw, (), lambda: DunbrackSamplingMetadata.from_database(raw)
            )
        else:
            library = copy.deepcopy(raw)
            meta = DunbrackSamplingMetadata.from_database(library)
        sampler.metadata, sampler._snapshot_hash = meta, _content_hash(library)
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

    def _annotation_key(self):
        return self.metadata, self.expanded_limit, self.limit

    def annotate_packed_block_types(self, packed_block_types):
        types = packed_block_types.active_block_types
        key = AnnotationKey.from_sources(
            self.metadata,
            packed_block_types.chem_db,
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
        _, task, sampler_idx = _selection_inputs(
            self, pose_stack, task, check_database=True
        )
        pbt, dev = pose_stack.packed_block_types, pose_stack.coords.device
        dt, flat_coords = pose_stack.coords.dtype, pose_stack.coords.reshape(-1, 3)
        configured = self
        if task.chi_sample_budget is not None:
            configured = copy.copy(self)
            configured.expanded_limit, configured.limit = task.chi_sample_budget
        metadata = configured.annotate_packed_block_types(pbt)

        def measure_frozen(indices):
            measured = np.full(len(indices), np.nan, dtype=dt)
            valid = np.all(indices >= 0, axis=1)
            if np.any(valid):
                atoms = flat_coords[jax.device_put(indices[valid], dev)]
                measured[valid] = np.asarray(torsion(atoms)).reshape(-1)
            return measured

        req = build_dunbrack_request(
            pose_stack,
            task,
            metadata,
            sampler_idx,
            atom_downstream_of_conn(pbt),
            to_numpy_many=lambda *arrs: tuple(map(np.asarray, arrs)),
            real_dtype=dt,
            measure_frozen=measure_frozen,
        )
        with jax.default_device(dev):
            if not len(req.bbt_to_gbt):
                shp, z, i32 = (0, req.max_n_chi), jnp.zeros, jnp.int32
                return z(req.n_gbt, i32), z(0, i32), z(shp, i32), z(shp, dt)
            if self._native_storage is None:
                self._native_storage = _SAMPLING_STORAGE.get_or_create(
                    self.tables, (), lambda: SamplingStorage(self.tables)
                )
            max_s = max(task.chi_sample_budget or (0,))
            stor = self._native_storage
            counts, _, identities, chi = sample_chi(
                stor, flat_coords, *req.kernel_args, max_samples_per_restype=max_s
            )
            # The request owns host row indices; upload only the merged rows.
            sel, rows = req.bbt_to_gbt, np.asarray(identities)
            out_counts = np.zeros(req.n_gbt, np.int32)
            out_counts[sel] = np.asarray(counts)
            gbt = sel[rows].astype(np.int32, copy=False)
            btypes = req.block_type_ind_for_bbt[rows]
            defining = metadata.chi_defining_atom[btypes].astype(np.int32, copy=False)
            res = jax.device_put((out_counts, gbt, defining), chi.device)
            if (pad := req.max_n_chi - chi.shape[1]) > 0:
                padded = np.pad(np.asarray(chi), ((0, 0), (0, pad)))
                chi = jax.device_put(padded, chi.device)
            return (*res, chi)


@attr.s(auto_attribs=True, frozen=True)
class NaChiRotamerSampler(NaChiSamplerBase):
    """Sample DNA/RNA glycosidic and proton chi with the scoring distributions."""

    _parameter_database: object = attr.ib(
        default=None, init=False, repr=False, eq=False
    )

    def __attrs_post_init__(self):
        super().__attrs_post_init__()
        copied = copy.deepcopy(self.params)
        for v in copied.values():
            if isinstance(v, np.ndarray):
                v.setflags(write=False)
        object.__setattr__(self, "params", copied)
        object.__setattr__(
            self, "element_for_atom_type", dict(self.element_for_atom_type)
        )

    @classmethod
    def from_database(
        cls,
        parameter_database,
        *,
        chi_sample_level=0,
        sample_syn=True,
        expanded_limit=_EXPANDED_LIMIT,
        limit=_LIMIT,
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
    forest = repeat_local_kinforest(tree, count).T
    lay = SimpleNamespace(
        total=len(tree.id) * count, forest=forest, nodes=nodes, scans=scans, gens=gens
    )
    return ConformerGeometry(lay, device)


@attr.s(auto_attribs=True)
class ConjugatedChiSampler(ConjugatedChiSamplerBase):
    """Sample linked covalent-group members together."""

    def _group_geometry(self, pose, group, count):
        pbt = pose.packed_block_types
        types = tuple(int(pose.block_type_ind[group.pose, b]) for b in group.blocks)

        def build():
            tree, offs = prepare_block_group_kinematics(
                [pbt.active_block_types[i] for i in types], group.links
            )
            dev = pose.device
            return tree, offs, _group_geom(tree, 1, dev), _group_geom(tree, count, dev)

        return _lru_cache_on(
            pbt, "_group_geometry", (types, group.links, count, pose.device), build
        )

    def group_coordinates(self, pose, group, columns, conformers):
        sizes = [pose.block_type(group.pose, b).n_atoms for b in group.blocks]
        n_atoms, dt, dev = sum(sizes), pose.coords.dtype, pose.device
        chunk = max(1, 4096 // n_atoms)
        if len(conformers) > chunk:
            parts = [
                self.group_coordinates(pose, group, columns, conformers[i : i + chunk])
                for i in range(0, len(conformers), chunk)
            ]
            return jnp.concatenate(parts)
        if not len(conformers):
            return jnp.empty((0, n_atoms, 3), dt, device=dev)
        tree, offsets, one, many = self._group_geometry(pose, group, len(conformers))
        p_coords = pose.coords[group.pose]
        blk_offs = np.asarray(pose.block_coord_offset[group.pose])
        coords = jnp.concatenate(
            [
                p_coords[(o := int(blk_offs[b])) : o + sz]
                for b, sz in zip(group.blocks, sizes)
            ]
        )
        current = self._measure_group_angles(pose, group, columns).astype(dt)
        nodes = group_torsion_nodes(tree, columns, int(offsets[-1]))
        with jax.default_device(dev):
            dofs = one.inverse(coords)
            stacked = jnp.broadcast_to(dofs, (len(conformers),) + dofs.shape)
            stacked = stacked.at[:, nodes, 3].set(
                dofs[nodes, 3] + (jnp.asarray(conformers, dt) - current)
            )
            flat = jnp.concatenate((dofs[:1], stacked[:, 1:].reshape(-1, 9)))
            return many.forward(flat).reshape(len(conformers), n_atoms, 3)

    def create_samples_for_poses(self, pose, task):
        _, plans, groups, counts, choices, rows, correlated = self._plan_group_samples(
            pose, task
        )
        folded = [self.group_coordinates(pose, *entry) for entry in groups]
        pieces = []
        for gi, ow, _, _ in rows:
            offs = plans[gi].topology.offsets
            pieces.append(folded[gi][:, offs[ow] : offs[ow + 1]].reshape(-1, 3))
        with jax.default_device(pose.device):
            coords = (
                jnp.concatenate(pieces)
                if pieces
                else jnp.empty((0, 3), pose.coords.dtype)
            )
        counts, choices = jax.device_put((counts, choices), pose.device)
        payload = {"conformer_coordinates": coords, "correlated_gbts": correlated}
        return counts, choices, payload


def add_conjugated_group_sampler(task, sampler=None, exclude=()):
    pose = task.pose_stack
    return register_conjugated_group_sampler(
        task,
        conjugated_groups(pose),
        pose.block_type_ind.shape,
        sampler=sampler,
        exclude=exclude,
        make_sampler=lambda lib: ConjugatedChiSampler(library_sampler=lib),
        mask_to_device=lambda arr: arr,
        is_passthrough_sampler=lambda s: type(s)
        in (FallbackSampler, IncludeCurrentSampler),
        library_predicate=lambda s: isinstance(s, DunbrackChiSampler),
    )


def default_dunbrack_chi_sampler(
    *, device: jax.Device | str | None = None
) -> DunbrackChiSampler:
    """Build a sampler from the default parameter database."""
    return create_dunbrack_sampler_from_database(
        ParameterDatabase.get_default(), device=device
    )


def create_dunbrack_sampler_from_database(
    param_db: ParameterDatabase, *, device: jax.Device | str | None = None
) -> DunbrackChiSampler:
    """Build a host sampler. JAX places tables on the pose device at sampling."""
    del device
    return DunbrackChiSampler.from_database(param_db)
