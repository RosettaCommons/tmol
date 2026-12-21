"""Standard JAX energy terms over shared ``tmol_core.scoring``."""

from operator import attrgetter
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.chemical.bonds import pack_bond_topology
from tmol_core.database.content_hash import _content_hash
from tmol_core.pack.streaming import block_pair_count
from tmol_core.pose.bond_separation import InterBlockBondsepData
from tmol_core.scoring.backbone_torsion import (
    BackboneTorsionPreparation,
    prepare_backbone_tables,
)
from tmol_core.scoring.channels import bind_score_terms
from tmol_core.scoring.count_pair import packed_ljlk_distances
from tmol_core.scoring.dunbrack import prepare_dunbrack_tables
from tmol_core.scoring.dunbrack_topology import (
    active_scoring_libraries,
    scoring_library_indices,
    pack_dunbrack_blocks,
    prepare_dunbrack_block,
)
from tmol_core.scoring.elec import (
    charge_override_settings,
    prepare_electrostatic_parameters,
)
from tmol_core.scoring.hbond import (
    hbond_base_inputs,
    hbond_tables,
    native_hbond_parameters,
    prepare_hbond_palette,
)
from tmol_core.scoring.ljlk import (
    LJLKOptions,
    ljlk_palette_fields,
    native_ljlk_type_parameters,
    native_ljlk_global_parameters,
)
from tmol_core.scoring.lk_ball import (
    WATER_TORSION_FIELDS,
    lk_ball_tables,
    water_tables,
    native_lk_ball_global_parameters,
    native_water_gen_global_parameters,
    prepare_lk_ball_palette,
)
from tmol_core.scoring.na_torsion import _block_type_params
from tmol_core.scoring.na_torsion_params import (
    NA_NATIVE_PARAMETER_FIELDS,
    NA_SCALAR_ATTRIBUTE_FIELDS,
    pack_na_block_parameters,
    prepare_na_torsion_parameters,
)
from tmol_core.scoring.na_torsion_topology import prepare_na_torsion_topology
from tmol_core.scoring.plan import (
    PairTopology,
    elec_tables,
    fused_radial_tables,
    ljlk_tables,
    rotamer_indices,
)
from tmol_core.scoring.ref import reference_energies
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax._dlpack import dlpack_call_ffi
from tmol_jax._ffi import stage
from tmol_jax.score._execution import zero_scores
from tmol_jax.score._native import (
    PreciseTermState,
    atom_downstream_of_conn,
    bonded_pose_arguments,
    coordinate_energy,
    fit_bspline_coefficients,
    fit_bspline_tables,
    hbond_neighbor_reach,
    pose_arguments,
    precise_coordinate_energy,
)
from tmol_jax.score.energy_term import EnergyTerm, _NativeEnergyTerm, prepared_palette

_DUN_TABLES = WeakIdentityLRU(capacity=16)
_DUN_DEVICE_TABLES = WeakIdentityLRU(capacity=16)


class NaTorsionTermState(NamedTuple):
    parameters: tuple
    attributes: dict


def _validate_native_connections(pbt):
    if pbt.max_n_conn > 12:
        raise NotImplementedError(
            "native nonbonded scoring supports at most 12 ports per residue"
        )


def _ljlk_fields(pbt, database):
    return prepared_palette(
        pbt, database, "ljlk_fields", lambda: ljlk_palette_fields(pbt, database)
    )


def _pose_topology(pose, *, spatial=True):
    """Build the native indices without requiring neighbor tables for bonded terms."""
    pose = pose._snapshot_host_topology()
    key = "native_nonbonded_topology" if spatial else "native_bonded_topology"
    return pose._cached(key, lambda: _build_pose_topology(pose, spatial))


def _build_pose_topology(pose, spatial):
    offsets, first, indices, connections = pose_arguments(pose)
    poses, blocks = indices.shape
    if spatial:
        _validate_native_connections(pose.packed_block_types)
        near, sep = pose.near_blocks, pose.bondsep
    else:
        empty = InterBlockBondsepData.empty(
            poses, blocks, connections.shape[2], n_slots=0
        )
        near, sep = empty.near_blocks, empty.bondsep
    return jax.device_put(
        PairTopology(
            offsets,
            first,
            indices,
            connections,
            np.tile(np.arange(blocks, dtype=np.int32), poses),
            np.repeat(np.arange(poses, dtype=np.int32), blocks),
            near,
            sep,
            pose.packed_block_types.n_atoms,
        ),
        device=pose.coords.device,
    )


def pose_block_neighbors(coords, topology, reach, movable_blocks=None):
    """Compute compact block neighbors once as a non-differentiated index buffer."""
    offsets, block_ind, pose_ind, block_types, n_atoms = topology
    poses, blocks = block_types.shape
    capacity = 1 + block_pair_count(poses, blocks)

    @jax.custom_jvp
    def compute(x):
        operands = (x, offsets, block_ind, pose_ind, block_types, n_atoms)
        if movable_blocks is not None:
            operands = (*operands, movable_blocks)
        return stage(
            operands,
            "tmol_pose_block_neighbors",
            (
                jax.ShapeDtypeStruct((capacity,), jnp.int32),
                jax.ShapeDtypeStruct((poses, blocks, 4), x.dtype),
            ),
            0,
            reach=np.float64(reach),
        )[0]

    @compute.defjvp
    def compute_jvp(primals, tangents):
        return compute(primals[0]), jnp.zeros((capacity,), jax.dtypes.float0)

    return compute(coords)


radial_rotamer_inputs = attrgetter(
    "coord_offset_for_rot",
    "block_ind_for_rot",
    "pose_for_rot",
    "block_type_ind_for_rot",
    "first_rot_block_type",
    "rot_offset_for_block",
)


def _radial_inputs(pose, rotamers):
    t = _pose_topology(pose)
    indices = (
        (
            t.coord_offset_for_rot,
            t.rot_offset_for_block,
            t.block_ind_for_rot,
            t.pose_for_rot,
            t.first_rot_block_type,
        )
        if rotamers is None
        else radial_rotamer_inputs(rotamers)
    )
    return (*indices, t.near_blocks, t.bondsep, t.n_atoms)


def _elec_chemistry(pose, database):
    pbt, device = pose.packed_block_types, pose.coords.device
    types = pbt.active_block_types

    def prepare():
        elec = prepare_electrostatic_parameters(
            types,
            pbt.max_n_atoms,
            database.scoring.elec,
            database.scoring.genbonded.rosetta_typed,
            chem_db=pbt.chem_db,
        )
        arrays = (*elec_tables(pbt, elec), elec.global_parameters)
        return jax.device_put(arrays, device), float(elec.global_parameters[0, 4])

    return prepared_palette(
        pbt,
        database,
        "elec_native",
        prepare,
        device=device,
        settings=charge_override_settings(types),
    )


def _ljlk_chemistry(pose, database, soft_repulsive):
    pbt, device = pose.packed_block_types, pose.coords.device

    def prepare():
        params = native_ljlk_type_parameters(_ljlk_fields(pbt, database))
        paths, generic = packed_ljlk_distances(
            pbt.active_block_types,
            pbt.max_n_atoms,
            database.scoring.genbonded.rosetta_typed,
        )
        atom_types = pbt.atom_types
        if atom_types.dtype != np.int32:
            atom_types = check_int32(atom_types, "LJ/LK atom type indices exceed int32")
        arrays = ljlk_tables(pbt, atom_types, paths, generic, params)
        # Standard and soft repulsion differ by one scalar in the global row.
        gp = database.scoring.ljlk.global_parameters
        standard = native_ljlk_global_parameters(gp)
        soft = native_ljlk_global_parameters(gp, soft_repulsive=True)
        return jax.device_put((arrays, standard, soft), device), float(standard[0, 0])

    (arrays, standard, soft), reach = prepared_palette(
        pbt, database, "ljlk_native", prepare, device=device
    )
    return (*arrays, soft if soft_repulsive else standard), reach


def prepare_nonbonded(pose, database, *, soft_repulsive=False, rotamers=None):
    topo = _radial_inputs(pose, rotamers)
    ljlk, lj_reach = _ljlk_chemistry(pose, database, soft_repulsive)
    elec, elec_reach = _elec_chemistry(pose, database)
    params = (*topo, *fused_radial_tables(ljlk, elec))
    precise = pose.coords.device.platform == "gpu"
    return PreciseTermState(params, precise, max(lj_reach, elec_reach))


def _pair_energy(
    target,
    coords,
    state,
    channels,
    *,
    neighbors,
    weights=None,
    block_slot=None,
    fixed_reach=False,
):
    """Call a pair kernel with optional channel weights and shared neighbors."""
    params = state.parameters
    if weights is not None:
        target += "_weighted"
        params += (jnp.asarray(weights, dtype=coords.dtype),)
        channels = 1

    # Radial pairs use the rotamer offsets. HBond and water kernels also
    # size a per-atom workspace and take their block table at different slots.
    blocks = params[1 if block_slot is None else block_slot].shape[1]
    if neighbors is not None:
        params += (jax.lax.stop_gradient(neighbors),)
        blocks = 0
    dims = (coords.shape[0], blocks)
    with_atoms = (*dims, coords.shape[1])
    return precise_coordinate_energy(
        target,
        coords,
        params,
        precise=state.precise_gradient,
        channels=channels,
        dimensions=dims if block_slot is None else with_atoms,
        precise_dimensions=with_atoms,
        attributes=None if fixed_reach else {"reach": np.float64(state.reach)},
    )


def nonbonded_energy(coords, state, weights=None, *, neighbors=None):
    return _pair_energy(
        "tmol_nonbonded", coords, state, 4, neighbors=neighbors, weights=weights
    )


class _PairEnergyTerm(_NativeEnergyTerm):
    _block_slot = None

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        def prepare():
            return self._pair_parameters(pose_stack, None)

        # Radial tables carry their own cache key, including charge overrides.
        params, reach = (
            prepare()
            if self._native.family == "atom_pair"
            else self._prepared_pose(pose_stack, prepare)
        )
        return self._bind_pair(params, pose_stack.coords.device, reach)

    @classmethod
    def _bind_pair(cls, params, device, reach):
        """Bind live or restored tables using the registered kernel's precision."""
        precise = device.platform == "gpu" and not cls._native.charged
        return PreciseTermState(params, precise, reach)

    @classmethod
    def evaluate(cls, term_state, coords, *, neighbors=None):
        provided = cls.score_types_provided()
        values = _pair_energy(
            cls._target,
            coords,
            term_state,
            len(provided),
            neighbors=neighbors,
            block_slot=cls._block_slot,
            # HBond uses the native cutoff and takes no reach attribute.
            fixed_reach=cls._native.family == "hbond",
        )
        return (
            {provided[0]: values} if len(provided) == 1 else dict(zip(provided, values))
        )


class _IndependentNonbondedTerm(_PairEnergyTerm):
    soft_repulsive = False

    def _radial_tables(self, pose_stack):
        if self._native.charged:
            chem, reach = _elec_chemistry(pose_stack, self.param_db)
            pose_stack.packed_block_types.elec_partial_charge = chem[0]
            return chem, reach
        return _ljlk_chemistry(pose_stack, self.param_db, self.soft_repulsive)

    def _pair_parameters(self, pose, rotamers):
        topo = _radial_inputs(pose, rotamers)
        chem, reach = self._radial_tables(pose)
        return (*topo, *chem), reach


class ElecEnergyTerm(_IndependentNonbondedTerm):
    """Electrostatics with the charge-pair layout."""


class LJLKEnergyTerm(LJLKOptions, _IndependentNonbondedTerm):
    """Lennard-Jones and solvation with optional soft repulsion."""


def prepare_hbond_metadata(pbt, database):
    return prepared_palette(
        pbt,
        database,
        "hbond",
        lambda: prepare_hbond_palette(
            pbt.active_block_types,
            pbt.max_n_atoms,
            database.chemical,
            database.scoring.hbond,
        ),
    )


def prepare_bond_metadata(pbt):
    return prepared_palette(
        pbt,
        pbt.chem_db,
        "bonds",
        lambda: pack_bond_topology(pbt.active_block_types, max_n_atoms=pbt.max_n_atoms),
    )


class HBondEnergyTerm(_PairEnergyTerm):
    _block_slot = 2

    def _pair_parameters(self, pose, rotamers):
        database = self.param_db
        pbt, device = pose.packed_block_types, pose.coords.device
        topo = _pose_topology(pose)

        def build_chem():
            _, hb = prepare_hbond_metadata(pbt, database)
            bonds = prepare_bond_metadata(pbt)
            params = native_hbond_parameters(database.chemical, database.scoring.hbond)
            return jax.device_put(
                (
                    hbond_tables(pbt, hb, bonds),
                    params["pair_param_table"],
                    np.ascontiguousarray(params["pair_poly_table"]).view(np.uint8),
                    params["global_param_table"],
                ),
                device=device,
            )

        tables, *params = prepared_palette(
            pbt, database, "hbond", build_chem, device=device
        )
        if rotamers is None:
            view, extra = topo, ()
            n_coords = pose.coords.shape[0] * pose.coords.shape[1]
        else:
            view = rotamers
            extra = (jax.device_put(rotamers.block_type_ind_for_rot, device=device),)
            n_coords = rotamers.coords.shape[0]
        base = (*rotamer_indices(view), topo.connections)
        inds = dlpack_call_ffi(
            "tmol_hbond_base_indices",
            (*base, *hbond_base_inputs(tables), *extra),
            jax.ShapeDtypeStruct((n_coords, 3), np.int32),
            attrs={
                "operation": int(rotamers is not None),
                "extent": n_coords,
                "width": 0,
            },
        )
        layout = (*base, topo.near_blocks, topo.bondsep)
        return (*layout, *tables, *params, inds, *extra), hbond_neighbor_reach()


water_inputs = attrgetter(
    "coord_offset_for_rot",
    "pose_for_rot",
    "block_ind_for_rot",
    "first_rot_block_type",
    "rot_offset_for_block",
)


class LKBallEnergyTerm(_PairEnergyTerm):
    _block_slot = 3

    def _pair_parameters(self, pose, rotamers):
        database = self.param_db
        pbt, device = pose.packed_block_types, pose.coords.device
        topo = _pose_topology(pose)
        gp = database.scoring.ljlk.global_parameters

        def build_chem():
            def meta():
                hb_b, hb_p = prepare_hbond_metadata(pbt, database)
                lk = prepare_lk_ball_palette(pbt, hb_b, _ljlk_fields(pbt, database))
                return hb_p, lk

            hb, lk = prepared_palette(pbt, database, "lk_ball", meta)
            bonds = prepare_bond_metadata(pbt)
            prefix = water_tables(
                pbt,
                hb,
                native_water_gen_global_parameters(gp),
                (
                    np.asarray(getattr(gp, name), np.float32)
                    for name in WATER_TORSION_FIELDS
                ),
                bonds,
            )
            suffix = lk_ball_tables(
                lk, bonds["bond_separation"], native_lk_ball_global_parameters(gp)
            )
            return jax.device_put((prefix, suffix), device=device)

        prefix, suffix = prepared_palette(
            pbt, database, "lk_ball", build_chem, device=device
        )
        view = topo if rotamers is None else rotamers
        params = (
            *water_inputs(view),
            topo.connections,
            *prefix,
            topo.near_blocks,
            topo.bondsep,
            *suffix,
        )
        if rotamers is not None:
            params += (rotamers.block_type_ind_for_rot, rotamers.group_for_block)
        return params, float(gp.max_dis)

    @classmethod
    def weighted_energy(cls, term_state, coords, weights, *, neighbors=None):
        return _pair_energy(
            cls._target,
            coords,
            term_state,
            4,
            neighbors=neighbors,
            weights=weights,
            block_slot=cls._block_slot,
        )


def prepare_dunbrack_parameters(database, *, table_indices=None, include_sampling=True):
    lib = database.scoring.dunbrack
    return _prepare_dunbrack_snapshot(
        lib,
        lib,
        _content_hash(lib),
        table_indices=table_indices,
        include_sampling=include_sampling,
    )


def _prepare_dunbrack_snapshot(
    owner, library, content_id, *, table_indices=None, include_sampling=True
):
    if table_indices is not None:
        table_indices = tuple(sorted(set(table_indices)))

    def prepare():
        return prepare_dunbrack_tables(
            library,
            fit_bspline_tables,
            include_sampling=include_sampling,
            table_indices=table_indices,
        ).freeze_arrays()

    return _DUN_TABLES.get_or_create(
        owner, (content_id, table_indices, bool(include_sampling)), prepare
    )


def prepare_dunbrack_blocks(pbt, tables):
    """Use the same library-specific block layout for scoring and plan export."""

    def prepare():
        params = tables.block_parameters
        return pack_dunbrack_blocks(
            [prepare_dunbrack_block(bt, *params) for bt in pbt.active_block_types]
        )

    return prepared_palette(pbt, tables, "dunbrack_blocks", prepare)


def native_parameters(arrays, dtype, device):
    out = []
    for a in arrays:
        arr = np.asarray(a)
        if np.issubdtype(arr.dtype, np.integer):
            arr = check_int32(arr, "native Dunbrack indices exceed int32")
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(dtype, copy=False)
        out.append(jax.device_put(arr, device=device))
    return tuple(out)


def device_dunbrack_tables(tables, dtype, device):
    return _DUN_DEVICE_TABLES.get_or_create(
        tables,
        (np.dtype(dtype), device),
        lambda: native_parameters(tables.scoring_db.values(), dtype, device),
    )


class DunbrackEnergyTerm(_NativeEnergyTerm):
    _workspace_target = "tmol_dunbrack_energy"
    _dimensions = classmethod(lambda cls, p, c: (p[0].size, p[24].shape[1], c.shape[0]))
    _precise_dimensions = classmethod(
        lambda cls, p, c: (
            p[0].size,
            p[24].shape[1],
            c.shape[0],
            c.shape[0] * c.shape[1],
        )
    )

    def setup_for_pose_stack(self, pose_stack, pbt=None, *, additional_block_types=()):
        pbt = pose_stack.packed_block_types if pbt is None else pbt

        def prepare():
            lookup_ids = self._prepared(
                "scoring_libraries",
                lambda: scoring_library_indices(
                    pbt.active_block_types, self.param_db.scoring.dunbrack
                ),
                *pbt.scoring_sources,
            )
            table_inds = active_scoring_libraries(
                lookup_ids, pose_stack.block_type_ind, *additional_block_types
            )
            if not table_inds:
                return PreciseTermState(())
            params = self._prepared(
                "device_parameters",
                lambda: self._packed_parameters(
                    pbt, pose_stack.coords.dtype, table_inds
                ),
                *pbt.scoring_sources,
                settings=(
                    pbt.max_n_atoms,
                    pbt.max_n_conn,
                    pbt.n_atoms.device,
                    pose_stack.coords.dtype,
                    table_inds,
                ),
            )
            return (
                PreciseTermState(
                    pose_arguments(pose_stack) + params,
                    pose_stack.coords.device.platform == "gpu",
                )
                if params
                else PreciseTermState(())
            )

        if not additional_block_types and pbt is pose_stack.packed_block_types:
            return self._prepared_pose(pose_stack, prepare)
        return prepare()

    def _packed_parameters(self, pbt, coord_dtype, table_indices):
        tables = prepare_dunbrack_parameters(
            self.param_db, table_indices=table_indices, include_sampling=False
        )
        blocks = prepare_dunbrack_blocks(pbt, tables)
        if not np.any(blocks["rotamer_table_set"] >= 0):
            return ()
        dev = pbt.n_atoms.device
        return (
            native_parameters((atom_downstream_of_conn(pbt),), coord_dtype, dev)
            + device_dunbrack_tables(tables, coord_dtype, dev)
            + native_parameters(blocks.values(), coord_dtype, dev)
        )


class _PaletteEnergyTerm(_NativeEnergyTerm):
    """Transfer shared host tables once per palette, database and device."""

    def __init__(self, param_db):
        super().__init__(param_db)
        self.setup_native(param_db)

    @classmethod
    def _precise_dimensions(cls, parameters, coords):
        return coords.shape[:2] if cls._native.family == "bonded" else None

    def setup_for_pose_stack(self, pose_stack, pbt=None, *, include_empty=False):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        dev = pose_stack.coords.device
        bonded = self._native.family == "bonded"

        def prepare():
            tables = self.prepare_native(pbt)
            if bonded:
                return None, jax.device_put(tables, device=dev)
            inputs = self.native_inputs(
                tables,
                connection_atoms=pbt.conn_atoms,
                downstream=lambda: atom_downstream_of_conn(pbt),
            )
            return tables, jax.device_put(inputs, device=dev)

        def prepare_pose():
            if not include_empty and not self.applies_to_pose(
                pbt, pose_stack.block_type_ind
            ):
                return ()
            host, chem = prepared_palette(
                pbt,
                self.param_db,
                self._term_key,
                prepare,
                device=dev,
                settings=self.preparation_settings,
            )
            if not bonded and (not include_empty or self.validate is not None):
                indices = np.asarray(pose_stack.block_type_ind)
                connections = np.asarray(pose_stack.inter_residue_connections)
                if not include_empty and not self.active(indices, connections, host):
                    return ()
                if self.validate is not None:
                    self.validate(indices, connections, host)
            if bonded:
                return PreciseTermState(
                    bonded_pose_arguments(pose_stack, pbt) + chem, dev.platform == "gpu"
                )
            return pose_arguments(pose_stack) + chem

        if not include_empty and pbt is pose_stack.packed_block_types:
            return self._prepared_pose(pose_stack, prepare_pose)
        return prepare_pose()


class BackboneTorsionEnergyTerm(_NativeEnergyTerm):
    _dimensions = classmethod(lambda cls, p, c: (c.shape[0],))
    _precise_dimensions = classmethod(
        lambda cls, p, c: (c.shape[0], c.shape[0] * c.shape[1])
    )

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        dev = pose_stack.coords.device

        def prepare():
            rama, omega = self.param_db.scoring.rama, self.param_db.scoring.omega_bbdep
            prep = self._prepared(
                "resolver",
                lambda: BackboneTorsionPreparation.from_database(rama, omega),
            )
            host = self._prepared(
                "packed",
                lambda: prep.prepare_packed(
                    [prep.prepare_block(bt) for bt in pbt.active_block_types]
                ),
                *pbt.scoring_sources,
            )
            rt, ot = self._prepared(
                "tables",
                lambda: prepare_backbone_tables(
                    rama.rama_tables, omega.bbdep_omega_tables, fit_bspline_coefficients
                ),
                settings=(fit_bspline_coefficients,),
            )
            return jax.device_put(
                (
                    atom_downstream_of_conn(pbt),
                    *host,
                    rt.tables,
                    np.concatenate((rt.bbstarts, rt.bbsteps), axis=1),
                    ot.tables,
                    np.concatenate((ot.bbstarts, ot.bbsteps), axis=1),
                ),
                device=dev,
            )

        chem = prepared_palette(pbt, self.param_db, "backbone", prepare, device=dev)
        return PreciseTermState(
            pose_arguments(pose_stack) + chem, dev.platform == "gpu"
        )


def na_block_parameters(pbt):
    def prepare():
        elements = {at.name: at.element for at in pbt.chem_db.atom_types}
        return pack_na_block_parameters(
            [_block_type_params(bt, elements) for bt in pbt.active_block_types]
        )

    return prepared_palette(pbt, pbt.chem_db, "na_blocks", prepare)


def na_parameter_state(database, device=None):
    params = prepare_na_torsion_parameters(database.scoring.na_torsion)
    return NaTorsionTermState(
        jax.device_put(
            tuple(params[n] for n in NA_NATIVE_PARAMETER_FIELDS), device=device
        ),
        {n: np.float64(params[n]) for n in NA_SCALAR_ATTRIBUTE_FIELDS},
    )


def na_packed_state(pbt, database, device):
    def prepare():
        packed = na_block_parameters(pbt)
        meta = jax.device_put(
            (
                np.asarray(atom_downstream_of_conn(pbt), np.int32),
                *packed.values(),
            ),
            device=device,
        )
        return meta, na_parameter_state(database, device)

    return prepared_palette(pbt, database, "na_torsion", prepare, device=device)


class NaTorsionEnergyTerm(EnergyTerm):
    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt

        def prepare():
            packed = na_block_parameters(pbt)
            bti, base = np.asarray(pose_stack.block_type_ind), packed["base"]
            if not np.any(base[bti[bti >= 0]] >= 0):
                return NaTorsionTermState((), {})
            if (
                max(bti.size, np.prod(pose_stack.coords.shape[:2]))
                > np.iinfo(np.int32).max
            ):
                raise ValueError("native NA topology exceeds int32 indexing")
            topo = prepare_na_torsion_topology(
                bti,
                *packed.values(),
                atom_downstream_of_conn(pbt),
                np.asarray(pose_stack.block_coord_offset),
                np.asarray(pose_stack.inter_residue_connections),
                pose_stack.coords.shape[1],
            )
            _, state = na_packed_state(pbt, self.param_db, pose_stack.coords.device)
            return NaTorsionTermState(
                jax.device_put(
                    tuple(
                        a.astype(np.int32) if a.dtype.kind == "i" else a for a in topo
                    ),
                    device=pose_stack.coords.device,
                )
                + state.parameters,
                state.attributes,
            )

        return (
            self._prepared_pose(pose_stack, prepare)
            if pbt is pose_stack.packed_block_types
            else prepare()
        )

    @classmethod
    def evaluate(cls, term_state, coords):
        vals = (
            coordinate_energy(
                "tmol_na_torsion",
                coords,
                term_state.parameters,
                channels=2,
                attributes=term_state.attributes,
            )
            if term_state.parameters
            else zero_scores(coords, (2, coords.shape[0]))
        )
        return dict(zip(cls.score_types_provided(), vals))


class _ResidueEnergyTerm(EnergyTerm):
    def __init__(self, param_db):
        super().__init__(param_db)
        self.setup_residue(param_db)

    def block_type_values(self, pbt):
        return np.asarray(
            [self.block_type_value(b) for b in pbt.active_block_types],
            dtype=np.float32,
        )

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        indices, device = pose_stack.block_type_ind, pose_stack.coords.device

        def prepare():
            values = self.block_type_values(pbt)
            return jax.device_put(reference_energies(indices, values)[1], device)

        if not self.cache_values or not isinstance(indices, jax.Array):
            return prepare()
        return self._prepared(
            "pose",
            prepare,
            pbt,
            *pbt.scoring_sources,
            indices,
            settings=(self._annotation_key(), device),
        )

    @classmethod
    def evaluate(cls, term_state, coords):
        return {cls.score_types()[0]: term_state.astype(coords.dtype)}


bind_score_terms(globals(), _PaletteEnergyTerm, _ResidueEnergyTerm)
