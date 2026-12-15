"""All 12 native/stock JAX energy terms over shared ``tmol_core.scoring``."""

from functools import partial
from typing import NamedTuple

import attr
import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.array import check_int32
from tmol_core.chemical.bonds import pack_bond_topology
from tmol_core.database.content_hash import _content_hash
from tmol_core.pose.bond_separation import InterBlockBondsepData
from tmol_core.scoring.atom_types import atom_type_parameters
from tmol_core.scoring.backbone_torsion import (
    BackboneTorsionPreparation,
    prepare_backbone_tables,
)
from tmol_core.scoring.cartbonded import CartBondedPreparation
from tmol_core.scoring.count_pair import packed_ljlk_distances
from tmol_core.scoring.disulfide import (
    native_disulfide_parameters,
    pack_disulfide_connections,
)
from tmol_core.scoring.dunbrack import prepare_dunbrack_lookup, prepare_dunbrack_tables
from tmol_core.scoring.dunbrack_topology import (
    dunbrack_scoring_table_indices,
    pack_dunbrack_blocks,
    prepare_dunbrack_block,
)
from tmol_core.scoring.elec import prepare_electrostatic_parameters
from tmol_core.chemical.constants import CONJUGATION_PREFIX
from tmol_core.scoring.genbonded import GenBondedPreparation
from tmol_core.scoring.hbond import (
    HBOND_TILE_FIELDS,
    LK_BALL_TILE_FIELDS,
    native_hbond_parameters,
    prepare_hbond_palette,
)
from tmol_core.scoring.ljlk import ljlk_type_parameters, native_ljlk_global_parameters
from tmol_core.scoring.lk_ball import (
    native_lk_ball_global_parameters,
    native_water_gen_global_parameters,
    prepare_lk_ball_palette,
)
from tmol_core.scoring.metal import MetalCoordinationPreparation, validate_donors
from tmol_core.scoring.na_torsion import _block_type_params
from tmol_core.scoring.na_torsion_params import (
    NA_NATIVE_PARAMETER_FIELDS,
    NA_SCALAR_ATTRIBUTE_FIELDS,
    pack_na_block_parameters,
    prepare_na_torsion_parameters,
)
from tmol_core.scoring.na_torsion_topology import prepare_na_torsion_topology
from tmol_core.scoring.ref import reference_energies, reference_weight
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._ffi import stage
from tmol_jax.score._native import (
    PreciseTermState,
    atom_downstream_of_conn,
    bonded_pose_arguments,
    coordinate_energy,
    fit_bspline_coefficients,
    hbond_neighbor_reach,
    pose_arguments,
    precise_coordinate_energy,
    register,
)
from tmol_jax.score.energy_term import EnergyTerm, _NativeEnergyTerm, prepared_palette
from tmol_jax.score.score_types import ScoreType

_DUN_TABLES = WeakIdentityLRU(capacity=16)
_DUN_DEVICE_TABLES = WeakIdentityLRU(capacity=16)
DunbrackTermState = PreciseTermState


class NonbondedState(NamedTuple):
    parameters: tuple
    reach: float
    precise_gradient: bool


class IndependentNonbondedState(NamedTuple):
    target: str
    channels: int
    parameters: tuple
    reach: float
    precise_gradient: bool


class NaTorsionTermState(NamedTuple):
    parameters: tuple
    attributes: dict


jax.tree_util.register_pytree_node(
    NonbondedState,
    lambda s: ((s.parameters,), (s.reach, s.precise_gradient)),
    lambda m, c: NonbondedState(c[0], *m),
)
jax.tree_util.register_pytree_node(
    IndependentNonbondedState,
    lambda s: ((s.parameters,), (s.target, s.channels, s.reach, s.precise_gradient)),
    lambda m, c: IndependentNonbondedState(*m[:2], c[0], *m[2:]),
)


def _pbt_bond_arrays(pbt, bonds):
    return (
        pbt.n_atoms,
        pbt.n_conn,
        pbt.conn_atoms,
        bonds["n_all_bonds"],
        bonds["all_bonds"],
        bonds["atom_all_bond_ranges"],
    )


# ---------------------------------------------------------------------------
# Nonbonded (LJLK + Elec) & shared block neighbors
# ---------------------------------------------------------------------------


def _validate_atom_type_order(pbt, names):
    if tuple(names[:-1]) != tuple(at.name for at in pbt.chem_db.atom_types):
        raise ValueError("scoring database atom-type order differs from pose chemistry")


def _validate_native_connections(pbt):
    if pbt.max_n_conn > 12:
        raise NotImplementedError(
            "native nonbonded scoring supports at most 12 ports per residue"
        )


def _ljlk_parameters(pose, database, *, soft_repulsive=False):
    pbt = pose.packed_block_types

    def prepare():
        names, flags = atom_type_parameters(database.chemical.atom_types)
        _validate_atom_type_order(pbt, names)
        lj = ljlk_type_parameters(names, database.scoring.ljlk)
        invalid = (
            frozenset(
                i
                for i, bt in enumerate(pbt.active_block_types)
                if any(a.atom_type in lj.invalid_type_parameters for a in bt.atoms)
            )
            if lj.invalid_type_parameters
            else frozenset()
        )
        return (
            lj.native_parameters(flags),
            native_ljlk_global_parameters(
                database.scoring.ljlk.global_parameters, soft_repulsive=soft_repulsive
            ),
            lj if invalid else None,
            invalid,
        )

    native_params, global_params, lj, invalid = prepared_palette(
        pbt, database, "ljlk_parameters", prepare, settings=(bool(soft_repulsive),)
    )
    if invalid:
        active = np.asarray(pose.block_type_ind)
        for idx in np.unique(active[active >= 0]):
            if int(idx) in invalid:
                lj.validate_block_type(pbt.active_block_types[idx])
    return native_params, global_params


def _electrostatic_parameters(pose, database):
    pbt = pose.packed_block_types
    types = pbt.active_block_types
    overrides = tuple(getattr(bt, "elec_partial_charges", None) for bt in types)
    return prepared_palette(
        pbt,
        database,
        "electrostatic_parameters",
        lambda: prepare_electrostatic_parameters(
            types,
            pbt.max_n_atoms,
            database.scoring.elec,
            database.scoring.genbonded.rosetta_typed,
            charge_overrides=overrides,
            chem_db=pbt.chem_db,
        ),
        settings=(
            tuple(None if r is None else tuple(sorted(r.items())) for r in overrides),
        ),
    )


def _ljlk_distances(pose, database):
    pbt, device = pose.packed_block_types, pose.coords.device
    return prepared_palette(
        pbt,
        database,
        "ljlk_distances",
        lambda: jax.device_put(
            packed_ljlk_distances(
                pbt.active_block_types,
                pbt.max_n_atoms,
                database.scoring.genbonded.rosetta_typed,
            ),
            device,
        ),
        device=device,
    )


def _pose_topology(pose, *, spatial=True):
    """Build the native indices without requiring neighbor tables for bonded terms."""
    cache_key = "_native_nonbonded_topology" if spatial else "_native_bonded_topology"
    cached = getattr(pose, cache_key, None)
    if cached is not None:
        return cached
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
    topology = jax.device_put(
        (
            offsets,
            first,
            np.tile(np.arange(blocks, dtype=np.int32), poses),
            np.repeat(np.arange(poses, dtype=np.int32), blocks),
            indices,
            near,
            sep,
        ),
        device=pose.coords.device,
    )
    if not spatial or all(isinstance(v, jax.Array) for v in (near, sep)):
        object.__setattr__(pose, cache_key, topology)
    return topology


def pose_block_neighbors(coords, topology, reach, movable_blocks=None):
    """Compute compact block neighbors once as a non-differentiated index buffer."""
    offsets, block_ind, pose_ind, block_types, n_atoms = topology
    poses, blocks = block_types.shape
    capacity = 1 + poses * blocks * (blocks + 1) // 2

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


def _nonbonded_chemistry(pose, database, *, electrostatic, soft_repulsive=False):
    pbt, device = pose.packed_block_types, pose.coords.device
    if electrostatic:
        elec = _electrostatic_parameters(pose, database)
        generic = elec.all_ligand_typed
        specific = (elec.charges, elec.inter, elec.intra, elec.global_parameters)
        name, reach, sources = "elec_native", elec.global_parameters[0, 4], (elec,)
    else:
        params, globals_ = _ljlk_parameters(
            pose, database, soft_repulsive=soft_repulsive
        )
        paths, generic = _ljlk_distances(pose, database)
        specific = (pbt.atom_types, paths, params, globals_)
        name, reach, sources = "ljlk_native", globals_[0, 0], ()
    arrays = prepared_palette(
        pbt,
        database,
        name,
        lambda: jax.device_put(
            (pbt.n_atoms, pbt.n_conn, pbt.conn_atoms, generic, *specific), device
        ),
        device=device,
        settings=(soft_repulsive,),
        sources=sources,
    )
    return arrays, float(reach)


def prepare_nonbonded(pose, database, *, soft_repulsive=False):
    topo = _pose_topology(pose)
    ljlk, lj_reach = _nonbonded_chemistry(
        pose, database, electrostatic=False, soft_repulsive=soft_repulsive
    )
    elec, elec_reach = _nonbonded_chemistry(pose, database, electrostatic=True)
    n_atoms, n_conn, conn_atoms, generic, atom_types, paths, lj, globals_ = ljlk
    params = (
        *topo,
        n_atoms,
        atom_types,
        n_conn,
        conn_atoms,
        paths,
        generic,
        lj,
        globals_,
        *elec[4:],
    )
    precise = pose.coords.device.platform == "gpu"
    for target in ("tmol_nonbonded", "tmol_nonbonded_weighted"):
        register(target)
        if precise:
            register(target + "_precise")
    return NonbondedState(params, max(lj_reach, elec_reach), precise)


def _eval_nonbonded_kernel(
    target, channels, coords, params, reach, precise, neighbors=None
):
    dims = params[1].shape
    if neighbors is not None:
        params, dims = (*params, jax.lax.stop_gradient(neighbors)), (dims[0], 0)
    return precise_coordinate_energy(
        target,
        coords,
        params,
        precise=precise,
        channels=channels,
        dimensions=dims,
        precise_dimensions=(*dims, coords.shape[1]),
        attributes={"reach": np.float64(reach)},
    )


def nonbonded_energy(coords, state, weights=None, *, neighbors=None):
    params, reach, precise = state
    target = "tmol_nonbonded" if weights is None else "tmol_nonbonded_weighted"
    if weights is not None:
        params = (*params, jnp.asarray(weights, dtype=coords.dtype))
    return _eval_nonbonded_kernel(
        target, 4 if weights is None else 1, coords, params, reach, precise, neighbors
    )


def prepare_independent_nonbonded(
    pose, database, *, electrostatic, soft_repulsive=False
):
    topo = _pose_topology(pose)
    chem, reach = _nonbonded_chemistry(
        pose, database, electrostatic=electrostatic, soft_repulsive=soft_repulsive
    )
    if electrostatic:
        pbt = pose.packed_block_types
        pbt.elec_partial_charge = chem[4]
        pbt._elec_owners = (database.scoring.elec, pbt.active_block_types)
    target, channels = ("tmol_elec", 1) if electrostatic else ("tmol_ljlk", 3)
    register(target)
    precise = not electrostatic and pose.coords.device.platform == "gpu"
    if precise:
        register(target + "_precise")
    return IndependentNonbondedState(target, channels, (*topo, *chem), reach, precise)


def independent_nonbonded_energy(coords, state, *, neighbors=None):
    target, channels, params, reach, precise = state
    return _eval_nonbonded_kernel(
        target, channels, coords, params, reach, precise, neighbors
    )


class _IndependentNonbondedTerm(EnergyTerm):
    _is_stock = _is_spatial = True
    _reach = staticmethod(lambda state: state.reach)


class ElecEnergyTerm(_IndependentNonbondedTerm):
    _term_key = "elec"

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        return prepare_independent_nonbonded(
            pose_stack, self.param_db, electrostatic=True
        )

    @classmethod
    def evaluate(cls, term_state, coords, *, neighbors=None):
        return {
            ScoreType.fa_elec: independent_nonbonded_energy(
                coords, term_state, neighbors=neighbors
            )
        }


class LJLKEnergyTerm(_IndependentNonbondedTerm):
    _term_key = "ljlk"

    def set_options(self, options):
        self.soft_repulsive = options.get("soft_rep", False)

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        return prepare_independent_nonbonded(
            pose_stack,
            self.param_db,
            electrostatic=False,
            soft_repulsive=getattr(self, "soft_repulsive", False),
        )

    @classmethod
    def evaluate(cls, term_state, coords, *, neighbors=None):
        return dict(
            zip(
                cls.score_types_provided(),
                independent_nonbonded_energy(coords, term_state, neighbors=neighbors),
            )
        )


# ---------------------------------------------------------------------------
# HBond & LKBall
# ---------------------------------------------------------------------------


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


@partial(jit_without_autotuning, static_argnames=("op", "n_coords"))
def _hbond_base_indices(operands, *, op, n_coords):
    register("tmol_hbond_base_indices")
    return jax.ffi.ffi_call(
        "tmol_hbond_base_indices",
        (jax.ShapeDtypeStruct((n_coords, 3), np.int32),),
        vmap_method="sequential",
    )(*operands, operation=np.int64(op), extent=np.int64(n_coords), width=np.int64(0))[
        0
    ]


def prepare_hbond(pose, database, *, rotamers=None):
    pbt, device = pose.packed_block_types, pose.coords.device
    topo = _pose_topology(pose)
    _, hb = prepare_hbond_metadata(pbt, database)
    bonds = prepare_bond_metadata(pbt)
    params = prepared_palette(
        pbt,
        database,
        "hbond_parameters",
        lambda: native_hbond_parameters(database.chemical, database.scoring.hbond),
    )
    chem = prepared_palette(
        pbt,
        database,
        "hbond",
        lambda: jax.device_put(
            (
                *_pbt_bond_arrays(pbt, bonds),
                hb["is_hydrogen"],
                bonds["bond_separation"],
                *(hb[n] for n in HBOND_TILE_FIELDS),
                params["pair_param_table"],
                np.ascontiguousarray(params["pair_poly_table"]).view(np.uint8),
                params["global_param_table"],
            ),
            device=device,
        ),
        device=device,
    )
    if rotamers is None:
        t = (
            topo[0],
            topo[1],
            topo[4],
            topo[2],
            topo[3],
            pose.inter_residue_connections,
            topo[5],
            topo[6],
        )
        extra, n_coords = (), pose.coords.shape[0] * pose.coords.shape[1]
    else:
        t = (
            rotamers.coord_offset_for_rot,
            rotamers.rot_offset_for_block,
            rotamers.first_rot_block_type,
            rotamers.block_ind_for_rot,
            rotamers.pose_for_rot,
            pose.inter_residue_connections,
            topo[5],
            topo[6],
        )
        extra = (jax.device_put(rotamers.block_type_ind_for_rot, device=device),)
        n_coords = rotamers.coords.shape[0]
    inds = _hbond_base_indices(
        (*t[:6], *(chem[i] for i in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 14)), *extra),
        op=0 if rotamers is None else 1,
        n_coords=n_coords,
    )
    register("tmol_hbond" if rotamers is None else "tmol_rotamer_hbond")
    return (*t, *chem, inds, *extra)


def hbond_energy(coords, params, *, precise=False, neighbors=None):
    blocks = params[2].shape[1]
    if neighbors is not None:
        params, blocks = (*params, jax.lax.stop_gradient(neighbors)), 0
    return precise_coordinate_energy(
        "tmol_hbond",
        coords,
        params,
        precise=precise,
        dimensions=(coords.shape[0], blocks, coords.shape[1]),
    )


class HBondEnergyTerm(EnergyTerm):
    _term_key = "hbond"
    _is_stock = _is_spatial = True
    _reach = staticmethod(lambda state: hbond_neighbor_reach())

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        params = self._prepared_pose(
            pose_stack, lambda: prepare_hbond(pose_stack, self.param_db)
        )
        return PreciseTermState(params, pose_stack.coords.device.platform == "gpu")

    @classmethod
    def evaluate(cls, term_state, coords, *, neighbors=None):
        params, precise = term_state
        return {
            ScoreType.hbond: hbond_energy(
                coords, params, precise=precise, neighbors=neighbors
            )
        }


def prepare_lk_ball(pose, database):
    pbt, device = pose.packed_block_types, pose.coords.device
    topo = _pose_topology(pose)
    gp = database.scoring.ljlk.global_parameters

    def build_chem():
        def meta():
            hb_b, hb_p = prepare_hbond_metadata(pbt, database)
            _validate_native_connections(pbt)
            _, lk = prepare_lk_ball_palette(
                pbt.active_block_types,
                hb_b,
                pbt.atom_types,
                database.chemical,
                database.scoring.ljlk,
                validate_atom_types=lambda names: _validate_atom_type_order(pbt, names),
            )
            return hb_p, lk

        hb, lk = prepared_palette(pbt, database, "lk_ball", meta)
        bonds = prepare_bond_metadata(pbt)
        prefix = (
            *_pbt_bond_arrays(pbt, bonds),
            hb["is_hydrogen"],
            *(hb[n] for n in LK_BALL_TILE_FIELDS),
            native_water_gen_global_parameters(gp),
            np.asarray(gp.lkb_water_tors_sp2, np.float32),
            np.asarray(gp.lkb_water_tors_sp3, np.float32),
            np.asarray(gp.lkb_water_tors_ring, np.float32),
        )
        suffix = (
            bonds["bond_separation"],
            lk["tile_n_polar_atoms"],
            lk["tile_n_occluder_atoms"],
            lk["tile_pol_occ_inds"],
            lk["tile_lk_ball_params"],
            native_lk_ball_global_parameters(gp),
        )
        return jax.device_put((prefix, suffix), device=device)

    register("tmol_lk_ball")
    precise = device.platform == "gpu"
    if precise:
        register("tmol_lk_ball_precise")
        register("tmol_lk_ball_weighted_precise")
    chem = prepared_palette(pbt, database, "lk_ball", build_chem, device=device)
    t = (
        topo[0],
        topo[3],
        topo[2],
        topo[4],
        topo[1],
        pose.inter_residue_connections,
        topo[5],
        topo[6],
    )
    return ((*t[:6], *chem[0], *t[6:], *chem[1]), float(gp.max_dis), precise)


def lk_ball_energy(coords, state, weights=None, *, neighbors=None):
    params, reach, precise = state
    target = "tmol_lk_ball" if weights is None else "tmol_lk_ball_weighted"
    if weights is not None:
        register(target)
        params += (jnp.asarray(weights, dtype=coords.dtype),)
    if neighbors is not None:
        params += (jax.lax.stop_gradient(neighbors),)
    return precise_coordinate_energy(
        target,
        coords,
        params,
        precise=precise,
        channels=4 if weights is None else 1,
        dimensions=(
            coords.shape[0],
            0 if neighbors is not None else params[3].shape[1],
            coords.shape[1],
        ),
        attributes={"reach": np.float64(reach)},
    )


class LKBallEnergyTerm(EnergyTerm):
    _term_key = "lk_ball"
    _is_stock = _is_spatial = True
    _reach = staticmethod(lambda state: state[1])

    @classmethod
    def weighted_energy(cls, term_state, coords, weights, *, neighbors=None):
        return lk_ball_energy(coords, term_state, weights, neighbors=neighbors)

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        return self._prepared_pose(
            pose_stack, lambda: prepare_lk_ball(pose_stack, self.param_db)
        )

    @classmethod
    def evaluate(cls, term_state, coords, *, neighbors=None):
        return dict(
            zip(
                cls.score_types_provided(),
                lk_ball_energy(coords, term_state, neighbors=neighbors),
            )
        )


# ---------------------------------------------------------------------------
# Dunbrack
# ---------------------------------------------------------------------------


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
        selected = library
        if table_indices is not None:
            prepare_dunbrack_lookup(library)
            libs = library.rotameric_libraries + library.semi_rotameric_libraries
            if any(i < 0 or i >= len(libs) for i in table_indices):
                raise ValueError("Dunbrack library selection is out of range")
            names = {libs[i].table_name for i in table_indices}
            selected = attr.evolve(
                library,
                rotameric_libraries=tuple(
                    x for x in library.rotameric_libraries if x.table_name in names
                ),
                semi_rotameric_libraries=tuple(
                    x for x in library.semi_rotameric_libraries if x.table_name in names
                ),
                dun_lookup=tuple(
                    r for r in library.dun_lookup if r.dun_table_name in names
                ),
            )
        tables = prepare_dunbrack_tables(
            selected,
            lambda vals: [fit_bspline_coefficients(v) for v in vals],
            include_sampling=include_sampling,
        )
        for m in (tables.scoring_db, tables.scoring_db_aux, tables.sampling_db):
            if m is not None:
                for v in m.values():
                    if isinstance(v, np.ndarray):
                        v.setflags(write=False)
        return tables

    return _DUN_TABLES.get_or_create(
        owner, (content_id, table_indices, bool(include_sampling)), prepare
    )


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
    _term_key, _target = "dunbrack", "tmol_dunbrack"
    _workspace_target = "tmol_dunbrack_energy"
    _supports_movable_blocks = True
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
                lambda: np.array(
                    [
                        dunbrack_scoring_table_indices(
                            bt, prepare_dunbrack_lookup(self.param_db.scoring.dunbrack)
                        )[0]
                        for bt in pbt.active_block_types
                    ],
                    dtype=np.int32,
                ),
                *pbt.scoring_sources,
            )
            sel = {
                int(x)
                for ts in (pose_stack.block_type_ind, *additional_block_types)
                for x in lookup_ids[np.unique(np.asarray(ts)[np.asarray(ts) >= 0])]
            }
            sel.discard(-1)
            table_inds = tuple(sorted(sel))
            if not table_inds:
                return DunbrackTermState(())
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
                DunbrackTermState(
                    pose_arguments(pose_stack) + params,
                    pose_stack.coords.device.platform == "gpu",
                )
                if params
                else DunbrackTermState(())
            )

        if not additional_block_types and pbt is pose_stack.packed_block_types:
            return self._prepared_pose(pose_stack, prepare)
        return prepare()

    def _packed_parameters(self, pbt, coord_dtype, table_indices):
        tables = prepare_dunbrack_parameters(
            self.param_db, table_indices=table_indices, include_sampling=False
        )
        lookup = (
            tables.all_table_indices,
            tables.rotameric_table_indices,
            tables.semirotameric_table_indices,
        )
        blocks = pack_dunbrack_blocks(
            [
                prepare_dunbrack_block(bt, lookup, tables.scoring_db_aux)
                for bt in pbt.active_block_types
            ]
        )
        if not np.any(blocks["rotamer_table_set"] >= 0):
            return ()
        register(self._target)
        dev = pbt.n_atoms.device
        return (
            native_parameters((atom_downstream_of_conn(pbt),), coord_dtype, dev)
            + device_dunbrack_tables(tables, coord_dtype, dev)
            + native_parameters(blocks.values(), coord_dtype, dev)
        )


# ---------------------------------------------------------------------------
# Bonded, Backbone, Disulfide, Metal, NaTorsion, Ref
# ---------------------------------------------------------------------------


class CartBondedEnergyTerm(_NativeEnergyTerm):
    _term_key, _target = "cartbonded", "tmol_cartbonded"
    _supports_movable_blocks = True
    _precise_dimensions = classmethod(lambda cls, p, c: c.shape[:2])

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        register(self._target)
        dev = pose_stack.coords.device

        def prepare():
            prep = self._prepared(
                "resolver",
                lambda: CartBondedPreparation(
                    self.param_db.scoring.cartbonded,
                    self.param_db.scoring.genbonded.rosetta_typed,
                ),
            )
            types = pbt.active_block_types
            h = self._prepared(
                "packed", lambda: prep.prepare_packed(types), *pbt.scoring_sources
            )
            return jax.device_put(
                (
                    h.atom_unique_ids,
                    h.atom_wildcard_ids,
                    h.atom_is_rosetta,
                    np.asarray([bt.is_ligand_fragment for bt in types], np.int32),
                    h.atom_cross_ids,
                    h.connection_hash_keys,
                    h.connection_spans,
                    h.connection_paths,
                    h.cartbonded_params_hash_keys,
                    h.cartbonded_params_hash_values,
                    h.cartbonded_subgraphs,
                    h.cartbonded_subgraph_offsets,
                    h.cartbonded_subgraph_type_counts,
                    h.cartbonded_subgraph_type_offsets,
                    h.cartbonded_subgraph_param_indices,
                ),
                device=dev,
            )

        chem = prepared_palette(pbt, self.param_db, "cartbonded", prepare, device=dev)
        return PreciseTermState(
            bonded_pose_arguments(pose_stack, pbt) + chem, dev.platform == "gpu"
        )


class GenBondedEnergyTerm(_NativeEnergyTerm):
    _term_key, _target = "genbonded", "tmol_genbonded"
    _supports_movable_blocks = True
    _precise_dimensions = classmethod(lambda cls, p, c: c.shape[:2])

    def setup_for_pose_stack(self, pose_stack, pbt=None, *, include_empty=False):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        types = pbt.active_block_types
        rosetta = self.param_db.scoring.genbonded.rosetta_typed
        if not include_empty:
            bti = np.asarray(pose_stack.block_type_ind)
            if all(
                all(a.atom_type in rosetta for a in block.atoms)
                and not any(
                    c.name.startswith(CONJUGATION_PREFIX) for c in block.connections
                )
                for block in (types[int(idx)] for idx in np.unique(bti[bti >= 0]))
            ):
                return ()
        register(self._target)
        dev = pose_stack.coords.device

        def prepare():
            prep = self._prepared(
                "resolver",
                lambda: GenBondedPreparation(
                    self.param_db.chemical,
                    self.param_db.scoring.genbonded,
                    self.param_db.scoring.dun,
                ),
            )
            blocks = self._prepared(
                "blocks",
                lambda: [prep.prepare_block(bt) for bt in types],
                *pbt.scoring_sources,
            )
            packed = list(
                self._prepared(
                    "packed",
                    lambda: prep.prepare_packed(types, blocks),
                    *pbt.scoring_sources,
                )
            )
            for i in (5, 6):
                if packed[i].shape[1] < pbt.max_n_conn:
                    pad = [(0, 0)] * packed[i].ndim
                    pad[1] = (0, pbt.max_n_conn - packed[i].shape[1])
                    packed[i] = np.pad(packed[i], pad)
            return jax.device_put(
                (*packed, *self._prepared("inter_tables", prep.inter_tables)),
                device=dev,
            )

        chem = prepared_palette(pbt, self.param_db, "genbonded", prepare, device=dev)
        return PreciseTermState(
            bonded_pose_arguments(pose_stack, pbt) + chem, dev.platform == "gpu"
        )


class BackboneTorsionEnergyTerm(_NativeEnergyTerm):
    _term_key, _target = "backbone_torsion", "tmol_backbone_torsion"
    _supports_movable_blocks = True
    _dimensions = classmethod(lambda cls, p, c: (c.shape[0],))
    _precise_dimensions = classmethod(
        lambda cls, p, c: (c.shape[0], c.shape[0] * c.shape[1])
    )

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        register(self._target)
        dev = pose_stack.coords.device

        def prepare():
            rama, omega = self.param_db.scoring.rama, self.param_db.scoring.omega_bbdep
            prep = self._prepared(
                "resolver",
                lambda: BackboneTorsionPreparation(
                    rama.rama_lookup,
                    omega.bbdep_omega_lookup,
                    [r.table_id for r in rama.rama_tables],
                    [r.table_id for r in omega.bbdep_omega_tables],
                ),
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
            fields = (
                "bt_rama_table",
                "bt_omega_table",
                "bt_lower_conn_ind",
                "bt_upper_conn_ind",
                "bt_is_pro",
                "bt_backbone_torsion_atoms",
            )
            return jax.device_put(
                (
                    atom_downstream_of_conn(pbt),
                    *(host[n] for n in fields),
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


class DisulfideEnergyTerm(_NativeEnergyTerm):
    _term_key, _target = "disulfide", "tmol_disulfide"
    _always_gradient = True

    def setup_for_pose_stack(self, pose_stack, pbt=None, *, include_empty=False):
        pbt = pose_stack.packed_block_types if pbt is None else pbt

        def prepare_pose():
            dev = pose_stack.coords.device

            def prepare():
                conns, mirrored = pack_disulfide_connections(
                    pbt.active_block_types, max_n_conn=pbt.max_n_conn
                )
                return conns, jax.device_put(
                    (
                        conns,
                        atom_downstream_of_conn(pbt),
                        native_disulfide_parameters(
                            self.param_db.scoring.disulfide.global_parameters, mirrored
                        ),
                    ),
                    device=dev,
                )

            host_conns, chem = prepared_palette(
                pbt, self.param_db, "disulfide", prepare, device=dev
            )
            if not include_empty:
                bti = np.asarray(pose_stack.block_type_ind)
                real = bti >= 0
                if not host_conns.size or not real.any():
                    return ()
                conn = np.asarray(pose_stack.inter_residue_connections)[..., 0] >= 0
                if not bool(
                    (host_conns[np.maximum(bti, 0)] & conn & real[..., None]).any()
                ):
                    return ()
            register(self._target)
            return pose_arguments(pose_stack) + chem

        if not include_empty and pbt is pose_stack.packed_block_types:
            return self._prepared_pose(pose_stack, prepare_pose)
        return prepare_pose()


class MetalCoordinationEnergyTerm(_NativeEnergyTerm):
    _term_key, _target = "metal", "tmol_metal_coordination"
    _supports_movable_blocks = True

    def setup_for_pose_stack(self, pose_stack, pbt=None, *, include_empty=False):
        pbt = pose_stack.packed_block_types if pbt is None else pbt

        def prepare_pose():
            types, indices = pbt.active_block_types, np.asarray(
                pose_stack.block_type_ind
            )
            if not include_empty and all(
                not types[i].metal_sites for i in np.unique(indices[indices >= 0])
            ):
                return ()
            dev = pose_stack.coords.device

            def prepare():
                host = MetalCoordinationPreparation(
                    self.param_db.scoring.metal_coordination
                ).prepare_packed(
                    types, pbt.chem_db.atom_types, max_n_conn=pbt.max_n_conn
                )
                fields = (
                    "conn_metal",
                    "conn_virt",
                    "conn_key",
                    "site_params",
                    "fan_atoms",
                    "fan_params",
                    "bridge_internal_metal",
                    "bridge_internal_d0",
                    "bridge_params",
                )
                return (
                    host["metal_coordination_conn_virt"],
                    host["metal_coordination_conn_key"],
                    jax.device_put(
                        (
                            pbt.conn_atoms,
                            *(host["metal_coordination_" + n] for n in fields),
                        ),
                        device=dev,
                    ),
                )

            virts, keys, chem = prepared_palette(
                pbt, self.param_db, "metal", prepare, device=dev
            )
            validate_donors(
                indices, np.asarray(pose_stack.inter_residue_connections), virts, keys
            )
            register(self._target)
            return pose_arguments(pose_stack) + chem

        if not include_empty and pbt is pose_stack.packed_block_types:
            return self._prepared_pose(pose_stack, prepare_pose)
        return prepare_pose()


def na_block_parameters(pbt):
    return prepared_palette(
        pbt,
        pbt.chem_db,
        "na_blocks",
        lambda: pack_na_block_parameters(
            [
                _block_type_params(
                    bt, {at.name: at.element for at in pbt.chem_db.atom_types}
                )
                for bt in pbt.active_block_types
            ]
        ),
    )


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
                *(packed[n] for n in ("base", "uaids", "ring", "down")),
            ),
            device=device,
        )
        return meta, na_parameter_state(database, device)

    return prepared_palette(pbt, database, "na_torsion", prepare, device=device)


class NaTorsionEnergyTerm(EnergyTerm):
    _term_key = "na_torsion"
    _is_stock = True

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
                base,
                packed["uaids"],
                packed["ring"],
                packed["down"],
                atom_downstream_of_conn(pbt),
                np.asarray(pose_stack.block_coord_offset),
                np.asarray(pose_stack.inter_residue_connections),
                pose_stack.coords.shape[1],
            )
            _, state = na_packed_state(pbt, self.param_db, pose_stack.coords.device)
            register("tmol_na_torsion")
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
            else jnp.zeros((2, coords.shape[0]), coords.dtype)
        )
        return dict(zip(cls.score_types_provided(), vals))


class RefEnergyTerm(EnergyTerm):
    _term_key = "ref"
    _is_stock = True

    def set_options(self, options):
        self.weights_override = options.get("ref_weights")

    def block_type_values(self, pbt):
        weights = (
            getattr(self, "weights_override", None) or self.param_db.scoring.ref.weights
        )
        return np.asarray(
            [reference_weight(b, weights) for b in pbt.active_block_types],
            dtype=np.float32,
        )

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt

        def prep():
            return jax.device_put(
                reference_energies(
                    pose_stack.block_type_ind, self.block_type_values(pbt)
                )[1],
                device=pose_stack.coords.device,
            )

        if (
            getattr(self, "weights_override", None) is None
            and pbt is pose_stack.packed_block_types
        ):
            return self._prepared_pose(pose_stack, prep)
        return prep()

    @classmethod
    def evaluate(cls, term_state, coords):
        return {ScoreType.ref: term_state.astype(coords.dtype)}
