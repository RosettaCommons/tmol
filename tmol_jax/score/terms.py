"""Standard JAX energy terms over shared ``tmol_core.scoring``."""

from functools import partial as _partial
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
from tmol_core.scoring import channels as _ch, dunbrack as _db, dunbrack_topology as _dt
from tmol_core.scoring import hbond as _hb, ljlk as _lj, lk_ball as _lk
from tmol_core.scoring import na_torsion as _nt, na_torsion_params as _na
from tmol_core.scoring import na_torsion_topology as _ntt, plan as _pl, ref as _ref
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax._dlpack import dlpack_call_ffi
from tmol_jax._ffi import stage
from tmol_jax.score import _native as _nat
from tmol_jax.score._execution import zero_scores
from tmol_jax.score.energy_term import EnergyTerm, _NativeEnergyTerm, prepared_palette

_DUN_TABLES, _DUN_DEVICE_TABLES = WeakIdentityLRU(16), WeakIdentityLRU(16)
_S, _put = jax.ShapeDtypeStruct, jax.device_put
_ROT_BASE = ("coord_offset_for_rot", "block_ind_for_rot", "pose_for_rot")
_ROT_TAIL = ("first_rot_block_type", "rot_offset_for_block")
radial_rotamer_inputs = attrgetter(*_ROT_BASE, "block_type_ind_for_rot", *_ROT_TAIL)
water_inputs = attrgetter(_ROT_BASE[0], _ROT_BASE[2], _ROT_BASE[1], *_ROT_TAIL)


class NaTorsionTermState(NamedTuple):
    parameters: tuple
    attributes: dict


def _validate_native_connections(pbt):
    if pbt.max_n_conn > 12:
        raise NotImplementedError(
            "native nonbonded scoring supports at most 12 ports per residue"
        )


def _pose_topology(pose, *, spatial=True):
    """Build the native indices without requiring neighbor tables for bonded terms."""
    pose = pose._snapshot_host_topology()
    key = "native_nonbonded_topology" if spatial else "native_bonded_topology"

    def build():
        args, pbt = _nat.pose_arguments(pose), pose.packed_block_types
        poses, blocks = args[2].shape
        if spatial:
            _validate_native_connections(pbt)
            near, sep = pose.near_blocks, pose.bondsep
        else:
            e = InterBlockBondsepData.empty(poses, blocks, args[3].shape[2], 0)
            near, sep = e.near_blocks, e.bondsep
        bids = np.tile(np.arange(blocks, dtype=np.int32), poses)
        pids = np.repeat(np.arange(poses, dtype=np.int32), blocks)
        t = _pl.PairTopology(*args, bids, pids, near, sep, pbt.n_atoms)
        return _put(t, pose.coords.device)

    return pose._cached(key, build)


def pose_block_neighbors(coords, topology, reach, movable_blocks=None):
    """Compute compact block neighbors once as a non-differentiated index buffer."""
    layout = tuple(topology)
    poses, blocks = layout[3].shape
    cap = 1 + block_pair_count(poses, blocks)

    @jax.custom_jvp
    def compute(x):
        ops = (x, *layout) + (() if movable_blocks is None else (movable_blocks,))
        out = (_S((cap,), jnp.int32), _S((poses, blocks, 4), x.dtype))
        r = np.float64(reach)
        return stage(ops, "tmol_pose_block_neighbors", out, 0, reach=r)[0]

    compute.defjvp(lambda p, t: (compute(p[0]), jnp.zeros((cap,), jax.dtypes.float0)))
    return compute(coords)


def _radial_inputs(pose, rotamers):
    t = _pose_topology(pose)
    if rotamers is None:
        off, start, types, blocks, poses = _pl.rotamer_indices(t)
        inds = off, start, blocks, poses, types
    else:
        inds = radial_rotamer_inputs(rotamers)
    return (*inds, t.near_blocks, t.bondsep, t.n_atoms)


def prepare_nonbonded(pose, terms, *, rotamers=None):
    """Bind the score function's configured terms in native pair order."""
    (ljlk, lj_r), (elec, el_r) = (t._radial_tables(pose) for t in terms)
    params = (*_radial_inputs(pose, rotamers), *_pl.fused_radial_tables(ljlk, elec))
    gpu = pose.coords.device.platform == "gpu"
    return _nat.PreciseTermState(params, gpu, max(lj_r, el_r))


def _pair_energy(target, coords, state, ch, nb, weights=None, slot=None, fixed=False):
    """Call a pair kernel with optional channel weights and shared neighbors."""
    params = state.parameters
    if weights is not None:
        target, ch = target + "_weighted", 1
        params += (jnp.asarray(weights, dtype=coords.dtype),)
    blocks = params[1 if slot is None else slot].shape[1]
    if nb is not None:
        params, blocks = params + (jax.lax.stop_gradient(nb),), 0
    dims = (coords.shape[0], blocks)
    atoms = (*dims, coords.shape[1])
    attrs = None if fixed else {"reach": np.float64(state.reach)}
    return _nat.precise_coordinate_energy(
        target,
        coords,
        params,
        precise=state.precise_gradient,
        channels=ch,
        dimensions=dims if slot is None else atoms,
        precise_dimensions=atoms,
        attributes=attrs,
    )


def nonbonded_energy(coords, state, weights=None, *, neighbors=None):
    return _pair_energy("tmol_nonbonded", coords, state, 4, neighbors, weights)


class _PairEnergyTerm(_NativeEnergyTerm):
    _block_slot = None

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        fn = _partial(self._pair_parameters, pose_stack, None)
        if self._native.family == "atom_pair":
            params, reach = fn()
        else:
            params, reach = self._prepared_pose(pose_stack, fn)
        return self._bind_pair(params, pose_stack.coords.device, reach)

    @classmethod
    def _bind_pair(cls, params, device, reach):
        gpu = device.platform == "gpu" and not cls._native.charged
        return _nat.PreciseTermState(params, gpu, reach)

    @classmethod
    def evaluate(cls, term_state, coords, *, neighbors=None):
        prov, hb = cls.score_types_provided(), cls._native.family == "hbond"
        if neighbors is None and hb and term_state.reach > _nat.hbond_neighbor_reach():
            p = term_state.parameters
            topo = (p[0], p[3], p[4], p[2], p[8])
            neighbors = pose_block_neighbors(coords, topo, term_state.reach)
        s = cls._block_slot
        v = _pair_energy(
            cls._target, coords, term_state, len(prov), neighbors, None, s, hb
        )
        return {prov[0]: v} if len(prov) == 1 else dict(zip(prov, v))


class _AtomPairEnergyTerm(_PairEnergyTerm):
    """Serve a shared atom-pair preparation with device tables per palette."""

    def _radial_tables(self, pose):
        pbt, dev = pose.packed_block_types, pose.coords.device

        def prepare():
            pal = self.palette_tables(pbt)
            der = self.parameter_tables(self.parameter_sets(), pal, np)
            return _put(self.tables(pbt, pal, der), dev)

        cfg = (*self.palette_settings(pbt), *self.parameter_settings())
        k = f"{self._term_key}_native"
        chem = prepared_palette(
            pbt, self.param_db, k, prepare, device=dev, settings=cfg
        )
        for name, attr in self.exports.items():
            setattr(pbt, attr, chem[self.operands.index(name)])
        return chem, self.reach()

    def _pair_parameters(self, pose, rotamers):
        chem, reach = self._radial_tables(pose)
        return (*_radial_inputs(pose, rotamers), *chem), reach


def prepare_hbond_metadata(pbt, database):
    a = (pbt.active_block_types, pbt.max_n_atoms, database.chemical)
    fn = _partial(_hb.prepare_hbond_palette, *a, database.scoring.hbond)
    return prepared_palette(pbt, database, "hbond", fn)


def prepare_bond_metadata(pbt):
    fn = _partial(pack_bond_topology, pbt.active_block_types, pbt.max_n_atoms)
    return prepared_palette(pbt, pbt.chem_db, "bonds", fn)


class HBondEnergyTerm(_PairEnergyTerm):
    _block_slot = 2

    def _pair_parameters(self, pose, rotamers):
        db, pbt, dev = self.param_db, pose.packed_block_types, pose.coords.device
        topo = _pose_topology(pose)

        def build():
            _, hb = prepare_hbond_metadata(pbt, db)
            raw = _hb.native_hbond_parameters(db.chemical, db.scoring.hbond)
            pair, poly, glob = _hb.hbond_parameter_tables(raw)
            reach = max(_nat.hbond_neighbor_reach(), abs(float(glob[0, 5])))
            htab = _hb.hbond_tables(pbt, hb, prepare_bond_metadata(pbt))
            return _put((htab, pair, poly.view(np.uint8), glob), dev), reach

        (tabs, *params), reach = prepared_palette(pbt, db, "hbond", build, device=dev)
        if rotamers is None:
            view, extra, n = topo, (), pose.coords.shape[0] * pose.coords.shape[1]
        else:
            view, n = rotamers, rotamers.coords.shape[0]
            extra = (_put(view.block_type_ind_for_rot, dev),)
        base = (*_pl.rotamer_indices(view), topo.connections)
        attrs = dict(operation=int(rotamers is not None), extent=n, width=0)
        ops = (*base, *_hb.hbond_base_inputs(tabs), *extra)
        spec = _S((n, 3), np.int32)
        inds = dlpack_call_ffi("tmol_hbond_base_indices", ops, spec, attrs=attrs)
        return (
            *base,
            topo.near_blocks,
            topo.bondsep,
            *tabs,
            *params,
            inds,
            *extra,
        ), reach


class LKBallEnergyTerm(_PairEnergyTerm):
    _block_slot = 3

    def _pair_parameters(self, pose, rotamers):
        db, pbt, dev = self.param_db, pose.packed_block_types, pose.coords.device
        topo, gp = _pose_topology(pose), db.scoring.ljlk.global_parameters

        def meta():
            hb_b, hb_p = prepare_hbond_metadata(pbt, db)
            flds = _lj.ljlk_palette_fields(pbt, db)
            return hb_p, _lk.prepare_lk_ball_palette(pbt, hb_b, flds)

        def build():
            hb, lk = prepared_palette(pbt, db, "lk_ball", meta)
            bonds = prepare_bond_metadata(pbt)
            tors = (
                np.asarray(getattr(gp, n), np.float32) for n in _lk.WATER_TORSION_FIELDS
            )
            wgp = _lk.native_water_gen_global_parameters(gp)
            pre = _lk.water_tables(pbt, hb, wgp, tors, bonds)
            lgp = _lk.native_lk_ball_global_parameters(gp)
            return _put(
                (pre, _lk.lk_ball_tables(lk, bonds["bond_separation"], lgp)), dev
            )

        pre, suf = prepared_palette(pbt, db, "lk_ball", build, device=dev)
        r = rotamers
        view = topo if r is None else r
        ex = () if r is None else (r.block_type_ind_for_rot, r.group_for_block)
        head = (*water_inputs(view), topo.connections, *pre)
        return (*head, topo.near_blocks, topo.bondsep, *suf, *ex), float(gp.max_dis)

    @classmethod
    def weighted_energy(cls, term_state, coords, weights, *, neighbors=None):
        s = cls._block_slot
        return _pair_energy(cls._target, coords, term_state, 4, neighbors, weights, s)


def prepare_dunbrack_parameters(database, *, table_indices=None, include_sampling=True):
    lib = database.scoring.dunbrack
    kw = dict(table_indices=table_indices, include_sampling=include_sampling)
    return _prepare_dunbrack_snapshot(lib, lib, _content_hash(lib), **kw)


def _prepare_dunbrack_snapshot(
    owner, library, content_id, *, table_indices=None, include_sampling=True
):
    if table_indices is not None:
        table_indices = tuple(sorted(set(table_indices)))
    key = (content_id, table_indices, bool(include_sampling))
    kw = dict(include_sampling=include_sampling, table_indices=table_indices)
    fn = _partial(_db.prepare_dunbrack_tables, library, _nat.fit_bspline_tables, **kw)
    return _DUN_TABLES.get_or_create(owner, key, lambda: fn().freeze_arrays())


def prepare_dunbrack_blocks(pbt, tables):
    """Use the same library-specific block layout for scoring and plan export."""
    bp, f = tables.block_parameters, _dt.prepare_dunbrack_block
    return prepared_palette(
        pbt,
        tables,
        "dunbrack_blocks",
        lambda: _dt.pack_dunbrack_blocks([f(b, *bp) for b in pbt.active_block_types]),
    )


def native_parameters(arrays, dtype, device):
    out = []
    for a in arrays:
        arr = np.asarray(a)
        if np.issubdtype(arr.dtype, np.integer):
            arr = check_int32(arr, "native Dunbrack indices exceed int32")
        elif np.issubdtype(arr.dtype, np.floating):
            arr = arr.astype(dtype, copy=False)
        out.append(_put(arr, device))
    return tuple(out)


def device_dunbrack_tables(tables, dtype, device):
    fn = _partial(native_parameters, tables.scoring_db.values(), dtype, device)
    return _DUN_DEVICE_TABLES.get_or_create(tables, (np.dtype(dtype), device), fn)


def dunbrack_dimensions(parameters):
    return parameters[0].size, parameters[24].shape[1]


def _prepare_for_palette(term, pose, pbt, prepare, *, cache=True):
    use = cache and pbt is pose.packed_block_types
    return term._prepared_pose(pose, prepare) if use else prepare()


class DunbrackEnergyTerm(_NativeEnergyTerm):
    _workspace_target = "tmol_dunbrack_energy"

    @classmethod
    def _dimensions(cls, parameters, coords):
        return (*dunbrack_dimensions(parameters), coords.shape[0])

    @classmethod
    def _precise_dimensions(cls, parameters, coords):
        return (*cls._dimensions(parameters, coords), coords.size // 3)

    def setup_for_pose_stack(self, pose_stack, pbt=None, *, additional_block_types=()):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        coords, dev, dt = pose_stack.coords, pbt.n_atoms.device, pose_stack.coords.dtype

        def prepare():
            db = self.param_db.scoring.dunbrack
            fn = _partial(_dt.scoring_library_indices, pbt.active_block_types, db)
            lookup = self._prepared("scoring_libraries", fn, *pbt.scoring_sources)
            bti = pose_stack.block_type_ind
            t_inds = _dt.active_scoring_libraries(lookup, bti, *additional_block_types)
            if not t_inds:
                return _nat.PreciseTermState(())

            def pack():
                tabs = prepare_dunbrack_parameters(
                    self.param_db, table_indices=t_inds, include_sampling=False
                )
                blks = prepare_dunbrack_blocks(pbt, tabs)
                if not np.any(blks["rotamer_table_set"] >= 0):
                    return ()
                ds = native_parameters((_nat.atom_downstream_of_conn(pbt),), dt, dev)
                bt = native_parameters(blks.values(), dt, dev)
                return ds + device_dunbrack_tables(tabs, dt, dev) + bt

            cfg = (pbt.max_n_atoms, pbt.max_n_conn, dev, dt, t_inds)
            srcs = pbt.scoring_sources
            params = self._prepared("device_parameters", pack, *srcs, settings=cfg)
            if not params:
                return _nat.PreciseTermState(())
            args = _nat.pose_arguments(pose_stack) + params
            return _nat.PreciseTermState(args, coords.device.platform == "gpu")

        use = not additional_block_types
        return _prepare_for_palette(self, pose_stack, pbt, prepare, cache=use)


class _PaletteEnergyTerm(_NativeEnergyTerm):
    """Transfer shared host tables once per palette, database and device."""

    fit_spline_coefficients = staticmethod(_nat.fit_bspline_coefficients)

    @classmethod
    def _dimensions(cls, parameters, coords):
        if cls._native.family == "backbone_torsion":
            return (coords.shape[0],)
        return super()._dimensions(parameters, coords)

    @classmethod
    def _precise_dimensions(cls, parameters, coords):
        fam = cls._native.family
        if fam == "backbone_torsion":
            return (coords.shape[0], coords.shape[0] * coords.shape[1])
        return coords.shape[:2] if fam == "bonded" else None

    def setup_for_pose_stack(self, pose_stack, pbt=None, *, include_empty=False):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        dev, fam = pose_stack.coords.device, self._native.family
        bonded, backbone = fam == "bonded", fam == "backbone_torsion"

        def prepare():
            tabs = self.prepare_native(pbt)
            if backbone:
                tabs = (_nat.atom_downstream_of_conn(pbt), *tabs)
            if backbone or bonded:
                return None, _put(tabs, dev)
            ds = _partial(_nat.atom_downstream_of_conn, pbt)
            inp = self.native_inputs(
                tabs, connection_atoms=pbt.conn_atoms, downstream=ds
            )
            return tabs, _put(inp, dev)

        def prepare_pose():
            bti = pose_stack.block_type_ind
            if not include_empty and not self.applies_to_pose(pbt, bti):
                return ()
            db, k, cfg = self.param_db, self._term_key, self.preparation_settings
            host, chem = prepared_palette(pbt, db, k, prepare, device=dev, settings=cfg)
            if backbone or bonded:
                args = (
                    _nat.bonded_pose_arguments(pose_stack, pbt)
                    if bonded
                    else _nat.pose_arguments(pose_stack)
                )
                return _nat.PreciseTermState(args + chem, dev.platform == "gpu")
            if not include_empty or self.validate is not None:
                inds = np.asarray(bti)
                conns = np.asarray(pose_stack.inter_residue_connections)
                if not include_empty and not self.active(inds, conns, host):
                    return ()
                if self.validate is not None:
                    self.validate(inds, conns, host)
            return _nat.pose_arguments(pose_stack) + chem

        use = not include_empty
        return _prepare_for_palette(self, pose_stack, pbt, prepare_pose, cache=use)


def na_block_parameters(pbt):
    def prepare():
        elems = {at.name: at.element for at in pbt.chem_db.atom_types}
        blocks = [_nt._block_type_params(bt, elems) for bt in pbt.active_block_types]
        return _na.pack_na_block_parameters(blocks)

    return prepared_palette(pbt, pbt.chem_db, "na_blocks", prepare)


def na_parameter_state(database, device=None):
    p = _na.prepare_na_torsion_parameters(database.scoring.na_torsion)
    tabs = tuple(p[n] for n in _na.NA_NATIVE_PARAMETER_FIELDS)
    attrs = {n: np.float64(p[n]) for n in _na.NA_SCALAR_ATTRIBUTE_FIELDS}
    return NaTorsionTermState(_put(tabs, device), attrs)


def na_packed_state(pbt, database, device):
    def prepare():
        ds = np.asarray(_nat.atom_downstream_of_conn(pbt), np.int32)
        meta = _put((ds, *na_block_parameters(pbt).values()), device)
        return meta, na_parameter_state(database, device)

    return prepared_palette(pbt, database, "na_torsion", prepare, device=device)


class NaTorsionEnergyTerm(EnergyTerm):
    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt

        def prepare():
            packed = na_block_parameters(pbt)
            bti = np.asarray(pose_stack.block_type_ind)
            if not np.any(packed["base"][bti[bti >= 0]] >= 0):
                return NaTorsionTermState((), {})
            shp = pose_stack.coords.shape
            if max(bti.size, shp[0] * shp[1]) > np.iinfo(np.int32).max:
                raise ValueError("native NA topology exceeds int32 indexing")
            offs = np.asarray(pose_stack.block_coord_offset)
            conns = np.asarray(pose_stack.inter_residue_connections)
            ds = _nat.atom_downstream_of_conn(pbt)
            topo = _ntt.prepare_na_torsion_topology(
                bti, *packed.values(), ds, offs, conns, shp[1]
            )
            dev = pose_stack.coords.device
            _, st = na_packed_state(pbt, self.param_db, dev)
            arrs = tuple(a.astype(np.int32) if a.dtype.kind == "i" else a for a in topo)
            return NaTorsionTermState(_put(arrs, dev) + st.parameters, st.attributes)

        return _prepare_for_palette(self, pose_stack, pbt, prepare)

    @classmethod
    def evaluate(cls, term_state, coords):
        p, a = term_state.parameters, term_state.attributes
        if p:
            v = _nat.coordinate_energy(
                "tmol_na_torsion", coords, p, channels=2, attributes=a
            )
        else:
            v = zero_scores(coords, (2, coords.shape[0]))
        return dict(zip(cls.score_types_provided(), v))


class _ResidueEnergyTerm(EnergyTerm):
    def __init__(self, param_db):
        super().__init__(param_db)
        self.setup_residue(param_db)

    def block_type_values(self, pbt):
        vals = [self.block_type_value(b) for b in pbt.active_block_types]
        return np.asarray(vals, np.float32)

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        pbt = pose_stack.packed_block_types if pbt is None else pbt
        inds, dev = pose_stack.block_type_ind, pose_stack.coords.device

        def prep():
            v = _ref.reference_energies(inds, self.block_type_values(pbt))[1]
            return _put(v, dev)

        if not self.cache_values or not isinstance(inds, jax.Array):
            return prep()
        cfg, srcs = (self._annotation_key(), dev), pbt.scoring_sources
        return self._prepared("pose", prep, pbt, *srcs, inds, settings=cfg)

    @classmethod
    def evaluate(cls, term_state, coords):
        return {cls.score_types()[0]: term_state.astype(coords.dtype)}


_ch.bind_score_terms(
    globals(), _PaletteEnergyTerm, _ResidueEnergyTerm, _AtomPairEnergyTerm
)
