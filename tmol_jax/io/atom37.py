"""JAX Atom37 and AtomWorks routing over shared chemistry and native replay."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.io import atom37 as _a37
from tmol_core.io.atom37 import Atom37MappingError
from tmol_core.io.atomworks_encoding import (  # noqa: F401
    ATOMWORKS_NAME3S,
    atomworks_from_pose_stack,
    atomworks_parameter_database,
    atomworks_restype_map,
)
from tmol_core.io.build_context import PoseBuildContext
from tmol_core.pack.input_completion import packer_atom_table
from tmol_core.runtime import get_runtime
from . import _completion as _comp, pose_stack_construction as _psc, structure as _st
from ._completion import leaf_execution_metadata  # noqa: F401 - compatibility
from ._native import generate_leaf_atoms
from .pose_stack_construction import (  # noqa: F401
    input_packer_atoms,
    pose_stack_from_canonical_form,
)

_binding_executors, _put = {}, jax.device_put
_OUT_KEYS = "return_chain_ind return_atom_mapping return_block_has_missing_atoms"


def atom37_slot_map_for_ordering(
    canonical_ordering, atom_names_by_slot, *, device=None
):
    raw = _a37.atom37_slot_map_for_ordering(canonical_ordering, atom_names_by_slot)
    return _put(raw.astype(np.int32), _st._device(device))


class _CoordinateReplay:
    def __init__(
        self,
        pose,
        canonical_coords,
        ordering,
        canonical_types,
        dihedrals=None,
        *,
        observed=None,
    ):
        self.pose, pbt, plan = pose, pose.packed_block_types, pose._canonical_replay
        meta, flags = _psc._canonical_metadata(pbt, ordering)
        types, offs = map(np.asarray, (pose.block_type_ind, pose.block_coord_offset))
        metal = plan.metal
        bt_args = (
            pbt.active_block_types,
            pbt.max_n_atoms,
            meta.bt_canonical_atom_ind_map,
        )
        m0 = None if metal is None else metal[0]
        c_arr, p_arr, leaf_arr = _a37.build_atom37_replay_indices(
            types,
            offs,
            canonical_types,
            *bt_args,
            flags.is_leaf_atom,
            m0,
            plan.methyl_perms,
        )
        if observed is None:
            observed = np.isfinite(np.asarray(canonical_coords)).all(-1)
        variable = np.zeros_like(observed)
        variable[tuple(c_arr[:, leaf_arr])] = True
        missing = np.zeros((*types.shape, pbt.max_n_atoms), bool)
        p, b, atom, flat = p_arr
        sibling = flags.terminal_chi_sibling[types[p, b], atom]
        present = np.zeros_like(missing)
        present[p, b, atom] = observed[tuple(c_arr)]
        leaf_arr |= (sibling >= 0) & present[p, b, sibling]
        has_dih = np.zeros_like(missing)
        dih = np.empty((0, 0), dtype=pose.coords.dtype)
        if dihedrals is not None:
            dih = np.asarray(dihedrals, dtype=pose.coords.dtype)
            if p_arr.shape[1]:
                fin = np.isfinite(dih[p, flat])
                has_dih[p[fin], b[fin], atom[fin]] = True
        h_dist, h_meta = _comp.execution_metadata(pose, missing)
        routing = {
            "canonical": c_arr,
            "packed": p_arr,
            "leaf": leaf_arr,
            "observed": observed,
            "variable_presence": variable,
            "dihedrals": dih,
            "has_dihedral": has_dih,
        }
        self._state = _put(routing, pose.device)
        z_flat = np.zeros(pose.coords.shape[:2], bool)
        lmeta = _comp._device_leaf_metadata(pose, missing, z_flat, pose.device)
        self._state.update(
            coords=pose.coords,
            leaf_metadata=lmeta,
            h_distances=h_dist,
            h_metadata=h_meta,
            metal=metal,
            context_plan=plan.context,
        )

    def execution(self):
        return _replay_coordinates, self._state


def _valid_source(canonical_coords, state):
    finite = jnp.isfinite(canonical_coords).all(-1)
    return jnp.all(state["variable_presence"] | (finite == state["observed"]))


def _scatter_observed(coords, p, flat, source, finite):
    return coords.at[p, flat].set(jnp.where(finite[:, None], source, coords[p, flat]))


def _replay_coordinates(canonical_coords, state):
    source = canonical_coords[tuple(state["canonical"])]
    finite, (p, b, atom, flat) = jnp.isfinite(source).all(-1), state["packed"]
    valid = _valid_source(canonical_coords, state)
    coords = _scatter_observed(state["coords"], p, flat, source, finite)
    lmeta, rebuild = state["leaf_metadata"], state["leaf"] & ~finite
    missing = lmeta[0].at[p, b, atom].set(rebuild)
    flat_missing = lmeta[1].at[p, flat].set(rebuild)
    if state["metal"] is not None:
        coords = _comp.execute_metal_placement(coords, *state["metal"])
    if state["context_plan"]:
        coords = _comp.execute_context_plan(coords, state["context_plan"])
    coords = generate_leaf_atoms(
        coords, (missing, flat_missing, *lmeta[2:]), dihedrals=state["dihedrals"]
    )
    h_meta = (
        *state["h_metadata"][:4],
        missing & ~state["has_dihedral"],
        *state["h_metadata"][5:],
    )
    coords = _comp.complete_hydrogens(coords, state["h_distances"], h_meta)
    return jnp.where(valid, coords, jnp.nan)


class _PackedReplay:
    def __init__(self, original, packed, frozen, context, types, missing):
        self.pose, old, pbt = packed, original.pose, packed.packed_block_types
        bt = np.asarray(packed.block_type_ind)
        offs = [np.asarray(x.block_coord_offset) for x in (old, packed)]
        acts = (old.packed_block_types.active_block_types, pbt.active_block_types)
        f_idx = _a37.build_atom37_frozen_indices(
            np.asarray(old.block_type_ind), bt, *offs, *acts, frozen
        )
        self.frozen = _put(f_idx, packed.device)
        meta, _ = _psc._canonical_metadata(pbt, context.canonical_ordering)
        perms = old._canonical_replay.methyl_perms
        can, idx = _a37.canonical_atom_indices(
            bt, offs[1], meta.bt_canonical_atom_ind_map, perms, types
        )
        missing = np.asarray(missing)
        if missing.any():
            p, b, atom, _ = idx
            p_atoms = input_packer_atoms(context, include_na=True)
            placed = packer_atom_table(pbt, np.unique(bt[missing]), p_atoms)
            keep = ~(missing[p, b] & placed[bt[p, b], atom])
            can, idx = can[:, keep], idx[:, keep]
        cd = _put((can, idx), packed.device)
        self._state = (original.execution()[1], packed.coords, self.frozen, *cd)

    def execution(self):
        return _packed_coordinates, self._state


def _packed_coordinates(canonical, state):
    original, coords, (fp, src, dst), c_idx, p_idx = state
    rebuilt = _replay_coordinates(canonical, original)
    coords = coords.at[fp, dst].set(rebuilt[fp, src])
    vals, (p, _, _, flat) = canonical[tuple(c_idx)], p_idx
    coords = _scatter_observed(coords, p, flat, vals, jnp.isfinite(vals).all(-1))
    return jnp.where(_valid_source(canonical, original), coords, jnp.nan)


def _scatter_atom37(source, base, targets):
    valid = jnp.isfinite(source).all(-1) | jnp.isnan(source).all(-1)
    return jnp.where(jnp.all(valid), base.at[targets].set(source), jnp.nan)


def _bind_coordinates(coords, state):
    base, sources, targets, replay, operands = state
    return replay(_scatter_atom37(coords[sources], base, targets), operands)


class _BoundAtom37:
    def __init__(self, builder, example, replay, outputs):
        from tmol_jax.score._execution import render_execution

        self.builder, self.pose = builder, replay.pose
        self.input_shape, self.outputs = example.shape, outputs
        self.state = (*builder._execution_routing(example), *replay.execution())
        args = (_binding_executors, (), _bind_coordinates, self.state, example.shape)
        self._execution = render_execution(*args, native_only=False)

    def _validate(self, coords):
        if coords.shape[0] != self.input_shape[0]:
            raise ValueError("prepared Atom37 batch size changed; prepare again")
        self.builder._validate_coords(coords)

    def _coordinate_execution(self):
        return _bind_coordinates, self.state

    def coordinates(self, coords):
        self._validate(coords)
        return self._execution.executor[1](coords, self._execution.arrays)

    def __call__(self, coords):
        result = self.pose.replace(coords=self.coordinates(coords))
        return (result, dict(self.outputs)) if self.outputs else result


class PreparedAtom37PoseBuilder:
    """Prepare chemistry eagerly; bind coordinates with native first derivatives."""

    def __init__(self, context, template, routing, fragment_mapping, mainchain):
        self.context, self.template, self.routing = context, template, routing
        self.fragment_mapping, self.mainchain = fragment_mapping, mainchain

    def _validate_dtype_and_device(self, coords):
        if coords.dtype != jnp.float32:
            raise TypeError("atom37_coords must have dtype float32")
        pbt = self.context.packed_block_types
        return get_runtime("jax").same_device(
            ("atom37_coords", coords), ("context", pbt)
        )

    def _validate_coords(self, coords):
        _a37.validate_atom37_shape(coords)
        device = self._validate_dtype_and_device(coords)
        if int(self.routing[0].max()) >= coords.shape[1]:
            raise Atom37MappingError("token_id exceeds atom37_coords token count")
        if self.template["coords"].shape[0] not in (1, coords.shape[0]):
            raise ValueError("topology and atom37_coords pose counts differ")
        return device

    def _canonical_coords(self, coords):
        return _scatter_atom37(*self._canonical_inputs(coords))

    def _canonical_inputs(self, coords):
        dev = self._validate_coords(coords)
        tokens, slots, residues, atoms = self.routing
        tmpl = self.template["coords"]
        base = jnp.broadcast_to(_put(tmpl, dev), (coords.shape[0], *tmpl.shape[1:]))
        return coords[:, tokens, slots], base, (slice(None), residues, atoms)

    def _execution_routing(self, example):
        tokens, slots, residues, atoms = self.routing
        n, tmpl = example.shape[0], self.template["coords"]
        poses = np.repeat(np.arange(n, dtype=np.int32), len(tokens))
        src = (poses, np.tile(tokens, n), np.tile(slots, n))
        dst = (poses, np.tile(residues, n), np.tile(atoms, n))
        return _put(
            (np.broadcast_to(tmpl, (n, *tmpl.shape[1:])), src, dst), example.device
        )

    def _build_prepared(
        self,
        example_coords,
        *,
        opt_h=True,
        opt_h_minimize=False,
        backprop_compatible_rebuild=True,
        seed=None,
        return_chain_ind=False,
        return_atom_mapping=False,
        return_block_has_missing_atoms=False,
        eager_only=False,
    ):
        if isinstance(example_coords, jax.core.Tracer):
            raise ValueError("prepare Atom37 chemistry outside JAX transformations")
        source, base, targets = self._canonical_inputs(example_coords)
        canonical, src_np = _scatter_atom37(source, base, targets), np.asarray(source)
        if (mal := ~(np.isfinite(src_np).all(-1) | np.isnan(src_np).all(-1))).any():
            inf = np.isinf(src_np).any(-1)
            _a37.raise_malformed_atom37_triplets(mal, inf, self.routing)
        can_host = np.asarray(canonical)
        observed = np.isfinite(can_host).all(-1)
        if self.mainchain:
            res, atoms, _ = zip(*self.mainchain)
            if (absent := ~observed[:, res, atoms]).any():
                _a37.raise_missing_mainchain_coords(absent, self.mainchain)
        ctx, ordering = self.context, self.context.canonical_ordering
        cf = _a37.expand_host_canonical_template(self.template, example_coords.shape[0])
        _st._apply_polymer_breaks(cf, ordering)
        cf.update(coords=can_host, atom_is_present=observed.copy())
        cf["canonical_ordering"] = ordering
        b_args = (cf, ctx, self.fragment_mapping, backprop_compatible_rebuild, "input")
        opts = {"return_chain_ind": return_chain_ind}
        pose, details, _ = _st._build_context_pose(*b_args, opts)
        missing, res_types = details["block_has_missing_atoms"], cf["res_types"]
        ckw = dict(optimize_hydrogens=opt_h, seed=seed, flip_NHQ=False)
        ckw["optH_minimize"] = opt_h_minimize
        packed, replay, dihedrals = pose, None, None
        replay_opth = backprop_compatible_rebuild and opt_h
        if replay_opth:
            empty = np.zeros(pose.block_type_ind.shape, dtype=bool)
            opt = _psc.complete_input(pose, empty, ctx, **ckw)
            dihedrals = _psc.measure_opth_dihedrals(pose, opt, flip_NHQ=False)
            dihedrals = dihedrals["dihedrals"]
        if not eager_only or replay_opth:
            replay = _CoordinateReplay(
                pose, canonical, ordering, res_types, dihedrals, observed=observed
            )
        if not backprop_compatible_rebuild:
            if eager_only:
                packed = _psc.complete_input(pose, missing, ctx, **ckw)
            else:
                packed, frozen = _psc.complete_input(
                    pose, missing, ctx, return_frozen=True, **ckw
                )
                if packed is not pose:
                    replay = _PackedReplay(
                        replay, packed, frozen, ctx, res_types, missing
                    )
        outputs = {}
        if return_chain_ind:
            outputs["chain_ind"] = details["chain_ind"]
        if return_block_has_missing_atoms:
            outputs["block_has_missing_atoms"] = missing
        if return_atom_mapping:
            meta, _ = _psc._canonical_metadata(packed.packed_block_types, ordering)
            cmap, perms = (
                meta.bt_canonical_atom_ind_map,
                pose._canonical_replay.methyl_perms,
            )
            outputs.update(_comp.canonical_atom_mappings(packed, cmap, perms))
        if replay is None:
            return (packed, outputs) if outputs else packed
        return _BoundAtom37(self, example_coords, replay, outputs)

    def prepare(self, example_coords, **options):
        """Bind chemistry and atom identities for coordinate derivatives.

        Prepare again if the source methyl labels or other discrete assignments change.
        """
        return self._build_prepared(example_coords, eager_only=False, **options)

    def __call__(self, coords, **options):
        res = self._build_prepared(coords, eager_only=True, **options)
        return res(coords) if isinstance(res, _BoundAtom37) else res


def _run_eager_atom37(builder, coords, ns, context=None):
    ret_ctx = ns.get("return_context", False)
    kw = dict(
        opt_h=ns["optimize_hydrogens"],
        opt_h_minimize=ns["optH_minimize"],
        backprop_compatible_rebuild=ns["backprop_compatible_rebuild"],
        seed=ns["packer_seed"],
    )
    if not ret_ctx:
        kw.update(_st._pick(ns, _OUT_KEYS))
    res = builder(coords, **kw)
    return (res, context) if ret_ctx else res


def prepare_atom37_pose_builder(
    biotite_structure=None, context=None, *, unknown_residues="drop", structure=None
):
    """Prepare repeated Atom37 builds. Accept the earlier JAX keyword structure."""
    if structure is not None:
        if biotite_structure is not None:
            raise TypeError("Pass only one of biotite_structure and structure")
        biotite_structure = structure
    if biotite_structure is None or context is None:
        raise TypeError(
            "prepare_atom37_pose_builder requires biotite_structure and context"
        )
    top = _a37.prepare_atom37_biotite_topology(
        biotite_structure, context, unknown_residues=unknown_residues
    )
    tmpl = _st._canonical_form_from_plan(top.plan)
    tmpl.update(find_additional_disulfides=False, find_additional_cyclic_closures=False)
    return PreparedAtom37PoseBuilder(
        context, tmpl, top.routing, top.fragment_mapping, top.required_mainchain_entries
    )


def pose_stack_from_atom37_and_topology(
    atom37_coords,
    biotite_structure,
    context,
    *,
    unknown_residues="drop",
    optimize_hydrogens=True,
    optH_minimize=False,
    backprop_compatible_rebuild=True,
    packer_seed=None,
    return_context=False,
    return_chain_ind=False,
    return_atom_mapping=False,
    return_block_has_missing_atoms=False,
    **canonical_options,
):
    if unknown := canonical_options.keys() - _st._CANONICAL_OPTIONS:
        msg = ", ".join(sorted(unknown))
        raise TypeError(f"unsupported Atom37 constructor options: {msg}")
    builder = prepare_atom37_pose_builder(
        biotite_structure, context, unknown_residues=unknown_residues
    )
    builder.template.update(canonical_options)
    return _run_eager_atom37(builder, atom37_coords, locals(), context)


class _TensorAtom37Builder(PreparedAtom37PoseBuilder):
    def __init__(self, context, template, routing, n_slots):
        super().__init__(context, template, routing, None, ())
        self.n_slots = n_slots

    def _validate_coords(self, coords):
        expected = (*self.routing.canonical_shape[:2], self.n_slots, 3)
        if coords.shape != expected:
            raise ValueError(f"Atom37 coordinates must have shape {expected}")
        return self._validate_dtype_and_device(coords)

    def _empty_template(self):
        return np.full((*self.routing.canonical_shape, 3), np.nan, np.float32)

    def _canonical_inputs(self, coords):
        dev, r = self._validate_coords(coords), self.routing
        return (
            coords[r.source_indices],
            _put(self._empty_template(), dev),
            r.target_indices,
        )

    def _execution_routing(self, example):
        r = self.routing
        t = (self._empty_template(), r.source_indices, r.target_indices)
        return _put(t, example.device)


def prepare_atom37_tensor_builder(
    res_types,
    chain_id,
    context,
    *,
    n_slots=37,
    slot_map=None,
    disulfides=None,
    cyclic_bonds=None,
    covalent_bonds=None,
    res_not_connected=None,
):
    types, chains = np.asarray(res_types), np.asarray(chain_id)
    if chains.shape != types.shape or not np.issubdtype(chains.dtype, np.integer):
        raise ValueError(
            "chain_id must have the same shape as res_types and integer dtype"
        )
    routing = _a37.prepare_atom37_routing(
        types, slot_map, n_slots, context.canonical_ordering
    )
    res_gap = (
        np.zeros((*types.shape, 2), bool)
        if res_not_connected is None
        else np.asarray(res_not_connected)
    )
    tmpl = {
        "coords": np.full((*routing.canonical_shape, 3), np.nan, np.float32),
        "res_types": types.astype(np.int32),
        "chain_id": chains.astype(np.int32),
        "res_gap": res_gap,
        **_st._pick(locals(), "disulfides cyclic_bonds covalent_bonds"),
        "find_additional_disulfides": False,
        "find_additional_cyclic_closures": False,
    }
    return _TensorAtom37Builder(context, tmpl, routing, n_slots)


def pose_stack_from_atom37(
    atom37_coords,
    res_types,
    chain_id,
    context,
    *,
    slot_map=None,
    disulfides=None,
    cyclic_bonds=None,
    covalent_bonds=None,
    res_not_connected=None,
    optimize_hydrogens=True,
    optH_minimize=False,
    backprop_compatible_rebuild=True,
    packer_seed=None,
    return_context=False,
    return_chain_ind=False,
    return_atom_mapping=False,
    return_block_has_missing_atoms=False,
):
    ns = locals()
    t_kw = _st._pick(
        ns, "slot_map disulfides cyclic_bonds covalent_bonds res_not_connected"
    )
    builder = prepare_atom37_tensor_builder(
        res_types, chain_id, context, n_slots=atom37_coords.shape[-2], **t_kw
    )
    return _run_eager_atom37(builder, atom37_coords, ns, context)


@lru_cache(maxsize=8)
def _protein_context(device):
    from tmol_jax.database import ParameterDatabase
    from tmol_jax.pose.packed_block_types import PackedBlockTypes

    db = atomworks_parameter_database(ParameterDatabase.get_default())
    with jax.default_device(device):
        pbt = PackedBlockTypes.default(db.chemical)
    co = _st.CanonicalOrdering.from_chemdb(db.chemical)
    return PoseBuildContext(db, pbt, restype_set=pbt.restype_set, canonical_ordering=co)


def prepare_canonical_aa_atom37_builder(residue_type, chain_iid, *, device=None):
    tokens, max_tok = np.asarray(residue_type), ATOMWORKS_NAME3S.index("VAL")
    if not np.issubdtype(tokens.dtype, np.integer) or np.any(
        (tokens < 0) | (tokens > max_tok)
    ):
        raise ValueError("residue_type must contain protein tokens 1..20 or padding 0")
    ctx = _protein_context(_st._device(device))
    types = atomworks_restype_map(ctx.canonical_ordering)[tokens]
    builder = prepare_atom37_tensor_builder(types, chain_iid, ctx)
    builder.template.update(
        find_additional_disulfides=True, find_additional_cyclic_closures=True
    )
    return builder


def pose_stack_from_canonical_aa_atom37(
    coords,
    residue_type,
    chain_iid,
    *,
    optimize_hydrogens=True,
    backprop_compatible_rebuild=True,
    optH_minimize=False,
    packer_seed=None,
    return_chain_ind=False,
    return_atom_mapping=False,
    return_block_has_missing_atoms=False,
):
    builder = prepare_canonical_aa_atom37_builder(
        residue_type, chain_iid, device=coords.device
    )
    return _run_eager_atom37(builder, coords, locals())
