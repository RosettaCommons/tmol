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

_binding_executors = {}


def atom37_slot_map_for_ordering(
    canonical_ordering, atom_names_by_slot, *, device=None
):
    return jax.device_put(
        _a37.atom37_slot_map_for_ordering(
            canonical_ordering, atom_names_by_slot
        ).astype(np.int32),
        _st._device(device),
    )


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
        self.pose = pose
        pbt = pose.packed_block_types
        meta, flags = _psc._canonical_metadata(pbt, ordering)
        types, offs = map(np.asarray, (pose.block_type_ind, pose.block_coord_offset))
        plan = pose._canonical_replay
        metal = plan.metal
        pbt_info = (
            pbt.active_block_types,
            pbt.max_n_atoms,
            meta.bt_canonical_atom_ind_map,
        )
        c_arr, p_arr, leaf_arr = _a37.build_atom37_replay_indices(
            types,
            offs,
            canonical_types,
            *pbt_info,
            flags.is_leaf_atom,
            None if metal is None else metal[0],
            plan.methyl_perms,
        )
        if observed is None:
            observed = np.isfinite(np.asarray(canonical_coords)).all(-1)
        variable = np.zeros_like(observed)
        variable[tuple(c_arr[:, leaf_arr])] = True
        missing = np.zeros((*types.shape, pbt.max_n_atoms), bool)
        # Conditional leaves depend on the bound topology. Rebuild them
        # during replay so their gradients flow back to the observed sibling.
        p, b, atom, flat = p_arr
        sibling = flags.terminal_chi_sibling[types[p, b], atom]
        present = np.zeros_like(missing)
        present[p, b, atom] = observed[tuple(c_arr)]
        leaf_arr |= (sibling >= 0) & present[p, b, sibling]
        has_dih = np.zeros_like(missing)
        if dihedrals is not None:
            dih_host = np.asarray(dihedrals, dtype=pose.coords.dtype)
            if p_arr.shape[1]:
                fin = np.isfinite(dih_host[p, flat])
                has_dih[p[fin], b[fin], atom[fin]] = True
        else:
            dih_host = np.empty((0, 0), dtype=pose.coords.dtype)
        h_dist, h_meta = _comp.execution_metadata(pose, missing)
        routing = {
            "canonical": c_arr,
            "packed": p_arr,
            "leaf": leaf_arr,
            "observed": observed,
            "variable_presence": variable,
            "dihedrals": dih_host,
            "has_dihedral": has_dih,
        }
        self._state = jax.device_put(routing, pose.device)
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
    finite = jnp.isfinite(source).all(-1)
    p, b, atom, flat = state["packed"]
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
    reorient = missing & ~state["has_dihedral"]
    h_meta = (*state["h_metadata"][:4], reorient, *state["h_metadata"][5:])
    coords = _comp.complete_hydrogens(coords, state["h_distances"], h_meta)
    return jnp.where(valid, coords, jnp.nan)


class _PackedReplay:
    def __init__(self, original, packed, frozen, context, types, missing):
        self.pose = packed
        old, pbt = original.pose, packed.packed_block_types
        bt = np.asarray(packed.block_type_ind)
        offs = tuple(
            map(np.asarray, (old.block_coord_offset, packed.block_coord_offset))
        )
        actives = (old.packed_block_types.active_block_types, pbt.active_block_types)
        self.frozen = jax.device_put(
            _a37.build_atom37_frozen_indices(
                np.asarray(old.block_type_ind), bt, *offs, *actives, frozen
            ),
            packed.device,
        )
        meta, _ = _psc._canonical_metadata(pbt, context.canonical_ordering)
        perms = old._canonical_replay.methyl_perms
        canonical, indices = _a37.canonical_atom_indices(
            bt, offs[1], meta.bt_canonical_atom_ind_map, perms, types
        )
        # A rebuilt sidechain belongs to one rotamer, even at observed atoms.
        # Complete OptH blocks and observed backbone atoms still track the input.
        missing = np.asarray(missing)
        if missing.any():
            p, b, atom, _ = indices
            p_atoms = input_packer_atoms(context, include_na=True)
            placed = packer_atom_table(pbt, np.unique(bt[missing]), p_atoms)
            keep = ~(missing[p, b] & placed[bt[p, b], atom])
            canonical, indices = canonical[:, keep], indices[:, keep]
        self._state = (
            original.execution()[1],
            packed.coords,
            self.frozen,
            *jax.device_put((canonical, indices), packed.device),
        )

    def execution(self):
        return _packed_coordinates, self._state


def _packed_coordinates(canonical, state):
    original, coords, frozen, c_idx, p_idx = state
    rebuilt = _replay_coordinates(canonical, original)
    p, src, dst = frozen
    coords = coords.at[p, dst].set(rebuilt[p, src])
    vals, (p, _, _, dst) = canonical[tuple(c_idx)], p_idx
    coords = _scatter_observed(coords, p, dst, vals, jnp.isfinite(vals).all(-1))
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
        self._execution = render_execution(
            _binding_executors,
            (),
            _bind_coordinates,
            self.state,
            self.input_shape,
            native_only=False,
        )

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
        return get_runtime("jax").same_device(
            ("atom37_coords", coords), ("context", self.context.packed_block_types)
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
        base = jnp.broadcast_to(
            jax.device_put(tmpl, dev), (coords.shape[0], *tmpl.shape[1:])
        )
        return coords[:, tokens, slots], base, (slice(None), residues, atoms)

    def _execution_routing(self, example):
        tokens, slots, residues, atoms = self.routing
        n, tmpl = example.shape[0], self.template["coords"]
        poses = np.repeat(np.arange(n, dtype=np.int32), len(tokens))
        data = (
            np.broadcast_to(tmpl, (n, *tmpl.shape[1:])),
            (poses, np.tile(tokens, n), np.tile(slots, n)),
            (poses, np.tile(residues, n), np.tile(atoms, n)),
        )
        return jax.device_put(data, example.device)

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
        canonical = _scatter_atom37(source, base, targets)
        source = np.asarray(source)
        malformed = ~(np.isfinite(source).all(-1) | np.isnan(source).all(-1))
        if malformed.any():
            _a37.raise_malformed_atom37_triplets(
                malformed, np.isinf(source).any(-1), self.routing
            )
        can_host = np.asarray(canonical)
        observed = np.isfinite(can_host).all(-1)
        if self.mainchain:
            res, atoms, _ = zip(*self.mainchain)
            if (absent := ~observed[:, res, atoms]).any():
                _a37.raise_missing_mainchain_coords(absent, self.mainchain)
        ctx = self.context
        ordering = ctx.canonical_ordering
        cf = _a37.expand_host_canonical_template(self.template, example_coords.shape[0])
        _st._apply_polymer_breaks(cf, ordering)
        cf.update(
            coords=can_host,
            atom_is_present=observed.copy(),
            canonical_ordering=ordering,
        )
        b_args = (cf, ctx, self.fragment_mapping, backprop_compatible_rebuild, "input")
        pose, details, _ = _st._build_context_pose(
            *b_args, {"return_chain_ind": return_chain_ind}
        )
        missing, res_types = details["block_has_missing_atoms"], cf["res_types"]
        ckw = dict(
            optimize_hydrogens=opt_h,
            seed=seed,
            flip_NHQ=False,
            optH_minimize=opt_h_minimize,
        )
        packed, replay, dihedrals = pose, None, None
        replay_opth = backprop_compatible_rebuild and opt_h
        if replay_opth:
            empty = np.zeros(pose.block_type_ind.shape, dtype=bool)
            opt = _psc.complete_input(pose, empty, ctx, **ckw)
            dihedrals = _psc.measure_opth_dihedrals(pose, opt, flip_NHQ=False)[
                "dihedrals"
            ]
        if not eager_only or replay_opth:
            replay = _CoordinateReplay(
                pose, canonical, ordering, res_types, dihedrals, observed=observed
            )
        if not backprop_compatible_rebuild and eager_only:
            packed = _psc.complete_input(pose, missing, ctx, **ckw)
        elif not backprop_compatible_rebuild:
            packed, frozen = _psc.complete_input(
                pose, missing, ctx, return_frozen=True, **ckw
            )
            if packed is not pose:
                replay = _PackedReplay(replay, packed, frozen, ctx, res_types, missing)

        outputs = {}
        if return_chain_ind:
            outputs["chain_ind"] = details["chain_ind"]
        if return_block_has_missing_atoms:
            outputs["block_has_missing_atoms"] = missing
        if return_atom_mapping:
            meta, _ = _psc._canonical_metadata(packed.packed_block_types, ordering)
            perms = pose._canonical_replay.methyl_perms
            outputs.update(
                _comp.canonical_atom_mappings(
                    packed, meta.bt_canonical_atom_ind_map, perms
                )
            )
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


def _run_eager_atom37(
    builder, coords, rebuild, outputs, context=None, return_context=False
):
    opt_h, minimize, backprop, seed = rebuild
    chains, mapping, missing = (False, False, False) if return_context else outputs
    res = builder(
        coords,
        opt_h=opt_h,
        opt_h_minimize=minimize,
        backprop_compatible_rebuild=backprop,
        seed=seed,
        return_chain_ind=chains,
        return_atom_mapping=mapping,
        return_block_has_missing_atoms=missing,
    )
    return (res, context) if return_context else res


def prepare_atom37_pose_builder(structure, context, *, unknown_residues="drop"):
    top = _a37.prepare_atom37_biotite_topology(
        structure, context, unknown_residues=unknown_residues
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
        raise TypeError(
            "unsupported Atom37 constructor options: " + ", ".join(sorted(unknown))
        )
    builder = prepare_atom37_pose_builder(
        biotite_structure, context, unknown_residues=unknown_residues
    )
    builder.template.update(canonical_options)
    reb = (optimize_hydrogens, optH_minimize, backprop_compatible_rebuild, packer_seed)
    outs = (return_chain_ind, return_atom_mapping, return_block_has_missing_atoms)
    return _run_eager_atom37(builder, atom37_coords, reb, outs, context, return_context)


class _TensorAtom37Builder(PreparedAtom37PoseBuilder):
    def __init__(self, context, template, routing, n_slots):
        super().__init__(context, template, routing, None, ())
        self.n_slots = n_slots

    def _validate_coords(self, coords):
        expected = (*self.routing.canonical_shape[:2], self.n_slots, 3)
        if coords.shape != expected:
            raise ValueError(f"Atom37 coordinates must have shape {expected}")
        return self._validate_dtype_and_device(coords)

    def _canonical_inputs(self, coords):
        dev = self._validate_coords(coords)
        base = jax.device_put(self._empty_template(), dev)
        return coords[self.routing.source_indices], base, self.routing.target_indices

    def _empty_template(self):
        return np.full((*self.routing.canonical_shape, 3), np.nan, np.float32)

    def _execution_routing(self, example):
        r = self.routing
        return jax.device_put(
            (self._empty_template(), r.source_indices, r.target_indices), example.device
        )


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
    template = dict(
        coords=np.full((*routing.canonical_shape, 3), np.nan, np.float32),
        res_types=types.astype(np.int32),
        chain_id=chains.astype(np.int32),
        disulfides=disulfides,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
        res_gap=res_gap,
        find_additional_disulfides=False,
        find_additional_cyclic_closures=False,
    )
    return _TensorAtom37Builder(context, template, routing, n_slots)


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
    builder = prepare_atom37_tensor_builder(
        res_types,
        chain_id,
        context,
        n_slots=atom37_coords.shape[-2],
        slot_map=slot_map,
        disulfides=disulfides,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
        res_not_connected=res_not_connected,
    )
    reb = (optimize_hydrogens, optH_minimize, backprop_compatible_rebuild, packer_seed)
    outs = (return_chain_ind, return_atom_mapping, return_block_has_missing_atoms)
    return _run_eager_atom37(builder, atom37_coords, reb, outs, context, return_context)


# ---- Standard protein-only AtomWorks encoding ----


@lru_cache(maxsize=8)
def _protein_context(device):
    from tmol_jax.database import ParameterDatabase
    from tmol_jax.pose.packed_block_types import PackedBlockTypes

    db = atomworks_parameter_database(ParameterDatabase.get_default())
    with jax.default_device(device):
        palette = PackedBlockTypes.default(db.chemical)
    return PoseBuildContext(
        parameter_database=db,
        packed_block_types=palette,
        restype_set=palette.restype_set,
        canonical_ordering=_st.CanonicalOrdering.from_chemdb(db.chemical),
    )


def prepare_canonical_aa_atom37_builder(residue_type, chain_iid, *, device=None):
    tokens = np.asarray(residue_type)
    if not np.issubdtype(tokens.dtype, np.integer) or np.any(
        (tokens < 0) | (tokens > ATOMWORKS_NAME3S.index("VAL"))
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
    reb = (optimize_hydrogens, optH_minimize, backprop_compatible_rebuild, packer_seed)
    outs = (return_chain_ind, return_atom_mapping, return_block_has_missing_atoms)
    return _run_eager_atom37(builder, coords, reb, outs)
