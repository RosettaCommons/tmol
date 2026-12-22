"""JAX Atom37 and AtomWorks routing over shared chemistry and native replay."""

from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np

from tmol_core.io.atom37 import (
    Atom37MappingError,
    atom37_slot_map_for_ordering as _core_slot_map,
    build_atom37_frozen_indices,
    build_atom37_replay_indices,
    canonical_atom_indices,
    validate_atom37_shape,
    expand_host_canonical_template,
    prepare_atom37_biotite_topology,
    prepare_atom37_routing,
    raise_malformed_atom37_triplets,
    raise_missing_mainchain_coords,
)
from tmol_core.io.atomworks_encoding import (  # noqa: F401
    ATOMWORKS_NAME3S,
    atomworks_from_pose_stack,
    atomworks_parameter_database,
    atomworks_restype_map,
)
from tmol_core.io.build_context import PoseBuildContext
from tmol_core.runtime import get_runtime
from tmol_core.pack.input_completion import packer_atom_table
from ._completion import (
    canonical_atom_mappings,
    complete_hydrogens,
    execute_context_plan,
    execute_metal_placement,
    execution_metadata,
    leaf_execution_metadata,
)
from ._native import generate_leaf_atoms
from .pose_stack_construction import (
    _canonical_metadata,
    complete_input,
    input_packer_atoms,
    measure_opth_dihedrals,
    pose_stack_from_canonical_form,
)
from .structure import (
    CanonicalOrdering,
    _CANONICAL_OPTIONS,
    _apply_fragments_and_check_missing,
    _apply_polymer_breaks,
    _canonical_form_from_plan,
    _device,
)

_binding_executors = {}


def atom37_slot_map_for_ordering(
    canonical_ordering, atom_names_by_slot, *, device=None
):
    return jax.device_put(
        _core_slot_map(canonical_ordering, atom_names_by_slot).astype(np.int32),
        _device(device),
    )


class _CoordinateReplay:
    def __init__(
        self, pose, canonical_coords, ordering, canonical_types, dihedrals=None
    ):
        self.pose = pose
        pbt = pose.packed_block_types
        metadata, flags = _canonical_metadata(pbt, ordering)
        types, offsets = map(np.asarray, (pose.block_type_ind, pose.block_coord_offset))
        plan = pose._canonical_replay
        metal = plan.metal
        c_arr, p_arr, leaf_arr = build_atom37_replay_indices(
            types,
            offsets,
            canonical_types,
            pbt.active_block_types,
            pbt.max_n_atoms,
            metadata.bt_canonical_atom_ind_map,
            flags.is_leaf_atom,
            None if metal is None else metal[0],
            plan.methyl_perms,
        )
        observed = np.isfinite(np.asarray(canonical_coords)).all(-1)
        variable = np.zeros_like(observed)
        variable[tuple(c_arr[:, leaf_arr])] = True
        missing = np.zeros((*types.shape, pbt.max_n_atoms), bool)
        # Conditional leaves depend on the bound topology. Rebuild them
        # during replay so their gradients flow back to the observed sibling.
        p, b, atom, _ = p_arr
        sibling = flags.terminal_chi_sibling[types[p, b], atom]
        present = np.zeros_like(missing)
        present[p, b, atom] = observed[tuple(c_arr)]
        leaf_arr |= (sibling >= 0) & present[p, b, sibling]
        has_dihedral = np.zeros_like(missing)
        if dihedrals is not None:
            dihedrals_host = np.asarray(dihedrals, dtype=pose.coords.dtype)
            if p_arr.shape[1]:
                fin = np.isfinite(dihedrals_host[p_arr[0], p_arr[3]])
                has_dihedral[p_arr[0, fin], p_arr[1, fin], p_arr[2, fin]] = True
        else:
            dihedrals_host = np.empty((0, 0), dtype=pose.coords.dtype)
        h_distances, h_metadata = execution_metadata(pose, missing)
        self.canonical, self.packed = jax.device_put((c_arr, p_arr), pose.device)
        self._state = dict(
            coords=pose.coords,
            canonical=self.canonical,
            packed=self.packed,
            leaf=jax.device_put(leaf_arr, pose.device),
            observed=jax.device_put(observed, pose.device),
            variable_presence=jax.device_put(variable, pose.device),
            leaf_metadata=jax.device_put(
                leaf_execution_metadata(
                    pose, missing, np.zeros(pose.coords.shape[:2], bool)
                ),
                pose.device,
            ),
            dihedrals=jax.device_put(dihedrals_host, pose.device),
            has_dihedral=jax.device_put(has_dihedral, pose.device),
            h_distances=h_distances,
            h_metadata=h_metadata,
            metal=metal,
            context_plan=plan.context,
        )

    def execution(self):
        return _replay_coordinates, self._state


def _valid_source(canonical_coords, state):
    finite = jnp.isfinite(canonical_coords).all(-1)
    return jnp.all(state["variable_presence"] | (finite == state["observed"]))


def _replay_coordinates(canonical_coords, state):
    source = canonical_coords[tuple(state["canonical"])]
    finite = jnp.isfinite(source).all(-1)
    p, b, atom, flat = state["packed"]
    valid = _valid_source(canonical_coords, state)
    coords = (
        state["coords"]
        .at[p, flat]
        .set(jnp.where(finite[:, None], source, state["coords"][p, flat]))
    )
    leaf_meta = state["leaf_metadata"]
    missing = leaf_meta[0].at[p, b, atom].set(state["leaf"] & ~finite)
    flat_missing = leaf_meta[1].at[p, flat].set(state["leaf"] & ~finite)
    if state["metal"] is not None:
        coords = execute_metal_placement(coords, *state["metal"])
    if state["context_plan"]:
        coords = execute_context_plan(coords, state["context_plan"])
    coords = generate_leaf_atoms(
        coords, (missing, flat_missing, *leaf_meta[2:]), dihedrals=state["dihedrals"]
    )
    reorient = missing & ~state["has_dihedral"]
    h_meta = (*state["h_metadata"][:4], reorient, *state["h_metadata"][5:])
    coords = complete_hydrogens(coords, state["h_distances"], h_meta)
    return jnp.where(valid, coords, jnp.nan)


class _PackedReplay:
    def __init__(self, original, packed, frozen, context, types, missing):
        self.original, self.pose = original, packed
        old = original.pose
        block_types = np.asarray(packed.block_type_ind)
        self.frozen = jax.device_put(
            build_atom37_frozen_indices(
                np.asarray(old.block_type_ind),
                block_types,
                np.asarray(old.block_coord_offset),
                np.asarray(packed.block_coord_offset),
                old.packed_block_types.active_block_types,
                packed.packed_block_types.active_block_types,
                frozen,
            ),
            packed.device,
        )
        pbt = packed.packed_block_types
        metadata, _ = _canonical_metadata(pbt, context.canonical_ordering)
        canonical, indices = canonical_atom_indices(
            block_types,
            np.asarray(packed.block_coord_offset),
            metadata.bt_canonical_atom_ind_map,
            old._canonical_replay.methyl_perms,
            types,
        )
        # A rebuilt sidechain belongs to one rotamer, even at observed atoms.
        # Complete OptH blocks and observed backbone atoms still track the input.
        missing = np.asarray(missing)
        if missing.any():
            p, b, atom, _ = indices
            placed = packer_atom_table(
                pbt,
                np.unique(block_types[missing]),
                input_packer_atoms(context, include_na=True),
            )
            keep = ~(missing[p, b] & placed[block_types[p, b], atom])
            canonical, indices = canonical[:, keep], indices[:, keep]
        self.canonical, self.packed = jax.device_put(
            (canonical, indices), packed.device
        )

    def execution(self):
        return _packed_coordinates, (
            self.original.execution()[1],
            self.pose.coords,
            self.frozen,
            self.canonical,
            self.packed,
        )


def _packed_coordinates(canonical, state):
    original, coords, frozen, c_idx, p_idx = state
    rebuilt = _replay_coordinates(canonical, original)
    p, src, dst = frozen
    coords = coords.at[p, dst].set(rebuilt[p, src])
    vals = canonical[tuple(c_idx)]
    p, _, _, dst = p_idx
    coords = coords.at[p, dst].set(
        jnp.where(jnp.isfinite(vals).all(-1)[:, None], vals, coords[p, dst])
    )
    return jnp.where(_valid_source(canonical, original), coords, jnp.nan)


def _bind_coordinates(coords, state):
    base, sources, targets, replay, operands = state
    source = coords[sources]
    valid = jnp.isfinite(source).all(-1) | jnp.isnan(source).all(-1)
    canonical = jnp.where(jnp.all(valid), base.at[targets].set(source), jnp.nan)
    return replay(canonical, operands)


class _BoundAtom37:
    def __init__(self, builder, example, replay, outputs):
        from tmol_jax.score._execution import render_execution

        self.builder, self.pose, self.input_shape, self.outputs = (
            builder,
            replay.pose,
            example.shape,
            outputs,
        )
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
        self.context = context
        self.template = template
        self.routing = routing
        self.fragment_mapping = fragment_mapping
        self.mainchain = mainchain

    def _validate_dtype_and_device(self, coords):
        if coords.dtype != jnp.float32:
            raise TypeError("atom37_coords must have dtype float32")
        return get_runtime("jax").same_device(
            ("atom37_coords", coords), ("context", self.context.packed_block_types)
        )

    def _scatter_validated(self, coords, base, target_indices):
        source = self._mapped_source(coords)
        valid = jnp.isfinite(source).all(-1) | jnp.isnan(source).all(-1)
        return jnp.where(jnp.all(valid), base.at[target_indices].set(source), jnp.nan)

    def _validate_coords(self, coords):
        validate_atom37_shape(coords)
        device = self._validate_dtype_and_device(coords)
        if int(self.routing[0].max()) >= coords.shape[1]:
            raise Atom37MappingError("token_id exceeds atom37_coords token count")
        if self.template["coords"].shape[0] not in (1, coords.shape[0]):
            raise ValueError("topology and atom37_coords pose counts differ")
        return device

    def _canonical_coords(self, coords):
        device = self._validate_coords(coords)
        _, _, residues, atoms = self.routing
        tmpl = self.template["coords"]
        base = jnp.broadcast_to(
            jax.device_put(tmpl, device), (coords.shape[0], *tmpl.shape[1:])
        )
        return self._scatter_validated(coords, base, (slice(None), residues, atoms))

    def _execution_routing(self, example):
        tokens, slots, residues, atoms = self.routing
        n = example.shape[0]
        poses = np.repeat(np.arange(n, dtype=np.int32), len(tokens))
        tmpl = self.template["coords"]
        return jax.device_put(
            (
                np.broadcast_to(tmpl, (n, *tmpl.shape[1:])),
                (poses, np.tile(tokens, n), np.tile(slots, n)),
                (poses, np.tile(residues, n), np.tile(atoms, n)),
            ),
            example.device,
        )

    def _mapped_source(self, coords):
        return coords[:, self.routing[0], self.routing[1]]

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
        canonical = self._canonical_coords(example_coords)
        source = np.asarray(self._mapped_source(example_coords))
        malformed = ~(np.isfinite(source).all(-1) | np.isnan(source).all(-1))
        if malformed.any():
            raise_malformed_atom37_triplets(
                malformed, np.isinf(source).any(-1), self.routing
            )
        canonical_host = np.asarray(canonical)
        if self.mainchain:
            residues, atoms, _ = zip(*self.mainchain)
            absent = ~np.isfinite(canonical_host[:, residues, atoms]).all(-1)
            if absent.any():
                raise_missing_mainchain_coords(absent, self.mainchain)
        cf = expand_host_canonical_template(self.template, example_coords.shape[0])
        _apply_polymer_breaks(cf, self.context.canonical_ordering)
        cf.update(
            coords=canonical_host,
            atom_is_present=np.isfinite(canonical_host).all(-1),
            canonical_ordering=self.context.canonical_ordering,
        )
        pose, details = pose_stack_from_canonical_form(
            cf,
            self.context.packed_block_types,
            compact_padding=True,
            build_missing_context=True,
            ligand_hydrogens="input",
            return_block_has_missing_atoms=True,
            return_chain_ind=return_chain_ind,
            packer_atoms=input_packer_atoms(self.context),
        )
        pose = _apply_fragments_and_check_missing(
            pose,
            details["block_has_missing_atoms"],
            self.fragment_mapping,
            backprop_compatible_rebuild,
        )
        complete_kw = dict(
            optimize_hydrogens=opt_h,
            seed=seed,
            flip_NHQ=False,
            optH_minimize=opt_h_minimize,
        )
        ordering, res_types = self.context.canonical_ordering, cf["res_types"]
        if eager_only and (not backprop_compatible_rebuild or not opt_h):
            packed = (
                pose
                if backprop_compatible_rebuild
                else complete_input(
                    pose,
                    details["block_has_missing_atoms"],
                    self.context,
                    **complete_kw,
                )
            )
            replay = None
        elif backprop_compatible_rebuild:
            dihedrals = None
            if opt_h:
                packed = complete_input(
                    pose,
                    np.zeros(pose.block_type_ind.shape, dtype=bool),
                    self.context,
                    **complete_kw,
                )
                dihedrals = measure_opth_dihedrals(pose, packed, flip_NHQ=False)[
                    "dihedrals"
                ]
            replay = _CoordinateReplay(
                pose, canonical, ordering, res_types, dihedrals=dihedrals
            )
            packed = pose
        else:
            replay = _CoordinateReplay(pose, canonical, ordering, res_types)
            packed, frozen = complete_input(
                pose,
                details["block_has_missing_atoms"],
                self.context,
                return_frozen=True,
                **complete_kw,
            )
            if packed is not pose:
                replay = _PackedReplay(
                    replay,
                    packed,
                    frozen,
                    self.context,
                    res_types,
                    details["block_has_missing_atoms"],
                )

        outputs = {}
        if return_chain_ind:
            outputs["chain_ind"] = details["chain_ind"]
        if return_block_has_missing_atoms:
            outputs["block_has_missing_atoms"] = details["block_has_missing_atoms"]
        if return_atom_mapping:
            metadata, _ = _canonical_metadata(packed.packed_block_types, ordering)
            outputs.update(
                canonical_atom_mappings(
                    packed,
                    metadata.bt_canonical_atom_ind_map,
                    pose._canonical_replay.methyl_perms,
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
        result = self._build_prepared(coords, eager_only=True, **options)
        return result(coords) if isinstance(result, _BoundAtom37) else result


def _run_eager_atom37(
    builder,
    atom37_coords,
    context,
    *,
    optimize_hydrogens,
    optH_minimize,
    backprop_compatible_rebuild,
    packer_seed,
    return_context,
    return_chain_ind,
    return_atom_mapping,
    return_block_has_missing_atoms,
):
    result = builder(
        atom37_coords,
        opt_h=optimize_hydrogens,
        opt_h_minimize=optH_minimize,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        seed=packer_seed,
        return_chain_ind=return_chain_ind and not return_context,
        return_atom_mapping=return_atom_mapping and not return_context,
        return_block_has_missing_atoms=return_block_has_missing_atoms
        and not return_context,
    )
    return (result, context) if return_context else result


def prepare_atom37_pose_builder(structure, context, *, unknown_residues="drop"):
    topology = prepare_atom37_biotite_topology(
        structure, context, unknown_residues=unknown_residues
    )
    template = _canonical_form_from_plan(topology.plan)
    template.update(
        find_additional_disulfides=False, find_additional_cyclic_closures=False
    )
    return PreparedAtom37PoseBuilder(
        context,
        template,
        topology.routing,
        topology.fragment_mapping,
        topology.required_mainchain_entries,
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
    unknown = canonical_options.keys() - _CANONICAL_OPTIONS
    if unknown:
        raise TypeError(
            "unsupported Atom37 constructor options: " + ", ".join(sorted(unknown))
        )
    builder = prepare_atom37_pose_builder(
        biotite_structure, context, unknown_residues=unknown_residues
    )
    builder.template.update(canonical_options)
    return _run_eager_atom37(
        builder,
        atom37_coords,
        context,
        optimize_hydrogens=optimize_hydrogens,
        optH_minimize=optH_minimize,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        packer_seed=packer_seed,
        return_context=return_context,
        return_chain_ind=return_chain_ind,
        return_atom_mapping=return_atom_mapping,
        return_block_has_missing_atoms=return_block_has_missing_atoms,
    )


class _TensorAtom37Builder(PreparedAtom37PoseBuilder):
    def __init__(self, context, template, routing, n_slots):
        super().__init__(context, template, routing, None, ())
        self.n_slots = n_slots

    def _mapped_source(self, coords):
        return coords[self.routing.source_indices]

    def _validate_coords(self, coords):
        expected = (*self.routing.canonical_shape[:2], self.n_slots, 3)
        if coords.shape != expected:
            raise ValueError(f"Atom37 coordinates must have shape {expected}")
        return self._validate_dtype_and_device(coords)

    def _canonical_coords(self, coords):
        device = self._validate_coords(coords)
        base = jax.device_put(
            np.full((*self.routing.canonical_shape, 3), np.nan, np.float32), device
        )
        return self._scatter_validated(coords, base, self.routing.target_indices)

    def _execution_routing(self, example):
        base = np.full((*self.routing.canonical_shape, 3), np.nan, np.float32)
        return jax.device_put(
            (base, self.routing.source_indices, self.routing.target_indices),
            example.device,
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
    routing = prepare_atom37_routing(
        types, slot_map, n_slots, context.canonical_ordering
    )
    template = dict(
        coords=np.full((*routing.canonical_shape, 3), np.nan, np.float32),
        res_types=types.astype(np.int32),
        chain_id=chains.astype(np.int32),
        disulfides=disulfides,
        cyclic_bonds=cyclic_bonds,
        covalent_bonds=covalent_bonds,
        res_gap=(
            np.zeros((*types.shape, 2), bool)
            if res_not_connected is None
            else np.asarray(res_not_connected)
        ),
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
    return _run_eager_atom37(
        builder,
        atom37_coords,
        context,
        optimize_hydrogens=optimize_hydrogens,
        optH_minimize=optH_minimize,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        packer_seed=packer_seed,
        return_context=return_context,
        return_chain_ind=return_chain_ind,
        return_atom_mapping=return_atom_mapping,
        return_block_has_missing_atoms=return_block_has_missing_atoms,
    )


# ---- Standard protein-only AtomWorks encoding ----


@lru_cache(maxsize=8)
def _protein_context(device):
    from tmol_jax.database import ParameterDatabase
    from tmol_jax.pose.packed_block_types import PackedBlockTypes

    database = atomworks_parameter_database(ParameterDatabase.get_default())
    with jax.default_device(device):
        palette = PackedBlockTypes.default(database.chemical)
    return PoseBuildContext(
        parameter_database=database,
        packed_block_types=palette,
        restype_set=palette.restype_set,
        canonical_ordering=CanonicalOrdering.from_chemdb(database.chemical),
    )


def prepare_canonical_aa_atom37_builder(residue_type, chain_iid, *, device=None):
    tokens = np.asarray(residue_type)
    if not np.issubdtype(tokens.dtype, np.integer) or np.any(
        (tokens < 0) | (tokens > ATOMWORKS_NAME3S.index("VAL"))
    ):
        raise ValueError("residue_type must contain protein tokens 1..20 or padding 0")
    context = _protein_context(_device(device))
    types = atomworks_restype_map(context.canonical_ordering)[tokens]
    builder = prepare_atom37_tensor_builder(types, chain_iid, context)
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
    return prepare_canonical_aa_atom37_builder(
        residue_type, chain_iid, device=coords.device
    )(
        coords,
        opt_h=optimize_hydrogens,
        opt_h_minimize=optH_minimize,
        backprop_compatible_rebuild=backprop_compatible_rebuild,
        seed=packer_seed,
        return_chain_ind=return_chain_ind,
        return_atom_mapping=return_atom_mapping,
        return_block_has_missing_atoms=return_block_has_missing_atoms,
    )
