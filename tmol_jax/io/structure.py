"""JAX structure I/O: ordering, residue blocks, Biotite, files, export, and sequences."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import jax
import numpy as np

from tmol_core.io.build_context import PoseBuildContext
from tmol_core.io.canonical_ordering import CanonicalOrdering as _CanonicalOrdering
from tmol_core.io.canonical_records import (  # noqa: F401
    _canonical_form_from_records,
    _polymer_gaps,
    canonical_form_from_biotite as _core_cf_from_biotite,
)
from tmol_core.io.missing_atoms import prepare_leaf_atom_flags
from tmol_core.io.optimize_hydrogens import format_missing_heavy_atoms_for_pose
from tmol_core.io.pdb_info import (  # noqa: F401
    DEFAULT_ATOM_B_FACTOR,
    DEFAULT_ATOM_OCCUPANCY,
)
from tmol_core.io.pdb_parsing import _records_from_biotite, parse_pdb  # noqa: F401
from tmol_core.io.pdb_writing import (  # noqa: F401
    dict_atom_records as atom_records_from_pose_stack,
    write_dict_pdb as write_pose_stack_pdb,
)
from tmol_core.io.residue_blocks import prepare_residue_block_coordinates
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax._ffi import resolve_device as _device
from tmol_jax.database import ParameterDatabase
from tmol_jax.pose.packed_block_types import PackedBlockTypes

_CONTEXTS = WeakIdentityLRU()

AtomArrayBuildContext = PoseBuildContext
SequenceBuildContext = PoseBuildContext


class CanonicalOrdering(_CanonicalOrdering):
    """Shared canonical residue and atom identities with frontend lookups."""


@lru_cache(maxsize=1)
def default_canonical_ordering() -> CanonicalOrdering:
    from tmol_jax.chemical.patched_chemdb import default_patched_chemdb

    return CanonicalOrdering.from_chemdb(default_patched_chemdb())


@lru_cache(maxsize=8)
def _default_packed_block_types_for_device(device) -> Any:
    with jax.default_device(device):
        return PackedBlockTypes.default()


def default_packed_block_types(device=None) -> Any:
    return _default_packed_block_types_for_device(_device(device))


@dataclass(frozen=True)
class ResidueBlock:
    """One exact database residue type, with coordinates labeled by atom name."""

    residue_type: str
    atom_names: Sequence[str]
    coords: Any


def pose_stack_from_residue_blocks(
    blocks,
    *,
    parameter_database=None,
    context=None,
    connections=None,
    return_context=False,
    build_missing_leaf_atoms=False,
    build_missing_context=False,
):
    """Build a heterogeneous batch of fully specified residue blocks."""
    from tmol_core.pose.builder import PoseStackBuilder
    from tmol_jax.chemical.restypes import _refined_from_raw
    from ._completion import complete_missing_atoms

    if context is not None and parameter_database is not None:
        raise ValueError("pass either context or parameter_database")
    blocks = [list(pose) for pose in blocks]
    if not blocks or not any(blocks):
        raise ValueError("pose batch contains no residues")
    if context is None:
        parameter_database = parameter_database or ParameterDatabase.get_default()
        names = dict.fromkeys(b.residue_type for pose in blocks for b in pose)
        available = {rt.name: rt for rt in parameter_database.chemical.residues}
        unknown = names.keys() - available.keys()
        if unknown:
            raise ValueError(f"unknown residue types: {sorted(unknown)}")
        types = [_refined_from_raw(available[name]) for name in names]
        context = PoseBuildContext(
            parameter_database,
            PackedBlockTypes.from_restypes(parameter_database.chemical, types),
        )
    pbt = context.packed_block_types
    complete_missing = build_missing_leaf_atoms or build_missing_context
    leaves = (
        prepare_leaf_atom_flags(
            pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
        ).is_leaf_atom
        if complete_missing
        else None
    )
    rows, coordinates, availability = prepare_residue_block_coordinates(
        blocks,
        pbt.active_block_types,
        leaves=leaves,
        build_missing_context=build_missing_context,
    )
    pose = PoseStackBuilder.from_block_types_and_coords(
        pbt,
        rows,
        coordinates,
        [[str(i) for i in range(len(p))] for p in blocks],
        [list(range(1, len(p) + 1)) for p in blocks],
        connections_per_pose=[()] * len(blocks) if connections is None else connections,
    )
    if complete_missing:
        pose = complete_missing_atoms(
            pose, availability, build_context=build_missing_context
        )
    return (pose, context) if return_context else pose


def _canonical_form_from_plan(plan):
    aliases = {
        "res_labels": "res_num",
        "residue_insertion_codes": "res_ins_codes",
        "res_not_connected": "res_gap",
    }
    fields = {
        aliases.get(name, name): value
        for name, value in plan.fields.items()
        if value is not None
    }
    fields["res_name"] = np.broadcast_to(
        np.asarray(plan.residue_names, dtype=object), fields["res_types"].shape
    ).copy()
    fields["atom_is_present"] = np.isfinite(fields["coords"]).all(axis=-1)
    return fields


def canonical_form_from_biotite(
    atoms,
    *,
    canonical_ordering=None,
    missing_density_distance_threshold=2.4,
    prepare_input=False,
    cut_partners=frozenset(),
    filter_missing_mainchain=True,
):
    co = canonical_ordering or default_canonical_ordering()
    if prepare_input:
        from tmol_core.io.canonical_atom_array import prepare_canonical_atom_array

        plan = prepare_canonical_atom_array(
            atoms,
            co,
            missing_density_distance_threshold=missing_density_distance_threshold,
            filter_missing_mainchain=filter_missing_mainchain,
            cut_partners=cut_partners,
        )
        return _canonical_form_from_plan(plan)
    return _core_cf_from_biotite(
        atoms, co, missing_density_distance_threshold=missing_density_distance_threshold
    )


def pose_stack_from_biotite(
    atoms,
    *,
    canonical_ordering=None,
    packed_block_types=None,
    missing_density_distance_threshold=2.4,
    **kwargs,
):
    from .pose_stack_construction import pose_stack_from_canonical_form

    co = canonical_ordering or default_canonical_ordering()
    canonical = canonical_form_from_biotite(
        atoms,
        canonical_ordering=co,
        missing_density_distance_threshold=missing_density_distance_threshold,
    )
    canonical["canonical_ordering"] = co
    return pose_stack_from_canonical_form(
        canonical, packed_block_types or default_packed_block_types(), **kwargs
    )


def canonical_form_from_pdb(
    pdb_text_or_path, canonical_ordering=None, *, missing_density_distance_threshold=2.4
):
    return canonical_form_from_biotite(
        parse_pdb(pdb_text_or_path)["_atom_array"],
        canonical_ordering=canonical_ordering or default_canonical_ordering(),
        missing_density_distance_threshold=missing_density_distance_threshold,
    )


def pose_stack_from_pdb(
    pdb_input,
    *,
    canonical_ordering=None,
    packed_block_types=None,
    missing_density_distance_threshold=2.4,
    **kwargs,
):
    from .pose_stack_construction import pose_stack_from_canonical_form

    co = canonical_ordering or default_canonical_ordering()
    pbt = packed_block_types or default_packed_block_types()
    return pose_stack_from_canonical_form(
        dict(
            canonical_form_from_pdb(
                pdb_input,
                co,
                missing_density_distance_threshold=missing_density_distance_threshold,
            ),
            canonical_ordering=co,
        ),
        pbt,
        **kwargs,
    )


def _input_hydrogens(structure, ph, ordering, chemistry, find_metal_coordination):
    from tmol_core.io import structure_context as _common

    return _common._with_input_hydrogens(
        structure,
        ph,
        ordering,
        chemistry,
        find_metal_coordination,
        default_canonical_ordering=default_canonical_ordering,
    )


def _apply_fragments_and_check_missing(pose, missing, fragment_mapping, backprop):
    if fragment_mapping is not None:
        from tmol_core.ligand.fragment_imposition import (
            apply_fragment_connections_to_pose,
        )

        metal = getattr(pose, "_canonical_metal_replay", None)
        ctx_plan = getattr(pose, "_canonical_context_replay", ())
        pose = apply_fragment_connections_to_pose(pose, fragment_mapping)
        object.__setattr__(pose, "_canonical_metal_replay", metal)
        object.__setattr__(pose, "_canonical_context_replay", ctx_plan)
    if backprop and bool(np.asarray(missing).any()):
        raise ValueError(format_missing_heavy_atoms_for_pose(pose, missing))
    return pose


def build_context_from_atom_array(
    biotite_structure,
    *,
    device=None,
    param_db=None,
    prepare_ligands=False,
    ligand_ph=7.4,
    strict_atom_types=False,
    strict_ligands=True,
    ligand_params_files=None,
    chem_comp_types=None,
    ligand_seed=None,
    ligand_hydrogens="names",
    ligand_params_output=None,
):
    """Prepare reusable chemistry and parameter context for molecular AtomArrays."""
    from tmol_core.io import structure_context as _common
    from tmol_jax.ligand import prepare_ligands as ligand_preparer

    device = _device(device)
    with jax.default_device(device):
        prepared = _common.prepare_structure_context(
            biotite_structure,
            parameter_database=param_db,
            default_database=ParameterDatabase.get_default,
            prepare_ligands=prepare_ligands,
            ligand_ph=ligand_ph,
            strict_atom_types=strict_atom_types,
            strict_ligands=strict_ligands,
            ligand_params_files=ligand_params_files,
            chem_comp_types=chem_comp_types,
            ligand_seed=ligand_seed,
            ligand_hydrogens=ligand_hydrogens,
            ligand_params_output=ligand_params_output,
            input_hydrogens=_input_hydrogens,
            ligand_preparer=ligand_preparer,
        )
        database = prepared.parameter_database

        def create():
            ordering = prepared.canonical_ordering or CanonicalOrdering.from_chemdb(
                database.chemical
            )
            return PoseBuildContext(
                parameter_database=database,
                packed_block_types=PackedBlockTypes.default(database.chemical),
                canonical_ordering=ordering,
                fragment_definitions=prepared.fragment_definitions,
                cut_covalent_partners=prepared.cut_covalent_partners,
            )

        return (
            _CONTEXTS.get_or_create(database, (device,), create)
            if prepared.use_default_context
            else create()
        )


def pose_stack_from_atom_array(
    biotite_structure,
    *,
    device=None,
    param_db=None,
    context=None,
    prepare_ligands=False,
    ligand_ph=7.4,
    strict_atom_types=False,
    strict_ligands=True,
    ligand_params_files=None,
    chem_comp_types=None,
    ligand_seed=None,
    ligand_hydrogens="names",
    ligand_params_output=None,
    optimize_hydrogens=True,
    optH_minimize=False,
    backprop_compatible_rebuild=None,
    packer_seed=None,
    return_context=False,
    missing_density_distance_threshold=2.4,
    find_additional_metal_coordination=True,
    atom37_coords=None,
    **kwargs,
):
    """Build a JAX molecular pose using shared normalization, chemistry and input H."""
    from .pose_stack_construction import (
        complete_input,
        input_packer_atoms,
        optimize_hydrogens as _optimize_hydrogens,
        pose_stack_from_canonical_form,
    )

    device = _device(device)
    with jax.default_device(device):
        if context is not None:
            if param_db is not None or ligand_params_files or prepare_ligands:
                raise ValueError(
                    "context already carries prepared chemistry; do not also pass a database or preparation options"
                )
            if context.packed_block_types.n_atoms.device != device:
                raise ValueError("context and requested device must match")
        else:
            context = build_context_from_atom_array(
                biotite_structure,
                device=device,
                param_db=param_db,
                prepare_ligands=prepare_ligands,
                ligand_ph=ligand_ph,
                strict_atom_types=strict_atom_types,
                strict_ligands=strict_ligands,
                ligand_params_files=ligand_params_files,
                chem_comp_types=chem_comp_types,
                ligand_seed=ligand_seed,
                ligand_hydrogens=ligand_hydrogens,
                ligand_params_output=ligand_params_output,
            )
        if atom37_coords is not None:
            from .atom37 import pose_stack_from_atom37_and_topology

            return pose_stack_from_atom37_and_topology(
                atom37_coords,
                biotite_structure,
                context,
                optimize_hydrogens=optimize_hydrogens,
                optH_minimize=optH_minimize,
                backprop_compatible_rebuild=(
                    True
                    if backprop_compatible_rebuild is None
                    else backprop_compatible_rebuild
                ),
                packer_seed=packer_seed,
                return_context=return_context,
                find_additional_metal_coordination=find_additional_metal_coordination,
                **kwargs,
            )
        structure = _input_hydrogens(
            biotite_structure,
            ligand_ph,
            context.canonical_ordering,
            context.parameter_database.chemical,
            find_additional_metal_coordination,
        )
        fragment_mapping = None
        if context.fragment_definitions:
            from tmol_core.ligand._fragmentation import _expand_fragmented_ligands

            structure, fragment_mapping = _expand_fragmented_ligands(
                structure, context.fragment_definitions
            )
        cf = canonical_form_from_biotite(
            structure,
            canonical_ordering=context.canonical_ordering,
            missing_density_distance_threshold=missing_density_distance_threshold,
            prepare_input=True,
            cut_partners=context.cut_covalent_partners,
        )
        cf["canonical_ordering"] = context.canonical_ordering
        cf["find_additional_metal_coordination"] = find_additional_metal_coordination
        for name in (
            "find_additional_disulfides",
            "find_additional_cyclic_closures",
            "protonation_variants",
            "metal_sites",
            "require_all_metal_donors",
        ):
            if name in kwargs:
                cf[name] = kwargs.pop(name)
        pose, extra = pose_stack_from_canonical_form(
            cf,
            context.packed_block_types,
            return_block_has_missing_atoms=True,
            packer_atoms=input_packer_atoms(context),
            compact_padding=True,
            build_missing_context=True,
            ligand_hydrogens=ligand_hydrogens,
            **kwargs,
        )
        use_backprop = bool(backprop_compatible_rebuild)
        pose = _apply_fragments_and_check_missing(
            pose, extra["block_has_missing_atoms"], fragment_mapping, use_backprop
        )
        if use_backprop and optimize_hydrogens:
            pose, _ = _optimize_hydrogens(
                pose,
                context._opth_score_function,
                seed=packer_seed,
                minimize=optH_minimize,
                flip_NHQ=True,
                context=context,
            )
        else:
            pose = complete_input(
                pose,
                extra["block_has_missing_atoms"],
                context,
                optimize_hydrogens=optimize_hydrogens,
                seed=packer_seed,
                optH_minimize=optH_minimize,
            )
        return (pose, context) if return_context else pose


def pose_stack_from_file(
    source,
    *,
    device=None,
    file_format=None,
    model=1,
    assembly_id=None,
    residue_start=None,
    residue_end=None,
    **kwargs,
):
    """Read molecular files with the common reader and build a JAX pose."""
    from tmol_core.io import structure_io as _structure_io

    return _structure_io.pose_stack_from_file(
        source,
        file_format=file_format,
        model=model,
        assembly_id=assembly_id,
        residue_start=residue_start,
        residue_end=residue_end,
        device=device,
        _backend="jax",
        **kwargs,
    )


def atom_array_from_pose_stack(
    pose_stack,
    canonical_ordering=None,
    merge_fragments=True,
    include_virtual_atoms=False,
    *,
    co=None,
):
    """Export atoms, declared bonds, metadata and original ligand/metal identities."""
    from tmol_core.io.structure_export import (
        atom_array_from_pose_stack as _core_atom_array_from_pose_stack,
    )

    return _core_atom_array_from_pose_stack(
        pose_stack,
        canonical_ordering=co if co is not None else canonical_ordering,
        merge_fragments=merge_fragments,
        include_virtual_atoms=include_virtual_atoms,
    )


def extended_pose_stack_from_sequences(
    seqs,
    *,
    device=None,
    param_db=None,
    termini=True,
    context=None,
    return_context=False,
):
    """Build ideal extended molecules from the mature sequence grammar."""
    from tmol_core.io import extended as _extended

    return _extended.extended_pose_stack_from_sequences(
        seqs,
        context=context,
        param_db=param_db,
        termini=termini,
        return_context=return_context,
        device=device,
        backend="jax",
    )


def redetect_metal_coordination(
    pose_stack,
    *,
    protonated_donors=None,
    tolerance=0.55,
    only_donor_blocks=None,
    drop_existing=False,
    canonical_ordering=None,
):
    """Redeclare metal coordination sites on a JAX ``PoseStack`` from its coordinates."""
    import jax.numpy as jnp
    from tmol_core.io.canonical import _create_bt_to_canonical_atom_mapping
    from tmol_core.io.metal_detection import (
        GEOMETRY_NAMES,
        find_metal_geometries,
        metal_connection_rows,
        metal_table,
    )
    from .pose_stack_construction import pose_stack_from_canonical_form

    pbt = pose_stack.packed_block_types
    geometry_of = {
        i: bt.metal_sites[0].geometry
        for i, bt in enumerate(pbt.active_block_types)
        if bt.metal_sites
    }
    if not geometry_of:
        return pose_stack
    bti = np.asarray(pose_stack.block_type_ind, dtype=np.int64)
    present_metals = [
        (int(p), int(b)) for p, b in zip(*np.nonzero(np.isin(bti, list(geometry_of))))
    ]
    if not present_metals:
        return pose_stack

    co = canonical_ordering or CanonicalOrdering.from_chemdb(pbt.chem_db)
    orig_dtype = pose_stack.coords.dtype
    geometries = {pm: geometry_of[int(bti[pm])] for pm in present_metals}

    # Export to canonical host representation so metal geometry matching sees
    # current coordinates and existing declared connections.
    n_poses, max_n_res = pose_stack.n_poses, pose_stack.max_n_blocks
    max_can = co.max_n_canonical_atoms
    bt_classes, can_map = _create_bt_to_canonical_atom_mapping(co, pbt)
    is_real = bti >= 0
    cf_res_types = np.full((n_poses, max_n_res), -1, dtype=np.int32)
    cf_res_types[is_real] = bt_classes[bti[is_real]]
    coords_np = np.asarray(pose_stack.coords, dtype=np.float32)
    offsets_np = np.asarray(pose_stack.block_coord_offset, dtype=np.int64)
    cf_coords = np.full((n_poses, max_n_res, max_can, 3), np.nan, dtype=np.float32)
    n_atoms_arr = np.asarray(pbt.n_atoms, dtype=np.int64)
    for p, b in zip(*np.nonzero(is_real)):
        bt_i = int(bti[p, b])
        off = int(offsets_np[p, b])
        na = int(n_atoms_arr[bt_i])
        slots = can_map[bt_i, :na]
        valid = slots >= 0
        cf_coords[p, b, slots[valid]] = coords_np[p, off : off + na][valid]

    irc = np.asarray(pose_stack.inter_residue_connections, dtype=np.int64)
    held = []
    for p, m in present_metals:
        mbt = pbt.active_block_types[int(bti[p, m])]
        site_names = sorted({s.conn for s in mbt.metal_sites})
        for k, name in enumerate(site_names):
            partner, pconn = irc[p, m, mbt.connection_to_cidx[name]]
            if partner >= 0:
                other = pbt.active_block_types[int(bti[p, partner])]
                atom_name = other.atoms[other.connections[int(pconn)].atom_index].name
                can_idx = co.restypes_atom_index_mapping[other.io_equiv_class][
                    atom_name
                ]
                held.append((p, m, k, int(partner), int(can_idx)))

    droppable = (
        None
        if drop_existing is True
        else (set() if drop_existing is False else {int(b) for b in drop_existing})
    )
    required = {}
    for p, m, _, donor, atom in held:
        if droppable is None or donor in droppable:
            continue
        required.setdefault((p, m), set()).add((donor, atom))

    excluded = None
    if only_donor_blocks is not None:
        excluded = np.ones((n_poses, max_n_res), dtype=bool)
        for blk in only_donor_blocks:
            excluded[:, int(blk)] = False

    _, assignments = find_metal_geometries(
        co,
        pbt.chem_db,
        cf_res_types,
        cf_coords,
        geometries=geometries,
        tolerance=tolerance,
        excluded_donor_residues=excluded,
        required_donors=required,
        protonated_donors=(
            None if protonated_donors is None else np.asarray(protonated_donors, bool)
        ),
    )
    sites_in = {g["name"]: len(g["vertices"]) for g in metal_table()["geometries"]}
    rows = [
        tuple(map(int, row))
        for row in metal_connection_rows(assignments)
        if row[2] < sites_in.get(geometries.get((int(row[0]), int(row[1])), ""), 0)
    ]
    if sorted(rows) == sorted(held):
        return pose_stack

    # Rebuild pose with updated metal coordination declarations.
    atom_arr = atom_array_from_pose_stack(pose_stack, canonical_ordering=co)
    cf = canonical_form_from_biotite(atom_arr, canonical_ordering=co)
    cf["canonical_ordering"] = co
    cf["coords"] = cf_coords.copy()
    for p, m in {(r[0], r[1]) for r in rows}:
        mbt = pbt.active_block_types[int(bti[p, m])]
        idx_map = co.restypes_atom_index_mapping[mbt.io_equiv_class]
        for site in mbt.metal_sites:
            for vname in site.site_virts:
                if vname in idx_map:
                    cf["coords"][p, m, idx_map[vname]] = np.nan
    cf["metal_sites"] = np.asarray(
        [
            [p, m, GEOMETRY_NAMES.index(name)]
            for (p, m), name in sorted(geometries.items())
        ],
        dtype=np.int64,
    )
    cf["metal_coordination"] = (
        np.asarray(rows, dtype=np.int64) if rows else np.empty((0, 5), dtype=np.int64)
    )
    cf["find_additional_metal_coordination"] = False
    rebuilt = pose_stack_from_canonical_form(cf, pbt, device=pose_stack.device)
    if orig_dtype != rebuilt.coords.dtype:
        rebuilt = rebuilt.replace(coords=jnp.asarray(rebuilt.coords, dtype=orig_dtype))
    return rebuilt


def __getattr__(name):
    if name in ("view", "switchable_view", "overlay_view", "selection_gallery"):
        from tmol_core.io import visualize

        val = getattr(visualize, name)
        globals()[name] = val
        return val
    if name in ("atom_array_from_file", "file_from_atom_array", "file_from_pose_stack"):
        from tmol_core.io import structure_io

        val = getattr(structure_io, name)
        globals()[name] = val
        return val
    raise AttributeError(name)
