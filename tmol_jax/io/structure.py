"""JAX structure I/O: ordering, residue blocks, Biotite, files, export, and sequences."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import jax
import numpy as np

from tmol_core._exports import lazy_exports as _lazy_exports
from tmol_core.io import structure_context as _structure_context
from tmol_core.io.build_context import PoseBuildContext
from tmol_core.runtime import get_runtime
from tmol_core.io.canonical_ordering import CanonicalOrdering as _CanonicalOrdering
from tmol_core.io.missing_atoms import prepare_leaf_atom_flags
from tmol_core.io.optimize_hydrogens import (
    format_missing_heavy_atoms_for_pose,
    remap_atom_mapping,
)
from tmol_core.io.pdb_info import (  # noqa: F401
    DEFAULT_ATOM_B_FACTOR,
    DEFAULT_ATOM_OCCUPANCY,
)
from tmol_core.io.pdb_parsing import parse_pdb
from tmol_core.io.pdb_writing import (  # noqa: F401
    dict_atom_records as atom_records_from_pose_stack,
    write_dict_pdb as write_pose_stack_pdb,
)
from tmol_core.io.residue_blocks import prepare_residue_block_coordinates
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax._ffi import resolve_device as _device
from tmol_jax.database import ParameterDatabase
from tmol_jax.io import _SHARED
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
    flags = (
        prepare_leaf_atom_flags(
            pbt.active_block_types, np.asarray(pbt.atom_is_hydrogen), pbt.max_n_atoms
        )
        if complete_missing
        else None
    )
    rows, coordinates, availability = prepare_residue_block_coordinates(
        blocks,
        pbt.active_block_types,
        complete_missing=complete_missing,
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
            pose, availability, flags, build_context=build_missing_context
        )
    return (pose, context) if return_context else pose


_CANONICAL_OPTIONS = frozenset(
    (
        "find_additional_disulfides",
        "find_additional_cyclic_closures",
        "find_additional_metal_coordination",
        "protonation_variants",
        "metal_sites",
        "require_all_metal_donors",
        "res_not_connected",
    )
)


def _apply_polymer_breaks(cf, co):
    """Map the public connection mask to open polymer ends in a prepared input."""
    from tmol_core.io.polymer_gaps import filter_disconnected_bonds

    mask = cf.pop("res_not_connected", None)
    if mask is None:
        return
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != (*cf["res_types"].shape, 2):
        raise ValueError("res_not_connected must be a boolean [pose, residue, 2] array")
    cf["res_gap"] = mask
    cf["covalent_bonds"] = filter_disconnected_bonds(
        co, cf["res_types"], cf.get("covalent_bonds"), mask
    )


def _canonical_form_from_plan(plan, coords=None):
    aliases = {
        "res_labels": "res_num",
        "residue_insertion_codes": "res_ins_codes",
        "res_not_connected": "res_gap",
    }
    fields = {
        aliases.get(name, name): value
        for name, value in plan.fields.items()
        if value is not None or name in ("atom_b_factor", "atom_occupancy")
    }
    # Match the int32 residue numbers in PDBInfo without wrapping author IDs.
    numbers = fields["res_num"].astype(np.int32, copy=False)
    if not np.array_equal(numbers, fields["res_num"]):
        raise ValueError("residue numbers must fit in int32")
    fields["res_num"] = numbers
    fields["res_name"] = np.broadcast_to(
        np.asarray(plan.residue_names, dtype=object), fields["res_types"].shape
    ).copy()
    if coords is not None:
        fields["coords"] = coords
        fields["atom_is_present"] = jax.numpy.isfinite(coords).all(-1)
    else:
        fields["atom_is_present"] = np.isfinite(fields["coords"]).all(-1)
    return fields


def canonical_form_from_biotite(
    atoms,
    *,
    canonical_ordering=None,
    atom37_coords=None,
    missing_density_distance_threshold=2.4,
    unknown_residues="drop",
    prepare_input=False,
    cut_partners=frozenset(),
    filter_missing_mainchain=True,
):
    """Map supplied atom identities, optionally routing differentiable Atom37 coordinates.

    Set ``prepare_input=True`` to normalize input chemistry and filter missing
    backbones as in ``pose_stack_from_atom_array``. Pass ``unknown_residues="raise"``
    to reject residues absent from the ordering instead of dropping them.
    """
    from tmol_core.io.atom37 import canonical_atom37_coords, validate_atom37_shape
    from tmol_core.io.canonical_atom_array import prepare_canonical_atom_array

    co = canonical_ordering or default_canonical_ordering()
    if atom37_coords is not None:
        validate_atom37_shape(atom37_coords)
        if atom37_coords.dtype != np.float32:
            raise TypeError("atom37_coords must have dtype float32")
        atom37_coords = jax.numpy.asarray(atom37_coords)
    plan = prepare_canonical_atom_array(
        atoms,
        co,
        missing_density_distance_threshold=missing_density_distance_threshold,
        prepare_input=prepare_input or atom37_coords is not None,
        filter_missing_mainchain=filter_missing_mainchain,
        cut_partners=cut_partners,
        atom37_n_poses=None if atom37_coords is None else atom37_coords.shape[0],
        unknown_residues=unknown_residues,
    )
    coords = (
        None
        if atom37_coords is None
        else canonical_atom37_coords(plan, co, atom37_coords)
    )
    return _canonical_form_from_plan(plan, coords)


def pose_stack_from_biotite(
    atoms,
    *,
    canonical_ordering=None,
    packed_block_types=None,
    missing_density_distance_threshold=2.4,
    unknown_residues="drop",
    **kwargs,
):
    from .pose_stack_construction import pose_stack_from_canonical_form

    co = canonical_ordering or default_canonical_ordering()
    canonical = canonical_form_from_biotite(
        atoms,
        canonical_ordering=co,
        missing_density_distance_threshold=missing_density_distance_threshold,
        unknown_residues=unknown_residues,
    )
    canonical["canonical_ordering"] = co
    return pose_stack_from_canonical_form(
        canonical, packed_block_types or default_packed_block_types(), **kwargs
    )


def canonical_form_from_pdb(
    pdb_text_or_path,
    canonical_ordering=None,
    *,
    missing_density_distance_threshold=2.4,
    unknown_residues="drop",
):
    return canonical_form_from_biotite(
        parse_pdb(pdb_text_or_path)["_atom_array"],
        canonical_ordering=canonical_ordering or default_canonical_ordering(),
        missing_density_distance_threshold=missing_density_distance_threshold,
        unknown_residues=unknown_residues,
    )


def pose_stack_from_pdb(
    pdb_input,
    *,
    canonical_ordering=None,
    packed_block_types=None,
    missing_density_distance_threshold=2.4,
    unknown_residues="drop",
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
                unknown_residues=unknown_residues,
            ),
            canonical_ordering=co,
        ),
        pbt,
        **kwargs,
    )


def _input_hydrogens(structure, ph, ordering, chemistry, find_metal_coordination):

    return _structure_context._with_input_hydrogens(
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

        replay = pose._canonical_replay
        pose = apply_fragment_connections_to_pose(pose, fragment_mapping)
        object.__setattr__(pose, "_canonical_replay", replay)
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
    from tmol_jax.ligand import prepare_ligands as ligand_preparer

    device = _device(device)
    with jax.default_device(device):
        prepared = _structure_context.prepare_structure_context(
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
            palette = PackedBlockTypes.default(database.chemical)
            return PoseBuildContext(
                parameter_database=database,
                packed_block_types=palette,
                restype_set=palette.restype_set,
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
    unknown_residues="drop",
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

    device = get_runtime("jax").same_device(
        ("device", device),
        ("context", context.packed_block_types if context is not None else None),
        ("atom37_coords", atom37_coords),
    )
    with jax.default_device(device):
        structure, context = _structure_context.prepare_pose_input(
            biotite_structure,
            context,
            build_context=build_context_from_atom_array,
            default_database=ParameterDatabase.get_default,
            input_hydrogens=_input_hydrogens,
            atom37_coords=atom37_coords,
            find_metal_coordination=find_additional_metal_coordination,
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
                unknown_residues=unknown_residues,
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
            unknown_residues=unknown_residues,
            prepare_input=True,
            cut_partners=context.cut_covalent_partners,
        )
        cf["canonical_ordering"] = context.canonical_ordering
        cf["find_additional_metal_coordination"] = find_additional_metal_coordination
        for name in _CANONICAL_OPTIONS & kwargs.keys():
            cf[name] = kwargs.pop(name)
        _apply_polymer_breaks(cf, context.canonical_ordering)
        return_missing = kwargs.pop("return_block_has_missing_atoms", False)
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
            pose, new_for_old = _optimize_hydrogens(
                pose,
                context._opth_score_function,
                seed=packer_seed,
                minimize=optH_minimize,
                flip_NHQ=True,
                context=context,
            )
            remap_atom_mapping(extra, new_for_old)
        else:
            pose = complete_input(
                pose,
                extra["block_has_missing_atoms"],
                context,
                optimize_hydrogens=optimize_hydrogens,
                seed=packer_seed,
                optH_minimize=optH_minimize,
            )
        return _structure_context.pose_build_result(
            pose,
            extra,
            context=context if return_context else None,
            return_missing=return_missing,
        )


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
    from tmol_core.io.metal_detection import GEOMETRY_NAMES, plan_metal_redetection
    from .pose_stack_construction import pose_stack_from_canonical_form

    pbt = pose_stack.packed_block_types
    co = canonical_ordering or CanonicalOrdering.from_chemdb(pbt.chem_db)
    plan = plan_metal_redetection(
        pose_stack,
        co,
        protonated_donors=protonated_donors,
        tolerance=tolerance,
        only_donor_blocks=only_donor_blocks,
        drop_existing=drop_existing,
    )
    if plan is None:
        return pose_stack
    geometries, rows, cf_coords = plan
    orig_dtype = pose_stack.coords.dtype
    atom_arr = atom_array_from_pose_stack(pose_stack, canonical_ordering=co)
    cf = canonical_form_from_biotite(atom_arr, canonical_ordering=co)
    cf.update(
        canonical_ordering=co,
        coords=cf_coords,
        metal_sites=np.asarray(
            [
                [p, m, GEOMETRY_NAMES.index(name)]
                for (p, m), name in sorted(geometries.items())
            ],
            dtype=np.int64,
        ),
        metal_coordination=(
            np.asarray(rows, dtype=np.int64)
            if rows
            else np.empty((0, 5), dtype=np.int64)
        ),
        find_additional_metal_coordination=False,
    )
    rebuilt = pose_stack_from_canonical_form(cf, pbt)
    if orig_dtype != rebuilt.coords.dtype:
        rebuilt = rebuilt.replace(coords=jnp.asarray(rebuilt.coords, dtype=orig_dtype))
    return rebuilt


__getattr__, __dir__ = _lazy_exports(globals(), _SHARED)
