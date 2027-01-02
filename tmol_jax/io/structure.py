"""JAX structure I/O: ordering, residue blocks, Biotite, files, export, and sequences."""

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Sequence

import jax
import jax.numpy as _jnp
import numpy as np

from tmol_core._exports import lazy_exports as _lazy_exports
from tmol_core.io import pdb_info as _pi, pdb_writing as _pw, structure_context as _sc
from tmol_core.io.build_context import PoseBuildContext
from tmol_core.io.canonical_ordering import CanonicalOrdering as _CanonicalOrdering
from tmol_core.io.missing_atoms import prepare_leaf_atom_flags  # noqa: F401
from tmol_core.io.optimize_hydrogens import (
    format_missing_heavy_atoms_for_pose,
    remap_atom_mapping,
)
from tmol_core.io.pdb_parsing import parse_pdb
from tmol_core.io.residue_blocks import prepare_residue_block_coordinates
from tmol_core.runtime import get_runtime
from tmol_core.weak_identity_cache import WeakIdentityLRU
from tmol_jax._ffi import resolve_device as _device
from tmol_jax.database import ParameterDatabase
from tmol_jax.io import _SHARED
from tmol_jax.pose.packed_block_types import PackedBlockTypes

DEFAULT_ATOM_B_FACTOR = _pi.DEFAULT_ATOM_B_FACTOR
DEFAULT_ATOM_OCCUPANCY = _pi.DEFAULT_ATOM_OCCUPANCY
atom_records_from_pose_stack = _pw.dict_atom_records
write_pose_stack_pdb = _pw.write_dict_pdb
_CONTEXTS = WeakIdentityLRU()
AtomArrayBuildContext = SequenceBuildContext = PoseBuildContext

_BIOTITE_KEYS = "missing_density_distance_threshold unknown_residues"
_LIGAND_KEYS = (
    "prepare_ligands ligand_ph strict_atom_types strict_ligands "
    "ligand_params_files chem_comp_types ligand_seed ligand_hydrogens "
    "ligand_params_output"
)
_ATOM37_KEYS = (
    "unknown_residues optimize_hydrogens optH_minimize "
    "backprop_compatible_rebuild packer_seed return_context "
    "find_additional_metal_coordination"
)
_CANONICAL_OPTIONS = frozenset(
    "find_additional_disulfides find_additional_cyclic_closures "
    "find_additional_metal_coordination protonation_variants metal_sites "
    "require_all_metal_donors res_not_connected".split()
)
_PLAN_ALIASES = {
    "res_labels": "res_num",
    "residue_insertion_codes": "res_ins_codes",
    "res_not_connected": "res_gap",
}
_CTX_POSE_OPTS = dict(
    return_block_has_missing_atoms=True,
    compact_padding=True,
    build_missing_context=True,
)


def _pick(ns, keys):
    return {k: ns[k] for k in (keys.split() if isinstance(keys, str) else keys)}


class CanonicalOrdering(_CanonicalOrdering):
    """Shared canonical residue and atom identities with frontend lookups."""


@lru_cache(maxsize=1)
def default_canonical_ordering() -> CanonicalOrdering:
    return CanonicalOrdering.from_chemdb(ParameterDatabase.get_default().chemical)


@lru_cache(maxsize=8)
def _default_packed_block_types_for_device(device) -> Any:
    return PackedBlockTypes.default(
        ParameterDatabase.get_default().chemical, device=device
    )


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
    from tmol_core.io.canonical_build import _leaf_flags

    if context is not None and parameter_database is not None:
        raise ValueError("pass either context or parameter_database")
    blocks = [list(pose) for pose in blocks]
    if not blocks or not any(blocks):
        raise ValueError("pose batch contains no residues")
    if context is None:
        db = parameter_database or ParameterDatabase.get_default()
        names = dict.fromkeys(b.residue_type for pose in blocks for b in pose)
        avail = {rt.name: rt for rt in db.chemical.residues}
        if unknown := names.keys() - avail.keys():
            raise ValueError(f"unknown residue types: {sorted(unknown)}")
        types = [_refined_from_raw(avail[n]) for n in names]
        context = PoseBuildContext(
            db, PackedBlockTypes.from_restypes(db.chemical, types)
        )
    pbt, bm = context.packed_block_types, build_missing_context
    complete = build_missing_leaf_atoms or bm
    rows, coords, avail_m = prepare_residue_block_coordinates(
        blocks,
        pbt.active_block_types,
        complete_missing=complete,
        build_missing_context=bm,
    )
    chains = [[str(i) for i in range(len(p))] for p in blocks]
    rnums = [list(range(1, len(p) + 1)) for p in blocks]
    conns = [()] * len(blocks) if connections is None else connections
    pose = PoseStackBuilder.from_block_types_and_coords(
        pbt, rows, coords, chains, rnums, connections_per_pose=conns
    )
    if complete:
        pose = complete_missing_atoms(pose, avail_m, _leaf_flags(pbt), build_context=bm)
    return (pose, context) if return_context else pose


def _apply_polymer_breaks(cf, co):
    """Map the public connection mask to open polymer ends in a prepared input."""
    from tmol_core.io.polymer_gaps import filter_disconnected_bonds

    if (mask := cf.pop("res_not_connected", None)) is None:
        return
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != (*cf["res_types"].shape, 2):
        raise ValueError("res_not_connected must be a boolean [pose, residue, 2] array")
    cf["res_gap"] = mask
    cf["covalent_bonds"] = filter_disconnected_bonds(
        co, cf["res_types"], cf.get("covalent_bonds"), mask
    )


def _canonical_form_from_plan(plan, coords=None):
    keep = ("atom_b_factor", "atom_occupancy")
    fields = {
        _PLAN_ALIASES.get(k, k): v
        for k, v in plan.fields.items()
        if v is not None or k in keep
    }
    nums = fields["res_num"].astype(np.int32, copy=False)
    if nums is not fields["res_num"] and not np.array_equal(nums, fields["res_num"]):
        raise ValueError("residue numbers must fit in int32")
    rnames = np.asarray(plan.residue_names, object)
    fields["res_num"] = nums
    fields["res_name"] = np.broadcast_to(rnames, fields["res_types"].shape).copy()
    if coords is not None:
        fields["coords"] = coords
    xp = _jnp if coords is not None else np
    fields["atom_is_present"] = xp.isfinite(fields["coords"]).all(-1)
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

    co, a37 = canonical_ordering or default_canonical_ordering(), atom37_coords
    if a37 is not None:
        validate_atom37_shape(a37)
        if a37.dtype != np.float32:
            raise TypeError("atom37_coords must have dtype float32")
        a37 = _jnp.asarray(a37)
    kw = _pick(locals(), f"{_BIOTITE_KEYS} filter_missing_mainchain cut_partners")
    plan = prepare_canonical_atom_array(
        atoms,
        co,
        prepare_input=prepare_input or a37 is not None,
        atom37_n_poses=None if a37 is None else a37.shape[0],
        **kw,
    )
    coords = None if a37 is None else canonical_atom37_coords(plan, co, a37)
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
    cf = canonical_form_from_biotite(
        atoms, canonical_ordering=co, **_pick(locals(), _BIOTITE_KEYS)
    )
    cf["canonical_ordering"] = co
    pbt = packed_block_types or default_packed_block_types()
    return pose_stack_from_canonical_form(cf, pbt, **kwargs)


def canonical_form_from_pdb(
    pdb_text_or_path,
    canonical_ordering=None,
    *,
    missing_density_distance_threshold=2.4,
    unknown_residues="drop",
):
    opts = _pick(locals(), f"canonical_ordering {_BIOTITE_KEYS}")
    return canonical_form_from_biotite(
        parse_pdb(pdb_text_or_path)["_atom_array"], **opts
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
    opts = _pick(locals(), f"canonical_ordering packed_block_types {_BIOTITE_KEYS}")
    return pose_stack_from_biotite(
        parse_pdb(pdb_input)["_atom_array"], **opts, **kwargs
    )


def _build_context_pose(cf, context, fragment_mapping, backprop, hydrogens, options):
    """Build the compact pose and restore fragment bonds before checking missing atoms."""
    from . import pose_stack_construction as _psc

    pose, extra = _psc.pose_stack_from_canonical_form(
        cf,
        context.packed_block_types,
        packer_atoms=_psc.input_packer_atoms(context),
        ligand_hydrogens=hydrogens,
        **_CTX_POSE_OPTS,
        **options,
    )
    missing, backprop = extra["block_has_missing_atoms"], bool(backprop)
    if fragment_mapping is not None:
        from tmol_core.ligand.fragment_imposition import (
            apply_fragment_connections_to_pose,
        )

        replay = pose._canonical_replay
        pose = apply_fragment_connections_to_pose(pose, fragment_mapping)
        object.__setattr__(pose, "_canonical_replay", replay)
    if backprop and bool(np.asarray(missing).any()):
        raise ValueError(format_missing_heavy_atoms_for_pose(pose, missing))
    return pose, extra, backprop


def _new_context(p):
    db = p.parameter_database
    co = p.canonical_ordering or CanonicalOrdering.from_chemdb(db.chemical)
    pbt = PackedBlockTypes.default(db.chemical)
    return PoseBuildContext(
        parameter_database=db,
        packed_block_types=pbt,
        restype_set=pbt.restype_set,
        canonical_ordering=co,
        fragment_definitions=p.fragment_definitions,
        cut_covalent_partners=p.cut_covalent_partners,
    )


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
        prep = _sc.prepare_structure_context(
            biotite_structure,
            parameter_database=param_db,
            default_database=ParameterDatabase.get_default,
            ligand_preparer=ligand_preparer,
            **_pick(locals(), _LIGAND_KEYS),
        )
        if not prep.use_default_context:
            return _new_context(prep)
        return _CONTEXTS.get_or_create(
            prep.parameter_database, (device,), lambda: _new_context(prep)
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
    from . import pose_stack_construction as _psc

    ns = locals()
    ctx_pbt = context.packed_block_types if context is not None else None
    device = get_runtime("jax").same_device(
        ("device", device), ("context", ctx_pbt), ("atom37_coords", atom37_coords)
    )
    with jax.default_device(device):
        p_kw = _pick(ns, _LIGAND_KEYS)
        p_kw.update(device=device, param_db=param_db, atom37_coords=atom37_coords)
        p_kw["find_metal_coordination"] = find_additional_metal_coordination
        structure, context = _sc.prepare_pose_input(
            biotite_structure,
            context,
            build_context=build_context_from_atom_array,
            default_database=ParameterDatabase.get_default,
            **p_kw,
        )
        if atom37_coords is not None:
            from .atom37 import pose_stack_from_atom37_and_topology

            a37 = _pick(ns, _ATOM37_KEYS)
            if a37["backprop_compatible_rebuild"] is None:
                a37["backprop_compatible_rebuild"] = True
            return pose_stack_from_atom37_and_topology(
                atom37_coords, biotite_structure, context, **a37, **kwargs
            )
        frag_map, defs = None, context.fragment_definitions
        if defs:
            from tmol_core.ligand._fragmentation import _expand_fragmented_ligands

            structure, frag_map = _expand_fragmented_ligands(structure, defs)
        co = context.canonical_ordering
        cf = canonical_form_from_biotite(
            structure,
            canonical_ordering=co,
            prepare_input=True,
            cut_partners=context.cut_covalent_partners,
            **_pick(ns, _BIOTITE_KEYS),
        )
        cf.update(
            canonical_ordering=co,
            find_additional_metal_coordination=find_additional_metal_coordination,
            **{k: kwargs.pop(k) for k in _CANONICAL_OPTIONS & kwargs.keys()},
        )
        _apply_polymer_breaks(cf, co)
        ret_missing = kwargs.pop("return_block_has_missing_atoms", False)
        pose, extra, use_backprop = _build_context_pose(
            cf, context, frag_map, backprop_compatible_rebuild, ligand_hydrogens, kwargs
        )
        if use_backprop and optimize_hydrogens:
            h_kw = dict(seed=packer_seed, minimize=optH_minimize, flip_NHQ=True)
            sf = context._opth_score_function
            pose, new_for_old = _psc.optimize_hydrogens(
                pose, sf, context=context, **h_kw
            )
            remap_atom_mapping(extra, new_for_old)
        else:
            miss = extra["block_has_missing_atoms"]
            c_kw = _pick(ns, "optimize_hydrogens optH_minimize")
            pose = _psc.complete_input(pose, miss, context, seed=packer_seed, **c_kw)
        r_kw = dict(
            context=context if return_context else None, return_missing=ret_missing
        )
        return _sc.pose_build_result(pose, extra, **r_kw)


def pose_stack_from_file(
    source,
    file_format=None,
    *,
    model=1,
    assembly_id=None,
    residue_start=None,
    residue_end=None,
    device=None,
    **kwargs,
):
    """Read molecular files with the common reader and build a JAX pose."""
    from tmol_core.io import structure_io as _structure_io

    opts = _pick(
        locals(), "file_format model assembly_id residue_start residue_end device"
    )
    return _structure_io.pose_stack_from_file(source, _backend="jax", **opts, **kwargs)


def atom_array_from_pose_stack(
    pose_stack,
    canonical_ordering=None,
    merge_fragments=True,
    include_virtual_atoms=False,
    *,
    co=None,
):
    """Export atoms, declared bonds, metadata and original ligand/metal identities."""
    from tmol_core.io import structure_export as _export

    ord_ = canonical_ordering if co is None else co
    kw = _pick(locals(), "merge_fragments include_virtual_atoms")
    return _export.atom_array_from_pose_stack(pose_stack, canonical_ordering=ord_, **kw)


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

    opts = _pick(locals(), "context param_db termini return_context device")
    return _extended.extended_pose_stack_from_sequences(seqs, backend="jax", **opts)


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
    from tmol_core.io.metal_detection import plan_metal_redetection
    from .pose_stack_construction import pose_stack_from_canonical_form

    keys = "protonated_donors tolerance only_donor_blocks drop_existing"
    plan = plan_metal_redetection(
        pose_stack, canonical_ordering, **_pick(locals(), keys)
    )
    if plan is None:
        return pose_stack
    co, sites, rows, cf_coords = plan
    aa = atom_array_from_pose_stack(pose_stack, canonical_ordering=co)
    cf = canonical_form_from_biotite(aa, canonical_ordering=co)
    cf.update(
        canonical_ordering=co,
        coords=cf_coords,
        metal_sites=np.asarray(sites, np.int64),
        metal_coordination=np.asarray(rows, np.int64).reshape(-1, 5),
        find_additional_metal_coordination=False,
    )
    rebuilt = pose_stack_from_canonical_form(cf, pose_stack.packed_block_types)
    if (dt := pose_stack.coords.dtype) != rebuilt.coords.dtype:
        rebuilt = rebuilt.replace(coords=_jnp.asarray(rebuilt.coords, dtype=dt))
    return rebuilt


__getattr__, __dir__ = _lazy_exports(globals(), _SHARED)
