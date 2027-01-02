"""Shared sampler selection for molecular input completion."""


def prepare_input_completion_task(
    pose,
    missing,
    *,
    opth,
    has_missing_atoms,
    dunbrack=None,
    nucleic_acid=None,
):
    """Assign disjoint missing-heavy-atom and complete OptH packing positions.

    Pass `missing=None` to prepare OptH for a complete pose.
    Use the original residue types for sampler lookups. The real-block mask
    excludes any padded indices clamped to zero for the lookup.
    """
    from tmol_core.runtime import backend_for_pose
    from .samplers import FixedAAChiSampler
    from .task import PackerTask

    task = PackerTask(pose)
    task.restrict_to_repacking()
    real = task.is_real_block
    if has_missing_atoms:
        task.add_conformer_sampler_by_block_mask(dunbrack, missing)
        task.add_conformer_sampler_by_block_mask(FixedAAChiSampler(), missing)

    indices = backend_for_pose(pose).clip_min(task.per_block_orig_block_type, 0)

    def supported(sampler):
        return real & sampler.defines_rotamers_for_block_types(task.pbt, indices)

    if has_missing_atoms and nucleic_acid is not None:
        missing_na = missing & supported(nucleic_acid)
        if missing_na.any():
            task.add_conformer_sampler_by_block_mask(nucleic_acid, missing_na)
    complete = real if missing is None else ~missing
    if opth is None:
        task.disable_packing_by_block_mask(complete)
    else:
        opth_blocks = complete & supported(opth)
        task.add_conformer_sampler_by_block_mask(opth, opth_blocks)
        task.disable_packing_by_block_mask(complete & real & ~opth_blocks)
    return task


OPTH_INVARIANT_TERMS = (
    "disulfide",
    "omega",
    "rama",
    "ref",
    "na_torsion",
    "na_torsion_well",
)


def opth_score_function_from(beta2016_fn, score_type_enum, *args, **kwargs):
    """Build beta2016 with terms invariant under OptH sampling zeroed out."""
    score = beta2016_fn(*args, **kwargs)
    for name in OPTH_INVARIANT_TERMS:
        score.set_weight(score_type_enum[name], 0)
    return score


def packer_atom_mask(residue, samplers, prepare_kinematics):
    """Atoms placed by any of the input packing samplers."""
    import numpy as np
    from .sidechain import sidechain_region

    placed = np.zeros(residue.n_atoms, dtype=bool)
    for sampler in samplers:
        if sampler is not None and sampler.defines_rotamers_for_residue_type(residue):
            prepare_kinematics(residue)
            roots = [
                residue.atom_to_idx[a]
                for a in sampler.first_sc_atoms_for_residue_type(residue)
            ]
            placed |= sidechain_region(residue, roots)[1].astype(bool)
    return placed


def packer_atom_table(pbt, type_indices, packer_atoms):
    """Build the mask once per distinct residue type before device indexing."""
    import numpy as np

    table = np.zeros((pbt.n_types, pbt.max_n_atoms), dtype=bool)
    for index in type_indices:
        bt = pbt.active_block_types[index]
        table[index, : bt.n_atoms] = packer_atoms(bt)
    return table
