"""Unified residue mutation planning and execution over ``Backend``."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy

from tmol_core.chemical.restypes import _one2three
from tmol_core.runtime import backend_for_pose

if TYPE_CHECKING:
    from tmol_core.database.context import ParameterDatabase
    from tmol_core.pose.pose_stack import PoseStack


def sequence_mutations(
    active_types: Any, block_type_ind_row: Any, sequence: str, pose_index: int
) -> dict[int, str]:
    """Return only changed real blocks, preserving the public one-letter contract."""
    real_blocks = numpy.flatnonzero(numpy.asarray(block_type_ind_row) >= 0)
    if len(sequence) != len(real_blocks):
        raise ValueError(
            f"sequence has {len(sequence)} residues but pose {pose_index} has "
            f"{len(real_blocks)} real blocks"
        )
    name3_by_block: dict[int, str] = {}
    for block, letter in zip(real_blocks, sequence):
        new_name3 = _one2three(letter)
        if new_name3 is None:
            raise ValueError(f"{letter!r} is not a valid one-letter amino acid code")
        current_name3 = active_types[int(block_type_ind_row[block])].name3
        if new_name3 != current_name3:
            name3_by_block[int(block)] = new_name3
    return name3_by_block


def _validate_index(name: str, value: Any, upper: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, numpy.integer)):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    idx = int(value)
    if not (0 <= idx < upper):
        raise ValueError(f"{name} {idx} is out of bounds for size {upper}")
    return idx


def _validate_mutation_targets(
    shape: tuple[int, int],
    pose_index: int,
    blocks: Any,
    orig_block_type: Any = None,
) -> tuple[int, tuple[int, ...]]:
    n_poses, max_n_blocks = shape
    pose = _validate_index("pose_index", pose_index, n_poses)
    validated = tuple(_validate_index("block", b, max_n_blocks) for b in blocks)
    if orig_block_type is not None:
        for block in validated:
            if int(orig_block_type[pose, block]) < 0:
                raise ValueError(
                    f"pose {pose} block {block} is a padded block and cannot be mutated"
                )
    return pose, validated


def configure_mutation_task(
    task: Any,
    shape: tuple[int, int],
    pose_index: int,
    name3_by_block: dict[int, str],
    mask_to_device: Any,
) -> None:
    """Freeze other blocks/poses and restrict requested identities on an existing task."""
    pose, blocks = _validate_mutation_targets(
        shape,
        pose_index,
        name3_by_block,
        getattr(task, "per_block_orig_block_type", None),
    )
    target_mask = numpy.zeros(shape, dtype=bool)
    for block in blocks:
        target_mask[pose, block] = True
    task.disable_packing_by_block_mask(mask_to_device(~target_mask))
    for block, name3 in name3_by_block.items():
        single_mask = numpy.zeros_like(target_mask)
        single_mask[pose, int(block)] = True
        task.restrict_absent_name3s({name3}, mask_to_device(single_mask))


def run_mutation_plan(
    pose_stack: PoseStack,
    pose_index: int,
    name3_by_block: dict[int, str],
    *,
    shape: tuple[int, int],
    score_function: Any,
    param_db: Any,
    seed: int | None,
    default_score_function: Any,
    get_score_param_db: Any,
    make_task: Any,
    mask_to_device: Any,
    make_samplers: Any,
    pack_rotamers: Any,
) -> PoseStack:
    """Execute a residue-mutation packing plan on a frontend pose stack."""
    if score_function is None:
        score_function = default_score_function(param_db)
    if param_db is None:
        param_db = get_score_param_db(score_function)
    task = make_task(pose_stack)
    configure_mutation_task(task, shape, pose_index, name3_by_block, mask_to_device)
    for sampler in make_samplers(param_db):
        task.add_conformer_sampler(sampler)
    return pack_rotamers(pose_stack, score_function, task, seed=seed)


def _mutate_blocks(
    pose_stack: PoseStack,
    pose_index: int,
    name3_by_block: dict[int, str],
    score_function: Any | None,
    param_db: ParameterDatabase | None,
    seed: int | None,
) -> PoseStack:
    from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
    from tmol_core.pack.task import PackerPalette, PackerTask

    be = backend_for_pose(pose_stack)
    be.same_device(("pose_stack", pose_stack), ("score_function", score_function))
    shape = tuple(pose_stack.block_type_ind.shape)
    _validate_mutation_targets(
        shape, pose_index, name3_by_block, be.to_numpy(pose_stack.block_type_ind)
    )
    return run_mutation_plan(
        pose_stack,
        pose_index,
        name3_by_block,
        shape=shape,
        score_function=score_function,
        param_db=param_db,
        seed=seed,
        default_score_function=lambda db: be.beta2016_score_function(
            param_db=db, device=pose_stack.device
        ),
        get_score_param_db=lambda sfxn: getattr(
            sfxn, "param_db", getattr(sfxn, "_param_db", None)
        ),
        make_task=lambda pose: PackerTask(pose, PackerPalette()),
        mask_to_device=lambda mask: be.from_numpy(
            mask, device=pose_stack.device, dtype=be.dtype("bool")
        ),
        make_samplers=lambda db: (
            be.dunbrack_sampler(db, device=pose_stack.device),
            FixedAAChiSampler(),
            IncludeCurrentSampler(),
        ),
        pack_rotamers=lambda pose, sfxn, task, seed=None: be.pack_rotamers(
            pose, sfxn, task, seed=seed
        ),
    )


def mutate_residue(
    pose_stack: PoseStack,
    pose_index: int,
    block: int,
    new_identity: str,
    score_function: Any | None = None,
    *,
    seed: int | None = None,
    param_db: ParameterDatabase | None = None,
) -> PoseStack:
    """Return a pose stack with one residue changed by the packer.

    Pass a three-letter code such as ``"LEU"`` for ``new_identity``. Only
    ``block`` in ``pose_index`` is repacked. The default score is beta2016
    on the pose device. The sampler uses the score function's database
    unless you supply ``param_db``.
    """
    return _mutate_blocks(
        pose_stack, pose_index, {block: new_identity}, score_function, param_db, seed
    )


def mutate_to_sequence(
    pose_stack: PoseStack,
    pose_index: int,
    sequence: str,
    score_function: Any | None = None,
    *,
    seed: int | None = None,
    param_db: ParameterDatabase | None = None,
) -> PoseStack:
    """Repack the positions in one pose that differ from ``sequence``.

    Supply one amino acid letter per non-padding block in ``pose_index``,
    in block order. The packer changes all differing positions together.
    If the sequence already matches, this returns the input pose stack.
    """
    be = backend_for_pose(pose_stack)
    be.same_device(("pose_stack", pose_stack), ("score_function", score_function))
    pose = _validate_index(
        "pose_index", pose_index, int(pose_stack.block_type_ind.shape[0])
    )
    name3_by_block = sequence_mutations(
        pose_stack.packed_block_types.active_block_types,
        be.to_numpy(pose_stack.block_type_ind[pose]),
        sequence,
        pose,
    )
    if not name3_by_block:
        return pose_stack
    return _mutate_blocks(
        pose_stack, pose, name3_by_block, score_function, param_db, seed
    )
