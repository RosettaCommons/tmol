"""Public entry points reject inputs on different devices before doing work.

There is no second real device on a CPU-only machine, so each test puts one
input on PyTorch's ``meta`` device, which holds shapes but no data. A function
that checked devices late would fail differently (or not at all).
"""

import pytest
import torch

import tmol
from tmol.database import ParameterDatabase
from tmol.score._score_function import ScoreFunction

META = torch.device("meta")


@pytest.fixture(scope="module")
def cpu_pose_and_context():
    return tmol.extended_pose_stack_from_sequences(
        "AGA", device=torch.device("cpu"), return_context=True
    )


@pytest.fixture
def cpu_pose(cpu_pose_and_context):
    return cpu_pose_and_context[0]


@pytest.fixture
def meta_sfxn():
    return ScoreFunction(ParameterDatabase.get_default(), META)


def _block_mask(pose, device):
    return torch.zeros(
        (pose.n_poses, pose.max_n_blocks), dtype=torch.bool, device=device
    )


def test_sequence_builder_rejects_context_on_other_device(cpu_pose_and_context):
    _, context = cpu_pose_and_context
    with pytest.raises(
        ValueError, match="context is on device 'cpu' but device is on device 'meta'"
    ):
        tmol.extended_pose_stack_from_sequences("AGA", device=META, context=context)


def test_atom37_builder_rejects_coordinates_on_other_device(cpu_pose_and_context):
    from tmol.io import pose_stack_from_atom37

    _, context = cpu_pose_and_context
    coords = torch.zeros((1, 3, 37, 3), device=META)
    res_types = torch.zeros((1, 3), dtype=torch.int32)
    chain_id = torch.zeros((1, 3), dtype=torch.int32)
    with pytest.raises(ValueError, match="res_types is on device 'cpu'.*atom37_coords"):
        pose_stack_from_atom37(coords, res_types, chain_id, context)


def test_rendering_rejects_score_function_on_other_device(cpu_pose, meta_sfxn):
    with pytest.raises(ValueError, match="score function is on device 'meta'"):
        meta_sfxn.render_whole_pose_scoring_module(cpu_pose)


def test_pack_rotamers_rejects_score_function_on_other_device(cpu_pose, meta_sfxn):
    task = tmol.PackerTask(cpu_pose, tmol.PackerPalette())
    with pytest.raises(ValueError, match="sfxn is on device 'meta'.*pose_stack"):
        tmol.pack_rotamers(cpu_pose, meta_sfxn, task)


def test_mutate_rejects_score_function_on_other_device(cpu_pose, meta_sfxn):
    with pytest.raises(ValueError, match="score_function is on device 'meta'"):
        tmol.mutate_residue(cpu_pose, 0, 1, "ALA", meta_sfxn)


def test_cartesian_minimization_rejects_mask_on_other_device(cpu_pose):
    sfxn = tmol.beta2016_score_function(torch.device("cpu"))
    coord_mask = torch.ones(cpu_pose.coords.shape[:2], dtype=torch.bool, device=META)
    with pytest.raises(ValueError, match="coord_mask is on device 'meta'"):
        tmol.run_cart_min(cpu_pose, sfxn, coord_mask=coord_mask)


def test_kinematic_minimization_rejects_move_map_on_other_device(cpu_pose):
    sfxn = tmol.beta2016_score_function(torch.device("cpu"))
    move_map = tmol.MoveMap(
        cpu_pose.n_poses,
        cpu_pose.max_n_blocks,
        cpu_pose.packed_block_types.max_n_torsions,
        cpu_pose.max_n_block_atoms,
        META,
    )
    fold_forest = tmol.FoldForest.reasonable_fold_forest(cpu_pose)
    with pytest.raises(ValueError, match="move_map is on device 'meta'"):
        tmol.run_kin_min(cpu_pose, sfxn, fold_forest, move_map)


def test_fast_relax_rejects_move_map_on_other_device(cpu_pose):
    sfxn = tmol.beta2016_score_function(torch.device("cpu"))
    minimizer = tmol.CartesianRelaxMinimizer(
        tmol.CartesianMoveMap(
            coord_mask=torch.ones(
                cpu_pose.coords.shape[:2], dtype=torch.bool, device=META
            )
        )
    )
    with pytest.raises(ValueError, match="minimizer.move_map is on device 'meta'"):
        tmol.fast_relax(cpu_pose, sfxn, minimizer=minimizer)


def test_block_masks_must_be_on_the_pose_device(cpu_pose):
    from tmol.ops import calculate_block_pair_ddg, res_mask_to_coord_mask

    meta_mask = _block_mask(cpu_pose, META)
    with pytest.raises(ValueError, match="mask is on device 'meta'"):
        res_mask_to_coord_mask(cpu_pose, meta_mask)
    with pytest.raises(ValueError, match="mask is on device 'meta'"):
        calculate_block_pair_ddg(cpu_pose, meta_mask, minimize=False)


def test_packer_task_rejects_mask_on_other_device(cpu_pose):
    task = tmol.PackerTask(cpu_pose, tmol.PackerPalette())
    with pytest.raises(ValueError, match="block_mask is on device 'meta'"):
        task.restrict_to_repacking(_block_mask(cpu_pose, META))
    with pytest.raises(ValueError, match="block_type_mask is on device 'meta'"):
        task.disable_packing_by_block_mask(_block_mask(cpu_pose, META))


def test_constraint_set_rejects_indices_on_other_device():
    constraint_set = tmol.ConstraintSet.create_empty(torch.device("cpu"), n_poses=1)
    atom_indices = torch.zeros((1, 2, 3), dtype=torch.int32, device=META)
    with pytest.raises(ValueError, match="atom_indices is on device 'meta'"):
        constraint_set.add_constraints(lambda *args: None, atom_indices)


def test_generated_constructors_reject_device_other_than_their_tensors(cpu_pose):
    import attr

    from tmol.pack import NaChiRotamerSampler

    sampler = NaChiRotamerSampler.from_database(
        ParameterDatabase.get_default(), torch.device("cpu")
    )
    objects = (
        cpu_pose,
        cpu_pose.packed_block_types,
        tmol.ConstraintSet.create_empty(torch.device("cpu"), n_poses=1),
        sampler,
    )
    for original in objects:
        values = {
            field.name: getattr(original, field.name)
            for field in attr.fields(type(original))
            if field.init and field.name != "device"
        }
        with pytest.raises(ValueError, match="on device 'cpu' but device is on"):
            type(original)(**values, device=META)


def test_score_function_and_move_map_report_their_device(cpu_pose, meta_sfxn):
    assert meta_sfxn.device == META
    assert tmol.MoveMap.from_pose_stack(cpu_pose).device == torch.device("cpu")


def test_sequence_builder_defaults_to_the_context_device(cpu_pose_and_context):
    _, context = cpu_pose_and_context
    pose = tmol.extended_pose_stack_from_sequences("AGA", context=context)
    assert pose.device == context.packed_block_types.device


def test_atom_array_builder_rejects_context_on_other_device(cpu_pose):
    from tmol.io import build_context_from_atom_array

    atom_array = tmol.atom_array_from_pose_stack(cpu_pose)
    context = build_context_from_atom_array(atom_array, torch.device("cpu"))
    with pytest.raises(
        ValueError, match="context is on device 'cpu' but device is on device 'meta'"
    ):
        tmol.pose_stack_from_atom_array(atom_array, META, context=context)


def test_packed_block_types_infers_device_from_atom_counts():
    from tmol.pose._packed_block_types import PackedBlockTypes

    n_atoms = torch.tensor([2, 3], dtype=torch.int32, device=META)
    assert PackedBlockTypes.determine_real_atoms(3, n_atoms, None).device == META
    with pytest.raises(ValueError, match="n_atoms is on device 'meta'"):
        PackedBlockTypes.determine_real_atoms(3, n_atoms, torch.device("cpu"))
