"""Tensor options default as in PyTorch (API004).

``device=None`` follows the device of a function's tensor inputs when it has
any, and otherwise PyTorch's default device.
"""

import subprocess
import sys

import numpy
import pytest
import torch

import tmol
from tmol import (
    MoveMap,
    ParameterDatabase,
    ScoreFunction,
    PoseStackBuilder,
    beta2016_score_function,
    pose_stack_from_file,
)
from tmol.pack import SidechainSampler, create_dunbrack_sampler_from_database
from tmol.score import DunbrackEnergyTerm, HBondEnergyTerm
from tmol.utility import resolve_device


def test_score_function_without_device_uses_default_device():
    sfxn = beta2016_score_function()
    assert sfxn._device == resolve_device(None)
    # The memoized score function is keyed on the resolved device, so None
    # and the explicit default device share one cache entry.
    assert sfxn is beta2016_score_function(device=resolve_device(None))


def test_energy_term_without_device_uses_default_device(default_database):
    term = HBondEnergyTerm(default_database)
    assert term.device == resolve_device(None)


def test_dunbrack_samplers_without_device_use_default_device(default_database):
    sampler = create_dunbrack_sampler_from_database(default_database)
    assert sampler.device == resolve_device(None)
    bundle = SidechainSampler.from_database(default_database)
    assert bundle.samplers[0].device == resolve_device(None)


def test_dunbrack_block_type_data_without_device_follows_term(
    default_database, torch_device
):
    term = DunbrackEnergyTerm(default_database, device=torch_device)
    # Under a "meta" default device, falling back to the default device would
    # put the result on "meta" rather than on the term's device.
    with torch.device("meta"):
        packed = term.pack_data_keyed_on_block_type([1, 2], lambda bt: [bt, bt])
    assert packed.device == term.device


def test_move_map_without_device_uses_default_device():
    move_map = MoveMap(1, 2, 3, 4)
    assert move_map.move_mc.device == resolve_device(None)


def test_default_device_build_score_and_gradient(ubq_pdb, torch_device):
    # A CUDA default must not move CPU-only parameter/index calculations to CUDA.
    # A new process also isolates the term resolvers' caches: bypassing only the
    # score-function cache can still reuse tables built with a CPU default.
    result = subprocess.run(
        [sys.executable, "-c", _DEFAULT_DEVICE_SCORE_SCRIPT, str(torch_device)],
        input=ubq_pdb,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stdout + result.stderr


_DEFAULT_DEVICE_SCORE_SCRIPT = """
import sys
import torch
from tmol import PoseStackBuilder, beta2016_score_function, pose_stack_from_file

device = torch.device(sys.argv[1])
# This child exits right after backward. Keep it on the calling thread so
# a CUDA autograd worker cannot race Python shutdown while releasing tensors.
with torch.device(device), torch.autograd.set_multithreading_enabled(False):
    score_function = beta2016_score_function()
    pose_stack = pose_stack_from_file(
        sys.stdin.read(), residue_end=4, optimize_hydrogens=False
    )
    assert score_function.device == device
    assert pose_stack.device == device
    combined = PoseStackBuilder.from_poses([pose_stack, pose_stack])
    assert combined.device == device
    torch.testing.assert_close(combined.coords[0], pose_stack.coords[0])
    torch.testing.assert_close(combined.coords[1], pose_stack.coords[0])
    scorer = score_function.render_whole_pose_scoring_module(pose_stack)
    coords = pose_stack.coords.detach().clone().requires_grad_(True)
    scores = scorer(coords)
    assert torch.isfinite(scores).all()
    scores.sum().backward()
    assert torch.isfinite(coords.grad).all()
"""


def test_conformer_generation_under_other_default_device():
    pytest.importorskip("rdkit")
    from tmol_core.ligand._rdkit_backend import _conformer

    with torch.device("meta"):
        molecule = _conformer("CC(=O)Oc1ccccc1C(=O)O", seed=None)
    coords = molecule.GetConformer().GetPositions()
    assert numpy.isfinite(coords).all()


def test_packing_a_cpu_pose_under_other_default_device(ubq_pdb):
    # Every tensor in packing must follow the pose. Before, sparse energy
    # tables (torch.sparse_coo_tensor takes the default device unless told
    # otherwise) and a few offsets went to the default device instead.
    from tmol import PackerPalette, PackerTask, pack_rotamers

    cpu = torch.device("cpu")
    pose = pose_stack_from_file(
        ubq_pdb, residue_end=6, optimize_hydrogens=False, device=cpu
    )
    sfxn = beta2016_score_function(device=cpu)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    with torch.device("meta"):
        packed = pack_rotamers(pose, sfxn, task, seed=1)
        combined = PoseStackBuilder.from_poses([packed, packed])
    assert packed.coords.device == cpu
    assert combined.coords.device == cpu


def test_leaf_atom_annotations_follow_pbt_under_other_default_device(
    fresh_default_packed_block_types,
):
    from tmol.io.details._missing_atoms import (
        _annotate_packed_block_types_atom_is_leaf_atom,
    )
    from tmol.io.details._canonical_details import _methyl_type_tables

    pbt = fresh_default_packed_block_types
    with torch.device("meta"):
        _annotate_packed_block_types_atom_is_leaf_atom(pbt)
        tables = _methyl_type_tables(pbt)
    assert pbt.is_leaf_atom.device == pbt.device
    assert pbt.conformer_atoms.device == pbt.device
    assert all(table.device == pbt.device for table in tables)


META = torch.device("meta")


@pytest.fixture(scope="module")
def cpu_pose():
    return tmol.extended_pose_stack_from_sequences(
        "AGA", device=torch.device("cpu"), return_context=True
    )[0]


@pytest.fixture
def meta_sfxn():
    return ScoreFunction(ParameterDatabase.get_default(), device=META)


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
    sfxn = tmol.beta2016_score_function(device=torch.device("cpu"))
    coord_mask = torch.ones(cpu_pose.coords.shape[:2], dtype=torch.bool, device=META)
    with pytest.raises(ValueError, match="coord_mask is on device 'meta'"):
        tmol.run_cart_min(cpu_pose, sfxn, coord_mask=coord_mask)


def test_kinematic_minimization_rejects_move_map_on_other_device(cpu_pose):
    sfxn = tmol.beta2016_score_function(device=torch.device("cpu"))
    move_map = tmol.MoveMap(
        cpu_pose.n_poses,
        cpu_pose.max_n_blocks,
        cpu_pose.packed_block_types.max_n_torsions,
        cpu_pose.max_n_block_atoms,
        device=META,
    )
    fold_forest = tmol.FoldForest.reasonable_fold_forest(cpu_pose)
    with pytest.raises(ValueError, match="move_map is on device 'meta'"):
        tmol.run_kin_min(cpu_pose, sfxn, fold_forest, move_map)


def test_fast_relax_rejects_move_map_on_other_device(cpu_pose):
    sfxn = tmol.beta2016_score_function(device=torch.device("cpu"))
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

    meta_mask = torch.zeros(
        (cpu_pose.n_poses, cpu_pose.max_n_blocks), dtype=torch.bool, device=META
    )
    with pytest.raises(ValueError, match="mask is on device 'meta'"):
        res_mask_to_coord_mask(cpu_pose, meta_mask)
    with pytest.raises(ValueError, match="mask is on device 'meta'"):
        calculate_block_pair_ddg(cpu_pose, meta_mask, minimize=False)


def test_score_function_and_move_map_report_their_device(cpu_pose, meta_sfxn):
    assert meta_sfxn.device == META
    assert tmol.MoveMap.from_pose_stack(cpu_pose).device == torch.device("cpu")
