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
    PoseStackBuilder,
    ScoreFunction,
    beta2016_score_function,
    pose_stack_from_file,
)
from tmol.ops import calculate_block_pair_ddg, res_mask_to_coord_mask
from tmol.pack import SidechainSampler, create_dunbrack_sampler_from_database
from tmol.score import DunbrackEnergyTerm, HBondEnergyTerm
from tmol.utility import resolve_device

META = torch.device("meta")


def test_default_device_constructors_and_reporting(
    default_database, cpu_pose, meta_sfxn
):
    from tmol.score import _memoized_beta2016

    default_dev = resolve_device(None)
    _memoized_beta2016.cache_clear()
    sfxn = beta2016_score_function()
    assert sfxn._device == default_dev
    # The memoized prototype is keyed on resolved device, so None and explicit
    # hit the same cache entry while returning isolated clones.
    explicit = beta2016_score_function(device=default_dev)
    assert explicit is not sfxn
    assert explicit._device == sfxn._device
    assert torch.equal(explicit._weights, sfxn._weights)
    info = _memoized_beta2016.cache_info()
    assert info.misses == 1
    assert info.hits == 1
    assert HBondEnergyTerm(default_database).device == default_dev
    assert create_dunbrack_sampler_from_database(default_database).device == default_dev
    assert (
        SidechainSampler.from_database(default_database).samplers[0].device
        == default_dev
    )
    assert MoveMap(1, 2, 3, 4).move_mc.device == default_dev
    assert meta_sfxn.device == META
    assert MoveMap.from_pose_stack(cpu_pose).device == torch.device("cpu")


def test_dunbrack_block_type_data_without_device_follows_term(
    default_database, torch_device
):
    term = DunbrackEnergyTerm(default_database, device=torch_device)
    # Under a "meta" default device, falling back to the default device would
    # put the result on "meta" rather than on the term's device.
    with torch.device("meta"):
        packed = term.pack_data_keyed_on_block_type([1, 2], lambda bt: [bt, bt])
    assert packed.device == term.device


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
    # Every tensor in packing must follow the pose (including sparse tables and offsets).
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
    from tmol.io.details._canonical_details import _methyl_type_tables
    from tmol.io.details._missing_atoms import (
        _annotate_packed_block_types_atom_is_leaf_atom,
    )

    pbt = fresh_default_packed_block_types
    with torch.device("meta"):
        _annotate_packed_block_types_atom_is_leaf_atom(pbt)
        tables = _methyl_type_tables(pbt)
    assert pbt.is_leaf_atom.device == pbt.device
    assert pbt.conformer_atoms.device == pbt.device
    assert all(table.device == pbt.device for table in tables)


@pytest.fixture(scope="module")
def cpu_pose():
    return tmol.extended_pose_stack_from_sequences(
        "AGA", device=torch.device("cpu"), return_context=True
    )[0]


@pytest.fixture
def meta_sfxn():
    return ScoreFunction(ParameterDatabase.get_default(), device=META)


@pytest.mark.parametrize(
    ("match", "invoke"),
    [
        (
            "score function is on device 'meta'",
            lambda pose, meta_sfxn, _: meta_sfxn.render_whole_pose_scoring_module(pose),
        ),
        (
            "sfxn is on device 'meta'.*pose_stack",
            lambda pose, meta_sfxn, _: tmol.pack_rotamers(
                pose, meta_sfxn, tmol.PackerTask(pose, tmol.PackerPalette())
            ),
        ),
        (
            "score_function is on device 'meta'",
            lambda pose, meta_sfxn, _: tmol.mutate_residue(
                pose, 0, 1, "ALA", meta_sfxn
            ),
        ),
        (
            "coord_mask is on device 'meta'",
            lambda pose, _, cpu_sfxn: tmol.run_cart_min(
                pose,
                cpu_sfxn,
                coord_mask=torch.ones(
                    pose.coords.shape[:2], dtype=torch.bool, device=META
                ),
            ),
        ),
        (
            "move_map is on device 'meta'",
            lambda pose, _, cpu_sfxn: tmol.run_kin_min(
                pose,
                cpu_sfxn,
                tmol.FoldForest.reasonable_fold_forest(pose),
                tmol.MoveMap(
                    pose.n_poses,
                    pose.max_n_blocks,
                    pose.packed_block_types.max_n_torsions,
                    pose.max_n_block_atoms,
                    device=META,
                ),
            ),
        ),
        (
            "minimizer.move_map is on device 'meta'",
            lambda pose, _, cpu_sfxn: tmol.fast_relax(
                pose,
                cpu_sfxn,
                minimizer=tmol.CartesianRelaxMinimizer(
                    tmol.CartesianMoveMap(
                        coord_mask=torch.ones(
                            pose.coords.shape[:2], dtype=torch.bool, device=META
                        )
                    )
                ),
            ),
        ),
        (
            "mask is on device 'meta'",
            lambda pose, _, __: res_mask_to_coord_mask(
                pose,
                torch.zeros(
                    (pose.n_poses, pose.max_n_blocks), dtype=torch.bool, device=META
                ),
            ),
        ),
        (
            "mask is on device 'meta'",
            lambda pose, _, __: calculate_block_pair_ddg(
                pose,
                torch.zeros(
                    (pose.n_poses, pose.max_n_blocks), dtype=torch.bool, device=META
                ),
                minimize=False,
            ),
        ),
    ],
)
def test_device_mismatch_rejected(cpu_pose, meta_sfxn, match, invoke):
    cpu_sfxn = beta2016_score_function(device=torch.device("cpu"))
    with pytest.raises(ValueError, match=match):
        invoke(cpu_pose, meta_sfxn, cpu_sfxn)
