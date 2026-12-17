"""Tensor options default as in PyTorch (API004).

``device=None`` follows the device of a function's tensor inputs when it has
any, and otherwise PyTorch's default device.
"""

import subprocess
import sys

import attr
import numpy
import pytest
import torch

from tmol import (
    MoveMap,
    PackedBlockTypes,
    PoseStackBuilder,
    beta2016_score_function,
    pose_stack_from_file,
)
from tmol.pack import SidechainSampler, create_dunbrack_sampler_from_database
from tmol.pack import NaChiRotamerSampler
from tmol.score import DunbrackEnergyTerm, HBondEnergyTerm
from tmol.utility import resolve_device


def test_slot_map_respects_explicit_device_under_different_default(
    biotite_1ubq, torch_device
):
    from tmol.io import atom37_slot_map_for_ordering, build_context_from_atom_array

    ordering = build_context_from_atom_array(
        biotite_1ubq, device=torch_device
    ).canonical_ordering
    layout = ordering.restypes_ordered_atom_names
    expected = atom37_slot_map_for_ordering(ordering, layout, device=torch_device)
    with torch.device("meta"):
        actual = atom37_slot_map_for_ordering(ordering, layout, device=torch_device)
    torch.testing.assert_close(actual, expected)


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


def test_pose_stack_from_file_without_device_uses_default_device(ubq_pdb):
    pose_stack = pose_stack_from_file(ubq_pdb, residue_end=4, optimize_hydrogens=False)
    assert pose_stack.device == resolve_device(None)
    assert pose_stack.coords.device == resolve_device(None)


def test_move_map_without_device_uses_default_device():
    move_map = MoveMap(1, 2, 3, 4)
    assert move_map.move_mc.device == resolve_device(None)


def test_from_poses_without_device_follows_input(ubq_pdb, torch_device):
    pose_stack = pose_stack_from_file(
        ubq_pdb, residue_end=4, optimize_hydrogens=False, device=torch_device
    )
    combined = PoseStackBuilder.from_poses([pose_stack, pose_stack])
    assert combined.device == pose_stack.device
    assert combined.coords.device == pose_stack.coords.device


def test_from_poses_follows_input_under_different_default(ubq_pdb, torch_device):
    pose_stack = pose_stack_from_file(
        ubq_pdb, residue_end=4, optimize_hydrogens=False, device=torch_device
    )
    expected = PoseStackBuilder.from_poses([pose_stack, pose_stack])
    # Host-side offsets must not follow an unrelated default device either.
    with torch.device("meta"):
        combined = PoseStackBuilder.from_poses([pose_stack, pose_stack])
    assert combined.device == pose_stack.device
    for name in (
        "coords",
        "block_coord_offset",
        "block_type_ind",
        "chain_id",
        "inter_residue_connections",
    ):
        torch.testing.assert_close(getattr(combined, name), getattr(expected, name))
    numpy.testing.assert_array_equal(
        combined.pdb_info.residue_labels, expected.pdb_info.residue_labels
    )


def test_tensor_input_device_wins_over_default_device():
    # A "meta" tensor input is distinguishable from the default device even on
    # CPU-only machines: device=None must follow the input, not the default.
    n_atoms = torch.tensor([2, 3], dtype=torch.int32, device="meta")
    real = PackedBlockTypes.determine_real_atoms(4, n_atoms)
    assert real.device == torch.device("meta")


def test_generated_constructors_infer_and_validate_device(
    ubq_pdb, default_database, torch_device
):
    from tmol import ConstraintSet

    pose_stack = pose_stack_from_file(
        ubq_pdb, residue_end=4, optimize_hydrogens=False, device=torch_device
    )
    objects = (
        pose_stack,
        pose_stack.packed_block_types,
        ConstraintSet.create_empty(1, device=torch_device),
        NaChiRotamerSampler.from_database(default_database, device=torch_device),
    )
    for original in objects:
        values = {
            field.alias: getattr(original, field.name)
            for field in attr.fields(type(original))
            if field.init and field.name != "device"
        }
        with torch.device("meta"):
            reconstructed = type(original)(**values)
        assert reconstructed.device == original.device == torch_device
        with pytest.raises(ValueError, match="device"):
            type(original)(**values, device=torch.device("meta"))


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
with torch.device(device):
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
    from tmol.ligand._rdkit_backend import _conformer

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
    from tmol.io.details._build_missing_leaf_atoms import (
        _annotate_packed_block_types_atom_is_leaf_atom,
    )
    from tmol.io.details._methyl_branch_construction import _methyl_type_tables

    pbt = fresh_default_packed_block_types
    with torch.device("meta"):
        _annotate_packed_block_types_atom_is_leaf_atom(pbt)
        tables = _methyl_type_tables(pbt)
    assert pbt.is_leaf_atom.device == pbt.device
    assert pbt.conformer_atoms.device == pbt.device
    assert all(table.device == pbt.device for table in tables)
