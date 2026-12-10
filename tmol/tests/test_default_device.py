"""Tensor options default as in PyTorch (API004).

``device=None`` follows the device of a function's tensor inputs when it has
any, and otherwise PyTorch's default device.
"""

import inspect

import attr
import numpy
import pytest
import torch

from tmol import (
    ConstraintSet,
    MoveMap,
    PackedBlockTypes,
    PoseStackBuilder,
    beta2016_score_function,
    pose_stack_from_file,
)
from tmol.chemical import ResidueTypeSet
from tmol.pack import (
    NaChiRotamerSampler,
    SidechainSampler,
    create_dunbrack_sampler_from_database,
)
from tmol.pack.rotamer._single_residue_kinforest import (
    _annotate_block_type_with_residue_kinforest_data,
    _rotamer_kinforest_from_data,
)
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


def test_tensor_input_device_wins_over_default_device():
    # A "meta" tensor input is distinguishable from the default device even on
    # CPU-only machines: device=None must follow the input, not the default.
    n_atoms = torch.tensor([2, 3], dtype=torch.int32, device="meta")
    real = PackedBlockTypes.determine_real_atoms(4, n_atoms)
    assert real.device == torch.device("meta")


# The two helpers below build CPU tensors only to turn them into numpy arrays.
# Under a non-CPU default device they used to put those tensors on that device,
# and .numpy() failed. "meta" stands in for a GPU default on CPU-only machines.


def test_generated_constructors_take_device_by_keyword_and_infer_it(
    ubq_pdb, default_database, torch_device
):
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
        device = inspect.signature(type(original)).parameters["device"]
        assert device.kind is inspect.Parameter.KEYWORD_ONLY
        assert device.default is None
        values = {
            field.name: getattr(original, field.name)
            for field in attr.fields(type(original))
            if field.init and field.name != "device"
        }
        # device=None follows the tensors, not the default device.
        with torch.device("meta"):
            rebuilt = type(original)(**values)
        assert rebuilt.device == original.device == torch_device


def test_single_residue_kinforest_under_other_default_device(default_database):
    restype = ResidueTypeSet.from_database(default_database.chemical).restype_map[
        "TYR"
    ][0]
    _annotate_block_type_with_residue_kinforest_data(restype)
    with torch.device("meta"):
        kintree = _rotamer_kinforest_from_data(
            restype.residue_kinforest_data,
            restype.n_atoms,
            [a.name for a in restype.atoms],
            restype.properties.polymer.mainchain_atoms,
            restype.ideal_coords[restype.at_to_icoor_ind],
        )
    assert isinstance(kintree.nodes, numpy.ndarray)
    assert numpy.isfinite(kintree.dofs_ideal).all()


def test_conformer_generation_under_other_default_device():
    pytest.importorskip("openbabel")
    from tmol.ligand._conformer_generation import _generate_conformer

    with torch.device("meta"):
        molecule = _generate_conformer("CC(=O)Oc1ccccc1C(=O)O")
    coords = numpy.array([atom.coords for atom in molecule.atoms])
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
