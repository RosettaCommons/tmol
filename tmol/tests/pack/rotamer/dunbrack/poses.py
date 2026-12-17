"""Private chemical types for sampler and fingerprint tests."""

import attr
import torch

import tmol
from tmol.database.chemical import ChiSamples
from tmol import PackedBlockTypes, PoseStackBuilder
from tests.scientific.score import fresh_pose
from tests.scientific.score.dunbrack import ubiquitin


def fresh_sampler_pose(pose):
    return fresh_pose(pose, ("dun_sampler_", "_dun_sampler_"))


def sampler_ubiquitin(ubq_pdb, device):
    return fresh_sampler_pose(ubiquitin(tmol, ubq_pdb, device))


def own_chi_pose(ubq_pdb, device, expanded=False, n_poses=1, gapped=False):
    pose = sampler_ubiquitin(ubq_pdb, device)
    old = pose.packed_block_types
    samples = (ChiSamples("chi1", (-60.0, 60.0, 180.0), (), False),)
    if expanded:
        samples = (
            attr.evolve(samples[0], expansions=(20.0,)),
            ChiSamples("chi2", (-45.0, 45.0), (10.0,), False),
        )
    if gapped:
        samples = (ChiSamples("chi2", (-45.0, 45.0), (), False),)
    # Preserve valid ILE topology/coordinates, but explicitly supply its chi
    # without a library. Rebuild private types before constructing the task.
    types = [
        (
            attr.evolve(
                bt, base_name="XIL", dunbrack_reference=None, chi_samples=samples
            )
            if bt.base_name == "ILE"
            else bt
        )
        for bt in old.active_block_types
    ]
    pbt = PackedBlockTypes.from_restype_list(
        old.chem_db, old.restype_set, types, device=device
    )
    pose = attr.evolve(pose, packed_block_types=pbt)
    if n_poses > 1:
        pose = PoseStackBuilder.from_poses([pose] * n_poses, device=device)
    return pose, samples


def target_types(pose):
    return torch.tensor(
        [
            i
            for i, bt in enumerate(pose.packed_block_types.active_block_types)
            if bt.base_name == "XIL"
        ],
        device=pose.device,
    )
