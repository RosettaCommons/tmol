import pytest
import torch
from tmol._load_ext import _load_bridge


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "shape", [(1, 1), (1, 180), (3, 17), (4, 127), (5, 128), (2, 129), (2, 256)]
)
def test_cpu_compact_neighbors_preserve_chunk_and_pose_boundaries(dtype, shape):
    n_poses, n_blocks = shape
    atom = torch.arange(n_blocks)
    one_pose = torch.stack(
        (2 * (atom % 17), 2 * ((atom // 17) % 5), atom % 3), dim=-1
    ).to(dtype)
    coords = one_pose.expand(n_poses, -1, -1).contiguous()
    types = torch.zeros(shape, dtype=torch.int32)
    types.reshape(-1)[::13] = -1
    offsets = torch.arange(n_poses * n_blocks, dtype=torch.int32)
    block_ids = torch.arange(n_blocks, dtype=torch.int32).repeat(n_poses)
    pose_ids = torch.arange(n_poses, dtype=torch.int32).repeat_interleave(n_blocks)
    rotamer_types = torch.zeros(n_poses * n_blocks, dtype=torch.int32)
    atom_counts = torch.ones(1, dtype=torch.int32)
    left, right = torch.triu_indices(n_blocks, n_blocks)
    within_reach = (coords[:, left] - coords[:, right]).square().sum(-1) < 36
    valid = (types[:, left] >= 0) & (types[:, right] >= 0) & within_reach
    expected = torch.arange(valid.numel(), dtype=torch.int32)[valid.reshape(-1)]
    original_threads = torch.get_num_threads()
    try:
        for threads in (1, 4):
            torch.set_num_threads(threads)
            (neighbors,) = _load_bridge().build_compact_block_neighbors(
                coords.reshape(-1, 3),
                [
                    offsets,
                    types,
                    block_ids,
                    pose_ids,
                    rotamer_types,
                    atom_counts,
                    torch.empty((0, 0), dtype=torch.int32),
                ],
                6.0,
            )
            assert int(neighbors[0]) == expected.numel()
            torch.testing.assert_close(
                neighbors[1 : expected.numel() + 1], expected, rtol=0, atol=0
            )
    finally:
        torch.set_num_threads(original_threads)


def test_compact_neighbors_use_block_mapping_and_radii(torch_device):
    # Block centers are 0, 4, 9 and radii are 1. With reach 3, only (0, 1)
    # overlaps off the diagonal. The distance for (1, 2) is exactly the cutoff.
    def indices(values):
        return torch.tensor(values, dtype=torch.int32, device=torch_device)

    coords = torch.zeros((6, 3), device=torch_device)
    coords[:, 0] = coords.new_tensor([8, 10, -1, 1, 3, 5])
    (neighbors,) = _load_bridge().build_compact_block_neighbors(
        coords,
        [
            indices([0, 2, 4]),
            indices([[0, 0, 0]]),
            indices([2, 0, 1]),
            indices([0, 0, 0]),
            indices([0, 0, 0]),
            indices([2]),
            indices([[1, 1, 1]]),
        ],
        3.0,
    )
    count, *candidates = neighbors.cpu().tolist()
    assert sorted(candidates[:count]) == [0, 1, 3, 5]


def test_neighbor_ops_reject_missing_inputs():
    bridge = _load_bridge()
    coords = torch.empty((0, 3))
    with pytest.raises(RuntimeError, match="rotamer_spheres expects"):
        bridge.rotamer_spheres(coords, [])
    with pytest.raises(RuntimeError, match="rotamer_dispatch_page expects"):
        bridge.rotamer_dispatch_page(coords, [], 6.0, 0, 0)
    with pytest.raises(RuntimeError, match="ljlk_elec_weighted_rotamer_scores expects"):
        bridge.ljlk_elec_weighted_rotamer_scores(
            coords, [], 6.0, torch.ones(4), coords, coords
        )
    with pytest.raises(RuntimeError, match="hydrogen-bond base inputs"):
        bridge.hbond_base_indices(0, [])
