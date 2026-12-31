import pytest
import torch

from tests.native import ROOT, load_pybind, requires_cxx
from tmol._load_ext import _load_bridge


@pytest.fixture(scope="module")
def dispatch_ext(tmp_path_factory):
    return load_pybind(
        tmp_path_factory.mktemp("large_dispatch"),
        "_dispatch",
        ROOT / "tests/native/dispatch.cpp",
    )


@requires_cxx
@pytest.mark.parametrize("dimension", [69121, 200000, 1000000, 2**31])
def test_wide_triangle_round_trip(dispatch_ext, dimension):
    n = dimension
    total = n * (n - 1) // 2
    indices = {0, 2**31 - 2, 2**31 - 1, 2**31, total - 1}
    for i in (1, n // 2, n - 2):
        start = i * (2 * n - i - 1) // 2
        indices.update([start - 1, start])
    for k in indices:
        i, j = dispatch_ext.test_upper_triangle_indices(k, n)
        assert 0 <= i < j < n
        assert i * (2 * n - i - 1) // 2 + j - i - 1 == k


@requires_cxx
def test_wide_window_limits(dispatch_ext):
    window = dispatch_ext.test_rotamer_pair_window
    total = 2388821760
    assert window(1, 69120, total - 10, -1) == (total, total - 10, 10)
    assert window(1, 69120, 10, 2**31 - 1) == (total, 10, 2**31 - 1)
    with pytest.raises(OverflowError, match="signed 32-bit"):
        window(1, 69120, 0, -1)
    with pytest.raises(OverflowError, match="signed 64-bit"):
        window(5, 2**31 - 1, 0, 1)
    with pytest.raises(IndexError, match="window is invalid"):
        window(1, 69120, -(2**63), -1)


@pytest.mark.parametrize("n_poses,n_blocks", [(1, 69120), (3, 46341)])
def test_large_rotamer_dispatch_page(torch_device, n_poses, n_blocks):
    # One point rotamer per block. Query tiny windows only, with coincident
    # points so that every requested pair must appear in canonical order.
    n = n_poses * n_blocks
    offsets = torch.arange(n, dtype=torch.int32, device=torch_device)
    block_offsets = offsets.reshape(n_poses, n_blocks)
    block_types = torch.zeros_like(block_offsets)
    counts = torch.ones_like(block_offsets)
    groups = torch.full_like(counts, -1)
    bridge = _load_bridge()
    rot_spheres, block_spheres = bridge.rotamer_spheres(
        torch.zeros((n, 3), device=torch_device),
        [
            offsets,
            block_types,
            block_types.flatten(),
            counts,
            block_offsets,
            offsets.new_ones(1),
        ],
    )
    per_pose = n_blocks * (n_blocks + 1) // 2
    total = n_poses * per_pose
    begin = total - 10
    expected = [(n_poses - 1, i, j) for i in range(n - 4, n) for j in range(i, n)]
    if n_poses > 1:
        # Cross a pose boundary above INT32_MAX, with a per-pose count that fits.
        begin = 2 * per_pose - 1
        block = 2 * n_blocks
        expected = [(1, block - 1, block - 1), (2, block, block), (2, block, block + 1)]

    def page(first, last, reach):
        return bridge.rotamer_dispatch_page(
            block_spheres,
            [block_types, counts, block_offsets, rot_spheres, groups],
            reach,
            first,
            last,
        )

    end = begin + len(expected)
    got = page(begin, end, 1.0)
    torch.testing.assert_close(got.T, offsets.new_tensor(expected))
    assert page(begin, end, 0.0).shape == (3, 0)
    assert page(total, total, 1.0).shape == (3, 0)
    with pytest.raises((RuntimeError, IndexError), match="window is invalid"):
        page(total, total + 1, 1.0)
    with pytest.raises((RuntimeError, OverflowError), match="signed 32-bit"):
        page(0, 2**31, 1.0)
