import pytest
import torch


@pytest.fixture
def ext():
    from tmol._load_ext import _load_module

    return _load_module(
        __name__,
        __file__,
        ["test_cpu.cpp", "test.pybind.cpp", "test_cuda.cu"],
        "tmol.tests.score.common.device_operations._ext",
    )


@pytest.mark.parametrize(
    "operation,shape,fill",
    [
        ("forall", (6,), 5),
        ("forall", (1000,), 0),
        ("forall_independent", (1000,), 0),
        ("forall_independent", (100_000,), 0),
        ("forall_grouped", (8, 17), 0),
        ("foreach_workgroup", (5,), 10),
        ("foreach_workgroup", (500,), 0),
        ("foreach_independent_workgroup", (1000,), 0),
        ("foreach_pose_workgroup", (8, 17), 0),
    ],
    ids=[
        "forall",
        "forall_large",
        "forall_independent",
        "forall_independent_large",
        "forall_grouped",
        "foreach_workgroup",
        "foreach_workgroup_large",
        "foreach_independent_workgroup",
        "foreach_pose_workgroup",
    ],
)
def test_index_dispatch(ext, torch_device, operation, shape, fill):
    # The larger inputs cross thread-block boundaries.
    src = torch.full(shape, fill, dtype=torch.int32, device=torch_device)
    result = getattr(ext, "test_" + operation)(src)
    expected = torch.arange(src.numel(), dtype=torch.int32).reshape(shape) + fill
    assert torch.equal(result.cpu(), expected)


@pytest.mark.parametrize("shape", [(2, 3, 4), (5, 6, 40)], ids=["small", "large"])
def test_foreach_combination_triple(ext, torch_device, shape):
    src = torch.zeros(shape, dtype=torch.int32, device=torch_device)
    result = ext.test_foreach_combination_triple(src)
    assert torch.equal(result.cpu(), torch.ones(shape, dtype=torch.int32))


@pytest.mark.parametrize("inclusive", [True, False], ids=["inclusive", "exclusive"])
@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
@pytest.mark.parametrize(
    "with_total", [False, True], ids=["scan", "scan_and_return_total"]
)
def test_prefix_sum(ext, torch_device, inclusive, large, with_total):
    op = "scan_and_return_total" if with_total else "scan"
    scan = getattr(ext, "test_" + op + ("_inclusive" if inclusive else "_exclusive"))
    if large:
        src = torch.ones(1000, dtype=torch.int32, device=torch_device)
        expected = torch.arange(1000, dtype=torch.int32) + int(inclusive)
    else:
        n = 4 if with_total else 5
        src = torch.arange(1, n + 1, dtype=torch.int32, device=torch_device)
        sums = [1, 3, 6, 10, 15] if inclusive else [0, 1, 3, 6, 10]
        expected = torch.tensor(sums[:n], dtype=torch.int32)
    result = scan(src)
    if with_total:
        result, total = result
        assert total == (1000 if large else 10)
    assert torch.equal(result.cpu(), expected)


@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
def test_reduce(ext, torch_device, large):
    values = [1] * 1000 if large else [3, 7, 2, 1, 5]
    src = torch.tensor(values, dtype=torch.int32, device=torch_device)
    assert ext.test_reduce(src) == (1000 if large else 18)


def _reference_rot_neighbor_indices(
    pose_stack_block_type,
    block_spheres,
    n_rots_for_block,
    rot_offset_for_block,
    rot_spheres,
    lockstep_group_for_block,
    reach,
):
    """Reproduce the former dense block-neighbor/count/offset ordering."""
    result = []
    n_poses, max_n_blocks = pose_stack_block_type.shape
    for pose in range(n_poses):
        for block1 in range(max_n_blocks):
            for block2 in range(block1, max_n_blocks):
                if (
                    pose_stack_block_type[pose, block1] < 0
                    or pose_stack_block_type[pose, block2] < 0
                ):
                    continue
                delta = (
                    block_spheres[pose, block1, :3] - block_spheres[pose, block2, :3]
                )
                threshold = (
                    block_spheres[pose, block1, 3]
                    + block_spheres[pose, block2, 3]
                    + reach
                )
                if not delta.square().sum() < threshold * threshold:
                    continue

                nrot1 = int(n_rots_for_block[pose, block1])
                nrot2 = int(n_rots_for_block[pose, block2])
                offset1 = int(rot_offset_for_block[pose, block1])
                offset2 = int(rot_offset_for_block[pose, block2])
                if nrot1 <= 0 or nrot2 <= 0 or offset1 < 0 or offset2 < 0:
                    continue
                group1 = int(lockstep_group_for_block[pose, block1])
                group2 = int(lockstep_group_for_block[pose, block2])
                if block1 == block2:
                    result.extend(
                        (pose, offset1 + i, offset1 + i) for i in range(nrot1)
                    )
                elif group1 >= 0 and group1 == group2:
                    result.extend(
                        (pose, offset1 + i, offset2 + i)
                        for i in range(min(nrot1, nrot2))
                    )
                else:
                    for i in range(nrot1):
                        for j in range(nrot2):
                            rot_delta = (
                                rot_spheres[offset1 + i, :3]
                                - rot_spheres[offset2 + j, :3]
                            )
                            rot_threshold = (
                                rot_spheres[offset1 + i, 3]
                                + rot_spheres[offset2 + j, 3]
                                + reach
                            )
                            if rot_delta.square().sum() < rot_threshold * rot_threshold:
                                result.append((pose, offset1 + i, offset2 + j))
    if not result:
        return torch.empty((3, 0), dtype=torch.int32)
    return torch.tensor(result, dtype=torch.int32).T.contiguous()


@pytest.mark.parametrize("lockstep", [False, True])
def test_rot_neighbor_indices_match_dense_reference(ext, torch_device, lockstep):
    """Keep canonical dispatch bytes across sparse, distant, and lockstep pairs."""
    device = torch_device
    block_types = torch.tensor(
        [[0, 1, 2, -1, 3], [0, 1, 2, 3, -1]],
        dtype=torch.int32,
        device=device,
    )
    n_rots = torch.tensor(
        [[2, 3, 0, 0, 2], [2, 2, 1, 1, 0]],
        dtype=torch.int32,
        device=device,
    )
    offsets = torch.tensor(
        [[0, 2, -1, -1, 5], [7, 9, 11, 12, -1]],
        dtype=torch.int32,
        device=device,
    )
    block_spheres = torch.tensor(
        [
            [[0, 0, 0, 1], [1, 0, 0, 1], [4, 0, 0, 1], [0, 0, 0, 0], [20, 0, 0, 1]],
            [[0, 0, 0, 1], [1, 0, 0, 1], [5, 0, 0, 1], [6, 0, 0, 1], [0, 0, 0, 0]],
        ],
        dtype=torch.float32,
        device=device,
    )
    rot_spheres = torch.tensor(
        [
            [0, 0, 0, 0.4],
            [8, 0, 0, 0.4],
            [0.5, 0, 0, 0.4],
            [8.5, 0, 0, 0.4],
            [30, 0, 0, 0.4],
            [20, 0, 0, 0.4],
            [22, 0, 0, 0.4],
            [0, 0, 0, 0.4],
            [9, 0, 0, 0.4],
            [0.5, 0, 0, 0.4],
            [9.5, 0, 0, 0.4],
            [100, 0, 0, 0.1],
            [-100, 0, 0, 0.1],
        ],
        dtype=torch.float32,
        device=device,
    )
    groups = torch.full_like(n_rots, -1)
    if lockstep:
        groups[0, :2] = 7
        groups[1, 2:4] = 9
    reach = 0.5

    actual = ext.test_rot_neighbor_indices_from_block_spheres(
        block_types,
        block_spheres,
        n_rots,
        offsets,
        rot_spheres,
        groups,
        reach,
    )
    expected = _reference_rot_neighbor_indices(
        block_types.cpu(),
        block_spheres.cpu(),
        n_rots.cpu(),
        offsets.cpu(),
        rot_spheres.cpu(),
        groups.cpu(),
        reach,
    )
    assert actual.cpu().numpy().tobytes() == expected.numpy().tobytes()


def test_load_balancing_search(ext, torch_device):
    # Three generators producing [2, 3, 1] work units (total = 6).
    # Exclusive prefix sum of [2, 3, 1] is [0, 2, 5].
    # Each work unit maps to its generator: [0, 0, 1, 1, 1, 2].
    exc_offsets = torch.tensor([0, 2, 5], dtype=torch.int32, device=torch_device)
    result = ext.test_load_balancing_search(exc_offsets, 6)
    expected = torch.tensor([0, 0, 1, 1, 1, 2], dtype=torch.int32)
    assert torch.equal(result.cpu(), expected)


def test_load_balancing_search_large(ext, torch_device):
    # 200 generators each producing 5 work units; total = 1000.
    # Exclusive prefix sum: [0, 5, 10, ..., 995].
    # Each generator i maps to 5 consecutive work units, so expected[j] = j//5.
    n_generators = 200
    units_per_generator = 5
    n_total = n_generators * units_per_generator
    exc_offsets = torch.arange(
        0, n_total, units_per_generator, dtype=torch.int32, device=torch_device
    )
    result = ext.test_load_balancing_search(exc_offsets, n_total)
    expected = torch.arange(n_generators, dtype=torch.int32).repeat_interleave(
        units_per_generator
    )
    assert torch.equal(result.cpu(), expected)


@pytest.mark.parametrize("inclusive", [True, False], ids=["inclusive", "exclusive"])
@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
def test_segmented_scan(ext, torch_device, inclusive, large):
    if large:
        # Fifty segments of twenty ones each.
        src = torch.ones(1000, dtype=torch.int32, device=torch_device)
        starts = torch.arange(0, 1000, 20, dtype=torch.int32, device=torch_device)
        expected = (torch.arange(20, dtype=torch.int32) + int(inclusive)).repeat(50)
    else:
        src = torch.arange(1, 7, dtype=torch.int32, device=torch_device)
        starts = torch.tensor([0, 2, 4], dtype=torch.int32, device=torch_device)
        expected = torch.tensor(
            [1, 3, 3, 7, 5, 11] if inclusive else [0, 1, 0, 3, 0, 5], dtype=torch.int32
        )
    scan = (
        ext.test_segmented_scan_inclusive
        if inclusive
        else ext.test_segmented_scan_exclusive
    )
    assert torch.equal(scan(src, starts).cpu(), expected)
