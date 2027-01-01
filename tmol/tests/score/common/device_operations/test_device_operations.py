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


def _i32(data, device=None):
    return torch.tensor(data, dtype=torch.int32, device=device)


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
    # Larger inputs cross thread-block boundaries.
    src = torch.full(shape, fill, dtype=torch.int32, device=torch_device)
    exp = torch.arange(src.numel(), dtype=torch.int32).reshape(shape) + fill
    assert torch.equal(getattr(ext, "test_" + operation)(src).cpu(), exp)


@pytest.mark.parametrize("shape", [(2, 3, 4), (5, 6, 40)], ids=["small", "large"])
def test_foreach_combination_triple(ext, torch_device, shape):
    src = torch.zeros(shape, dtype=torch.int32, device=torch_device)
    exp = torch.ones(shape, dtype=torch.int32)
    assert torch.equal(ext.test_foreach_combination_triple(src).cpu(), exp)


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
        exp = torch.arange(1000, dtype=torch.int32) + int(inclusive)
    else:
        n = 4 if with_total else 5
        src = torch.arange(1, n + 1, dtype=torch.int32, device=torch_device)
        exp = _i32(([1, 3, 6, 10, 15] if inclusive else [0, 1, 3, 6, 10])[:n])
    res = scan(src)
    if with_total:
        res, total = res
        assert total == (1000 if large else 10)
    assert torch.equal(res.cpu(), exp)


@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
def test_reduce(ext, torch_device, large):
    vals = [1] * 1000 if large else [3, 7, 2, 1, 5]
    assert ext.test_reduce(_i32(vals, torch_device)) == (1000 if large else 18)


def _in_reach(s1, s2, reach):
    thr = s1[3] + s2[3] + reach
    return (s1[:3] - s2[:3]).square().sum() < thr * thr


def _reference_rot_neighbor_indices(bt, bsph, nrots, offs, rsph, grps, reach):
    """Reproduce the former dense block-neighbor/count/offset ordering."""
    out, (n_poses, max_b) = [], bt.shape
    for p in range(n_poses):
        for b1 in range(max_b):
            for b2 in range(b1, max_b):
                if (
                    bt[p, b1] < 0
                    or bt[p, b2] < 0
                    or not _in_reach(bsph[p, b1], bsph[p, b2], reach)
                ):
                    continue
                n1, n2 = int(nrots[p, b1]), int(nrots[p, b2])
                o1, o2 = int(offs[p, b1]), int(offs[p, b2])
                if n1 <= 0 or n2 <= 0 or o1 < 0 or o2 < 0:
                    continue
                g1, g2 = int(grps[p, b1]), int(grps[p, b2])
                if b1 == b2:
                    out.extend((p, o1 + i, o1 + i) for i in range(n1))
                elif g1 >= 0 and g1 == g2:
                    out.extend((p, o1 + i, o2 + i) for i in range(min(n1, n2)))
                else:
                    out.extend(
                        (p, o1 + i, o2 + j)
                        for i in range(n1)
                        for j in range(n2)
                        if _in_reach(rsph[o1 + i], rsph[o2 + j], reach)
                    )
    return _i32(out).T.contiguous() if out else torch.empty((3, 0), dtype=torch.int32)


@pytest.mark.parametrize("lockstep", [False, True])
def test_rot_neighbor_indices_match_dense_reference(ext, torch_device, lockstep):
    """Keep canonical dispatch bytes across sparse, distant, and lockstep pairs."""
    bt = _i32([[0, 1, 2, -1, 3], [0, 1, 2, 3, -1]], torch_device)
    nrots = _i32([[2, 3, 0, 0, 2], [2, 2, 1, 1, 0]], torch_device)
    offs = _i32([[0, 2, -1, -1, 5], [7, 9, 11, 12, -1]], torch_device)
    bsph = torch.tensor(
        [
            [[x, 0, 0, r] for x, r in ((0, 1), (1, 1), (4, 1), (0, 0), (20, 1))],
            [[x, 0, 0, r] for x, r in ((0, 1), (1, 1), (5, 1), (6, 1), (0, 0))],
        ],
        dtype=torch.float32,
        device=torch_device,
    )
    rsph = torch.tensor(
        [[x, 0, 0, 0.4] for x in (0, 8, 0.5, 8.5, 30, 20, 22, 0, 9, 0.5, 9.5)]
        + [[100, 0, 0, 0.1], [-100, 0, 0, 0.1]],
        dtype=torch.float32,
        device=torch_device,
    )
    grps = torch.full_like(nrots, -1)
    if lockstep:
        grps[0, :2], grps[1, 2:4] = 7, 9
    args = (bt, bsph, nrots, offs, rsph, grps)
    actual = ext.test_rot_neighbor_indices_from_block_spheres(*args, 0.5)
    expected = _reference_rot_neighbor_indices(*(a.cpu() for a in args), 0.5)
    assert actual.cpu().numpy().tobytes() == expected.numpy().tobytes()


def test_load_balancing_search(ext, torch_device):
    # Exclusive prefix sum of [2, 3, 1] is [0, 2, 5]; total = 6.
    res = ext.test_load_balancing_search(_i32([0, 2, 5], torch_device), 6)
    assert torch.equal(res.cpu(), _i32([0, 0, 1, 1, 1, 2]))


def test_load_balancing_search_large(ext, torch_device):
    # 200 generators x 5 work units = 1000 total; expected[j] = j // 5.
    offs = torch.arange(0, 1000, 5, dtype=torch.int32, device=torch_device)
    exp = torch.arange(200, dtype=torch.int32).repeat_interleave(5)
    assert torch.equal(ext.test_load_balancing_search(offs, 1000).cpu(), exp)


@pytest.mark.parametrize("inclusive", [True, False], ids=["inclusive", "exclusive"])
@pytest.mark.parametrize("large", [False, True], ids=["small", "large"])
def test_segmented_scan(ext, torch_device, inclusive, large):
    if large:
        src = torch.ones(1000, dtype=torch.int32, device=torch_device)
        starts = torch.arange(0, 1000, 20, dtype=torch.int32, device=torch_device)
        exp = (torch.arange(20, dtype=torch.int32) + int(inclusive)).repeat(50)
    else:
        src = torch.arange(1, 7, dtype=torch.int32, device=torch_device)
        starts = _i32([0, 2, 4], torch_device)
        exp = _i32([1, 3, 3, 7, 5, 11] if inclusive else [0, 1, 0, 3, 0, 5])
    scan = getattr(
        ext, "test_segmented_scan_" + ("inclusive" if inclusive else "exclusive")
    )
    assert torch.equal(scan(src, starts).cpu(), exp)
