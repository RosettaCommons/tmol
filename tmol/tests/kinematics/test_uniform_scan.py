import pytest
import torch

from tmol.kinematics.compiled._compiled_ops import (
    _forward_with_ht_batched_op,
    _forward_with_ht_op,
    _kin_deriv_batched_op,
    _kin_deriv_op,
)
from tmol.tests import requires_cuda


@requires_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_uniform_scan_matches_independent_fp64_forests(dtype: torch.dtype) -> None:
    # A multi-tile trunk, two branches sharing an anchor, and an odd batch.
    # Pose zero owns the virtual root; other poses must not index a neighbour.
    n, batch = 36, 5
    parent = torch.tensor([0, *range(33), 12, 34, 12], dtype=torch.int32)
    tree = torch.zeros((n + 1, 6), dtype=torch.int32)
    tree[:, 2] = parent
    tree[1:, 1] = 2
    tree[1, 1] = 1
    forest = torch.cat([tree[:1], tree[1:].repeat(batch, 1)])
    for i in range(batch):
        forest[1 + i * n : 1 + (i + 1) * n, 2] += (parent[1:] != 0) * (i * n)
    trunk = list(range(34))
    fw = [trunk + [12, 34, 35, 12, 36], [0, 0, 3], [[0, 0], [34, 1], [39, 3]]]
    bw = [[35, 34, 12, 36, 12] + trunk[::-1], [0, 3, 0], [[0, 0], [5, 2], [39, 3]]]

    def plan(data, device):
        nodes, scans, gens = (torch.tensor(v, dtype=torch.int32) for v in data)
        return nodes.to(device), scans.to(device), gens

    cf, cb = plan(fw, "cpu"), plan(bw, "cpu")
    gf, gb = plan(fw, "cuda"), plan(bw, "cuda")
    rng = torch.Generator().manual_seed(107)
    q = torch.randn((1 + n * batch, 9), generator=rng, dtype=dtype)
    g = torch.randn((1 + n * batch, 3), generator=rng, dtype=dtype)
    device_tree = forest.cuda()
    q_gpu, g_gpu = q.cuda(), g.cuda()

    def run():
        x, h = _forward_with_ht_batched_op(q_gpu, *gf, device_tree, batch, n)
        dq = _kin_deriv_batched_op(g_gpu, h, q_gpu, *gb, device_tree, batch, n)
        return x, h, dq

    for _ in range(3):
        run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = run()
    q[:, 0] += 0.125
    g[::3] = 0
    q_gpu.copy_(q)
    g_gpu.copy_(g)
    for tensor in captured:
        tensor.fill_(float("nan"))
    graph.replay()
    x, h, dq = run()
    torch.testing.assert_close(captured[0], x, atol=0, rtol=0)
    torch.testing.assert_close(captured[1], h, atol=0, rtol=0)
    torch.testing.assert_close(captured[2], dq)
    actual = [v.cpu().double() for v in captured]
    for i in range(batch):
        indices = torch.tensor([0, *range(1 + i * n, 1 + (i + 1) * n)])
        qi = q[indices].double()
        x, h = _forward_with_ht_op(qi, *cf, tree)
        dq = _kin_deriv_op(g[indices].double(), h, qi, *cb, tree)
        tol = 2e-5 if dtype == torch.float32 else 1e-12
        for value, ref in zip(actual, (x, h, dq)):
            torch.testing.assert_close(value[indices], ref, atol=tol, rtol=tol)
