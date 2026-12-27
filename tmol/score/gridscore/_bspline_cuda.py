"""In-place Thomas passes over independent FP64 grid lines."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pass(
    data,
    factors,
    n,
    stride,
    lines,
    BACK: tl.constexpr,
    TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Adjacent lanes own adjacent lines for x/y. For z, load eight adjacent
    # doubles per line (two 32B sectors) across 16 lines per warp.
    line = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    base = data + (line // stride) * (tl.cast(stride, tl.int64) * n) + line % stride
    carry = tl.full((BLOCK,), 0.0, tl.float64)
    tiles = tl.cdiv(n, TILE)
    for step in range(tiles):
        start = (tiles - 1 - step if BACK else step) * TILE
        if TILE == 8:
            col = start + tl.arange(0, 8)
            ptr = base[:, None] + col[None, :]
            mask = (line[:, None] < lines) & (col[None, :] < n)
            block = tl.load(ptr, mask, other=0.0)
            g0, g1 = tl.split(tl.reshape(block, (BLOCK, 4, 2)))
            e0, o0 = tl.split(tl.reshape(g0, (BLOCK, 2, 2)))
            e1, o1 = tl.split(tl.reshape(g1, (BLOCK, 2, 2)))
            v0, v4 = tl.split(e0)
            v2, v6 = tl.split(o0)
            v1, v5 = tl.split(e1)
            v3, v7 = tl.split(o1)
            values = (v0, v1, v2, v3, v4, v5, v6, v7)
        else:
            ptr = base + start.to(tl.int64) * stride
            mask = line < lines
            values = (tl.load(ptr, mask, other=0.0),)
        out = ()
        for j in tl.static_range(TILE):
            k = start + (TILE - 1 - j if BACK else j)
            if BACK:
                weight = tl.load(factors + 2 * n + k, k < n, other=0.0)
                carry = values[TILE - 1 - j] - weight * carry
                out = (carry,) + out
            else:
                scale = tl.load(factors + k, k < n, other=0.0)
                weight = tl.load(factors + n + k, k < n, other=0.0)
                carry = values[j] * scale - weight * carry
                out += (carry,)
        if TILE == 8:
            p0 = tl.join(tl.join(out[0], out[4]), tl.join(out[2], out[6]))
            p1 = tl.join(tl.join(out[1], out[5]), tl.join(out[3], out[7]))
            tl.store(ptr, tl.reshape(tl.join(p0, p1), (BLOCK, 8)), mask)
        else:
            tl.store(ptr, out[0], mask)


@triton.jit
def _solve(data, factors, n, stride, lines, TILE: tl.constexpr, BLOCK: tl.constexpr):
    _pass(data, factors, n, stride, lines, False, TILE, BLOCK)
    tl.debug_barrier()
    _pass(data, factors, n, stride, lines, True, TILE, BLOCK)


def _solve_axis(data: torch.Tensor, factors: torch.Tensor, axis: int) -> None:
    n = data.shape[axis]
    if not data.numel() or n <= 1:
        return
    if not data.is_contiguous() or data.dtype != torch.float64:
        raise ValueError("data must be contiguous float64")
    if factors.device != data.device:
        raise ValueError(
            f"factors on {factors.device} must match data on {data.device}"
        )
    if (
        factors.shape != (3, n)
        or factors.dtype != torch.float64
        or not factors.is_contiguous()
    ):
        raise ValueError(f"factors must be contiguous float64 with shape (3, {n})")
    lines = data.numel() // n
    stride = data.stride(axis)
    with torch.cuda.device(data.device):
        if stride == 1:
            tile, block, warps = 8, 16, 1
        else:
            tile, block, warps = 1, 256, 2
        _solve[(triton.cdiv(lines, block),)](
            data, factors, n, stride, lines, tile, block, num_warps=warps
        )
