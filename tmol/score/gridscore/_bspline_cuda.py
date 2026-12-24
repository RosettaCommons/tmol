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
    # Adjacent lanes own adjacent lines for x/y. For z, load four adjacent
    # doubles per line so each segment fills an entire memory sector.
    line = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    base = data + (line // stride) * (tl.cast(stride, tl.int64) * n) + line % stride
    carry = tl.full((BLOCK,), 0.0, tl.float64)
    tiles = tl.cdiv(n, TILE)
    for step in range(tiles):
        start = (tiles - 1 - step if BACK else step) * TILE
        if TILE == 4:
            col = start + tl.arange(0, 4)
            ptr = base[:, None] + col[None, :]
            mask = (line[:, None] < lines) & (col[None, :] < n)
            block = tl.load(ptr, mask, other=0.0)
            even, odd = tl.split(tl.reshape(block, (BLOCK, 2, 2)))
            a, c = tl.split(even)
            b, d = tl.split(odd)
            values = (a, b, c, d)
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
        if TILE == 4:
            pairs = tl.join(tl.join(out[0], out[2]), tl.join(out[1], out[3]))
            tl.store(ptr, tl.reshape(pairs, (BLOCK, 4)), mask)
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
        # A single warp owns each tile of adjacent z rows. The strided
        # axes retain four warps with consecutive lanes on consecutive lines.
        block = (
            32
            if stride == 1 and torch.cuda.get_device_capability(data.device) == (8, 6)
            else 128
        )
        _solve[(triton.cdiv(lines, block),)](
            data,
            factors,
            n,
            stride,
            lines,
            4 if stride == 1 else 1,
            block,
            num_warps=block // 32,
        )
