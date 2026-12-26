import base64
import itertools
import zlib

import pytest
import torch

from tmol.tests import requires_cuda

# Delta-encoded segment-start offsets (all steps in [2, 11]), compressed to avoid
# multi-thousand-line literal tables while reproducing the exact regression vectors.
_SEGMENT_DELTAS = {
    "highly_segmented_incl": (
        "c-muPLI7qc&4OSeOE5EG6K6)&%8X_bR<#)RF=1Cto+P?`%!D*CV-aD-lwu~<UCgjB#0(y6;Q#<&{sSi"
    ),
    "highly_segmented_incl_128_2": (
        "c-n1GTMmFQ3`*!jcmE5!Dvj9qL10@83<;nR8^?wV2N^$i@zpJTJcn2sIT-13#>3|CN;f;js`"
        "Tx{)f_S4j5aMSnM;Y)x;cK=xr@HA3+pKZLj"
    ),
    "highly_segmented3": (
        "c-rlfNfLk{3<OV^ME(DNMUW~a0V%Ie9|@4H&6ZHr;{w<mK#D3LgHVZwj6!&#t3>4mWu=>wUYo?"
        ">Q;+mT+b4F%{eK?41dYr$_Bvbf8S63|a`xz_N%qCT)#Wz#y6#Ino{T>gG5SoO=`($%&-9r-("
        "`WijpXoDwrq6%$`2?C6g@^"
    ),
}

_BENCH_SEGS = [4, 7, 35, 273, 1129, 43567, 143678, 567778]


def _decode_segments(name: str) -> torch.Tensor:
    deltas = zlib.decompress(base64.b85decode(_SEGMENT_DELTAS[name]))
    return torch.tensor(
        list(itertools.accumulate(deltas, initial=0)), dtype=torch.int32
    )


def highly_segmented3() -> torch.Tensor:
    return _decode_segments("highly_segmented3")


@pytest.fixture
def extension():
    from tmol._load_ext import _load_module

    return _load_module(
        f"{__name__}.cuda",
        __file__,
        "segscan.cu",
        "tmol.tests.kinematics.segscan._ext",
    )


@requires_cuda
@pytest.mark.parametrize(
    ("fn_name", "offset"),
    [("segscan_incl", 1), ("segscan_excl", 0)],
)
def test_segscan_known_answer(extension, fn_name, offset):
    """Test inclusive and exclusive segscan with a known correct answer."""
    x = torch.ones(10, dtype=torch.float32)
    segs = torch.tensor([0, 3, 5], dtype=torch.int32)
    gold = torch.cat(
        [torch.arange(length, dtype=torch.float32) + offset for length in (3, 2, 5)]
    )
    y = getattr(extension, fn_name)(x.to(device="cuda"), segs.to(device="cuda"))
    torch.testing.assert_close(gold, y.to(device="cpu"))


@requires_cuda
@pytest.mark.parametrize(
    ("x_factory", "fns"),
    [
        (
            lambda: torch.ones(1000, dtype=torch.float32),
            ("segscan_incl", "segscan_excl"),
        ),
        (
            lambda: torch.arange(1000, dtype=torch.float32),
            ("weird_segscan_incl_128_2", "segscan_excl"),
        ),
    ],
)
def test_segscan_cuda_matches_cpu(extension, x_factory, fns):
    """CUDA segscan kernels match the CPU reference on single-segment inputs."""
    x = x_factory()
    segs = torch.tensor([13], dtype=torch.int)
    xcuda = x.to(device="cuda")
    segscuda = segs.to(device="cuda")

    for fn_name in fns:
        fn = getattr(extension, fn_name)
        y = fn(x, segs)
        ycuda = fn(xcuda, segscuda)
        torch.testing.assert_close(ycuda.to(device="cpu"), y)


@requires_cuda
@pytest.mark.parametrize(
    ("fn_name", "x_factory", "segs_factory"),
    [
        (
            "segscan_incl",
            lambda: torch.ones(808, dtype=torch.float32),
            lambda: _decode_segments("highly_segmented_incl"),
        ),
        (
            "segscan_incl_128_2",
            lambda: torch.ones(840, dtype=torch.float32),
            lambda: _decode_segments("highly_segmented_incl_128_2"),
        ),
        (
            "segscan_excl",
            lambda: torch.ones(506, dtype=torch.float32),
            lambda: torch.tensor(
                [
                    0,
                    27,
                    135,
                    144,
                    162,
                    165,
                    238,
                    241,
                    250,
                    253,
                    280,
                    388,
                    397,
                    415,
                    418,
                    491,
                    494,
                    503,
                ],
                dtype=torch.int32,
            ),
        ),
        (
            "ht_segscan_incl",
            lambda: torch.arange(34188 * 16, dtype=torch.float32).reshape(-1, 16),
            highly_segmented3,
        ),
    ],
)
def test_segscan_highly_segmented(extension, fn_name, x_factory, segs_factory):
    x = x_factory()
    segs = segs_factory()
    x_cuda = x.to(device="cuda")
    segs_cuda = segs.to(device="cuda")
    fn = getattr(extension, fn_name)
    y = fn(x, segs)
    ycuda = fn(x_cuda, segs_cuda)
    torch.testing.assert_close(ycuda.to(device="cpu"), y)


@requires_cuda
@pytest.mark.benchmark
@pytest.mark.parametrize(
    ("fn_name", "device"),
    [
        ("segscan_excl", "cuda"),
        ("segscan_incl", "cuda"),
        ("segscan_incl", "cpu"),
    ],
)
def test_segscan_bench(benchmark, extension, fn_name, device):
    """Segscan CPU and CUDA benchmarks."""
    x = torch.ones(10000000, dtype=torch.float32, device=device)
    segs = torch.tensor(_BENCH_SEGS, dtype=torch.int, device=device)
    fn = getattr(extension, fn_name)
    benchmark(lambda: fn(x, segs))
