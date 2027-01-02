"""Compare grid storage at fixed FP32 compute on molecular test fixtures.

Run from the checkout with python -m scripts.benchmark_gridscore cuda.
Each JSON line reports a warmed operation. Timing, memory, and accuracy are
separate measurements. Ranking compares translated ligands to FP32 grids,
not full-atom docking outcomes.
"""

import argparse
import json
import os
from dataclasses import replace
from time import perf_counter

import torch

from scripts.benchmark_scoring import measure
from tests.scientific.ligand.interface import GOLDEN_DDG, LIGAND_RES_NAME
from tmol.score.gridscore import GridScorer, build_grid, grid
from tmol.score.gridscore.live_lk_ball import build_live_lk_ball_data
from tmol.tests.ligand import complexes


def accuracy(result, reference):
    energy, grad = result
    expected, expected_grad = reference
    if not torch.isfinite(energy).all() or not torch.isfinite(grad).all():
        raise ValueError("nonfinite grid score or gradient")
    k = min(10, energy.numel())
    keep = energy.argsort()[:k]
    return dict(
        max_energy_error=(energy - expected).abs().max().item(),
        grad_rmse=(grad - expected_grad).square().mean().sqrt().item(),
        grad_max_error=(grad - expected_grad).abs().max().item(),
        k=k,
        top_k_overlap=torch.isin(keep, expected.argsort()[:k]).sum().item(),
        reranked_energy_loss=(expected[keep].min() - expected.min()).item(),
    )


def benchmark(args, target):
    cuda = args.device == "cuda"

    def wait(result=None):
        if cuda:
            torch.cuda.synchronize()

    pose, params = complexes.load_target_pose(target)
    probe = grid.probe_atom_types_from_name3(pose, LIGAND_RES_NAME)
    grids = build_grid(
        pose, probe, params, ligand_name3=LIGAND_RES_NAME, build_lk_ball=True
    )
    live = build_live_lk_ball_data(pose, complexes.find_ligand_block(pose), params)
    coords, types, charges = complexes.ligand_scoring_inputs(pose)
    shifts = torch.randn(
        max(args.batches), 1, 3, generator=torch.Generator().manual_seed(args.seed)
    )
    shifts[0].zero_()
    poses = (coords.float()[None] + 0.25 * shifts).to(args.device)
    reference = {}
    baseline = {}
    for dtype in (torch.float32, torch.float16, torch.bfloat16, torch.float8_e4m3fn):
        wait()
        start = perf_counter()
        scorer = GridScorer(
            replace(grids),  # isolate the device copy cache per storage type
            types,
            charges,
            device=args.device,
            dtype=torch.float32,
            grid_dtype=dtype,
            lk_ball_grid=True,
            live_lk_ball=live,
        )
        wait()
        setup_ms = (perf_counter() - start) * 1000
        for batch in args.batches:
            x = poses[:batch]
            result = tuple(v.cpu() for v in scorer.value_and_grad(x))
            check = accuracy(result, reference.setdefault(batch, result))
            torch.testing.assert_close(scorer(x).cpu(), result[0], atol=1e-4, rtol=1e-5)
            for mode, op in (
                ("energy", scorer),
                ("value_and_grad", scorer.value_and_grad),
            ):
                q1, median, q3 = measure(op, x, wait, args.repeats)
                memory = {}
                if cuda:
                    before = torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    wait(op(x))
                    memory = dict(
                        retained_bytes=before,
                        call_peak_bytes=torch.cuda.max_memory_allocated() - before,
                    )
                print(
                    json.dumps(
                        dict(
                            target=target,
                            batch=batch,
                            mode=mode,
                            storage=str(dtype),
                            coeff_bytes=scorer.grids.coeff_nbytes,
                            setup_ms=setup_ms,
                            median_ms=median,
                            iqr_ms=q3 - q1,
                            speedup=baseline.setdefault((batch, mode), median) / median,
                            **memory,
                            **check,
                        ),
                        allow_nan=False,
                    ),
                    flush=True,
                )
        del op, scorer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("--targets", nargs="+", choices=GOLDEN_DDG, default=["cdk2"])
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 256, 4096])
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if min(args.batches) <= 0 or args.repeats <= 0:
        parser.error("batches and repeats must be positive")
    os.environ["TMOL_MPS_OFFLOAD"] = "0"
    metadata = dict(
        torch=torch.__version__,
        threads=torch.get_num_threads(),
        cuda=torch.version.cuda,
        **vars(args),
    )
    if args.device == "cuda":
        metadata.update(
            gpu=torch.cuda.get_device_name(), sm=torch.cuda.get_device_capability()
        )
    print(json.dumps(metadata), flush=True)
    for target in args.targets:
        benchmark(args, target)


if __name__ == "__main__":
    main()
