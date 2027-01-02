"""Time beta2016 scoring or compare FastRelax outcomes with one scorer."""

import argparse
from functools import partial
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np


def measure(fn, coords, wait, repeats):
    # Each call completes before the next timer starts, including warmup.
    for _ in range(10):
        wait(fn(coords))
    times = []
    for _ in range(repeats):
        start = perf_counter_ns()
        wait(fn(coords))
        times.append((perf_counter_ns() - start) * 1e-6)
    return np.percentile(times, [25, 50, 75])


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "backend",
        choices=(
            "torch-cpu",
            "torch-mps",
            "torch-cuda",
            "jax-cpu",
            "jax-mps",
            "jax-cuda",
        ),
    )
    parser.add_argument(
        "--pdb", type=Path, default=Path("tmol/tests/data/pdb/1ubq.pdb")
    )
    parser.add_argument("--batches", nargs="+", type=int, default=[1, 8, 32])
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument(
        "--shared-api", action="store_true", help="also measure score_and_grad"
    )
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument(
        "--save-reference", type=Path, help="save one pose and its results as .npz"
    )
    reference.add_argument(
        "--reference", type=Path, help="reuse saved coordinates and check results"
    )
    reference.add_argument(
        "--relaxed",
        type=Path,
        nargs="+",
        help="rescore these endpoints and the input with beta2016 instead of timing",
    )
    args = parser.parse_args()
    if min(args.batches) < 1 or args.repeats < 1:
        parser.error("batch sizes and repeats must be positive")

    return args


def check_result(mode, result, expected, batch, host):
    def check(value, ref, atol):
        value = host(value)
        if not np.isfinite(value).all():
            raise ValueError(f"nonfinite {mode} output")
        np.testing.assert_allclose(
            value, np.repeat(ref, batch, axis=0), atol=atol, equal_nan=False
        )

    if mode == "energy":
        check(result, expected[0], 5e-3)
    else:
        energy, grad = result
        check(energy, expected[0], 5e-3)
        check(grad, expected[1], 0.05)


def render_scorer(sfxn, platform, structure):
    scorer = sfxn.render_whole_pose_scoring_module(structure)
    if platform == "mps" and not hasattr(scorer, "gpu"):
        # Native Metal keeps the frontend and all public arrays on CPU.
        import ctypes
        import importlib.util

        spec = importlib.util.find_spec("tmol_native")
        if spec is None:
            raise RuntimeError("Metal offload is unavailable")
        path = Path(next(iter(spec.submodule_search_locations)))
        library = ctypes.CDLL(str(path / "libtmol_plan.dylib"))
        count = library.tmol_plan_metal_submissions
        count.restype = ctypes.c_uint64
        before = count()
        result = scorer(structure.coords)
        if hasattr(result, "block_until_ready"):
            result.block_until_ready()
        if count() == before:
            raise RuntimeError("Metal offload was requested but no commands were sent")
    return scorer


def compare_relaxed(pose, paths, read, render, host):
    def sequence(structure):
        # Match the packer's residue identity, including DNA and noncanonical types.
        types = structure.packed_block_types.active_block_types
        return [types[i].name3 for i in host(structure.block_type_ind)[0] if i >= 0]

    # Repacking can change residue variants and atom order. Render each
    # structure against its own topology with the same full score weights.
    def energy(structure):
        scorer = render(structure)
        value = host(scorer(structure.coords)).item()
        if not np.isfinite(value):
            raise ValueError("nonfinite beta2016 energy")
        return value

    start = energy(pose)
    residues = sequence(pose)
    connections = host(pose.inter_residue_connections)
    chains = host(pose.chain_id)
    drops = []
    for path in paths:
        end = read(path)
        if sequence(end) != residues or not np.array_equal(host(end.chain_id), chains):
            raise ValueError(f"{path} has a different sequence or chain layout")
        if not np.array_equal(host(end.inter_residue_connections), connections):
            raise ValueError(f"{path} has different inter-residue connections")
        final = energy(end)
        drops.append(start - final)
        print(f"{path} start={start:.6f} final={final:.6f} decrease={drops[-1]:.6f}")
    print(f"n={len(drops)} mean_decrease={np.mean(drops):.6f}")


def main():
    args = parse_args()
    frontend, platform = args.backend.split("-")
    cuda = platform == "cuda"
    if frontend == "torch":
        import torch
        import tmol as api

        torch.manual_seed(1234)
        device = (
            torch.device("cuda", torch.cuda.current_device())
            if cuda
            else torch.device("cpu")
        )
        name = torch.cuda.get_device_name() if cuda else platform
        print(
            f"torch={torch.__version__} device={name} threads={torch.get_num_threads()}"
        )

        def wait(result):
            if cuda:
                torch.cuda.synchronize(device)
            elif platform == "mps":
                torch.mps.synchronize()

        def host(value):
            return value.detach().cpu().numpy()

        put = partial(torch.as_tensor, device=device)
    else:
        import jax
        import tmol_jax as api

        device = jax.devices("gpu" if cuda else "cpu")[0]
        print(f"jax={jax.__version__} device={device.device_kind}")
        wait, host, put = (
            jax.block_until_ready,
            np.asarray,
            partial(jax.device_put, device=device),
        )

    read = partial(api.pose_stack_from_file, device=device, optimize_hydrogens=False)
    pose = read(args.pdb)
    os.environ["TMOL_MPS_OFFLOAD"] = "1" if platform == "mps" else "0"
    sfxn = api.beta2016_score_function(device=device, offload=platform == "mps")
    render = partial(render_scorer, sfxn, platform)
    if args.relaxed:
        compare_relaxed(pose, args.relaxed, read, render, host)
        return

    xyz = host(pose.coords)
    expected = None
    if args.reference:
        with np.load(args.reference) as ref:
            xyz, expected = ref["coords"], (ref["energy"], ref["gradient"])
            if xyz.shape != pose.coords.shape:
                raise ValueError("reference coordinates do not match the pose")
    print(
        f"{args.pdb.name} shape={xyz.shape} dtype={xyz.dtype} warmup=10 repeats={args.repeats}"
    )

    for batch in args.batches:
        poses = api.PoseStackBuilder.from_poses([pose] * batch, device=device)
        scorer = render(poses)
        coords = put(np.repeat(xyz, batch, axis=0))
        grad = scorer.value_and_grad
        if frontend == "jax":
            grad = grad()
        if expected is None:
            expected = tuple(host(v)[:1].copy() for v in grad(coords))
        cases = [("energy", scorer), ("value_and_grad", grad)]
        if args.shared_api:
            cases.append(("score_and_grad", partial(api.score_and_grad, scorer)))
        if frontend == "torch" and cuda:
            cases.append(("value_and_grad_graph", partial(grad, use_graph=True)))

        for mode, fn in cases:
            q1, median, q3 = measure(fn, coords, wait, args.repeats)
            memory = ""
            if cuda and frontend == "torch":
                base = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                wait(fn(coords))
                memory = f" extra_peak_bytes={torch.cuda.max_memory_allocated() - base}"
            elif cuda:
                stats = device.memory_stats() or {}
                memory = f" process_peak_bytes={stats.get('peak_bytes_in_use')}"
            print(
                f"{args.backend} batch={batch} {mode} median_ms={median:.5f} "
                f"iqr_ms={q3 - q1:.5f} poses_per_s={1000 * batch / median:.1f}{memory}",
                flush=True,
            )

            check_result(mode, fn(coords), expected, batch, host)
    if args.save_reference:
        np.savez(
            args.save_reference, coords=xyz, energy=expected[0], gradient=expected[1]
        )


if __name__ == "__main__":
    main()
