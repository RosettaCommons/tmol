#!/usr/bin/env python3
"""Score and differentiate with an installed tmol-jax distribution."""

import argparse
import json
from importlib import metadata, util
from pathlib import Path
import sys

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdb", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--expect-no-torch", action="store_true")
    parser.add_argument("--require-native-cuda", action="store_true")
    parser.add_argument("--also-torch", action="store_true")
    parser.add_argument("--torch-first", action="store_true")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--cuda-target", choices=("cu12", "cu13"))
    parser.add_argument("--manifest", type=Path)
    args = parser.parse_args()
    if args.torch_first:
        from tmol._cpp_lib import _ensure_loaded

        _ensure_loaded()
    import jax

    if args.manifest:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from jax_release_manifest import verify_installed
        import tmol_jax_native

        manifest = json.loads(args.manifest.read_text())
        verify_installed(manifest)
        for target, build in tmol_jax_native.build_info()["builds"].items():
            package = tmol_jax_native.library_path(target).parent.name
            assert package in manifest["wheels"]
            assert f"jaxlib>={build['jaxlib_version']}" in metadata.requires(package)

    if args.expect_no_torch:
        assert util.find_spec("torch") is None, "Torch leaked into JAX-only install"
    assert metadata.version("tmol-jax") == args.version
    expected_platform = "cpu" if args.device == "cpu" else "gpu"
    assert jax.default_backend() == expected_platform

    import tmol_jax

    if args.expect_no_torch:
        assert tmol_jax.get_backend() is tmol_jax

    if args.device == "cuda" or args.cuda_target or args.require_native_cuda:
        from tmol_jax.score._native import libraries

        native = libraries()
        assert "cuda" in native, "Installed native package has no CUDA library"

    pose = tmol_jax.pose_stack_from_pdb(args.pdb)
    score_function = tmol_jax.beta2016_score_function()
    energy, gradient = score_function.jitted_value_and_grad(pose)(pose.coords)
    energy.block_until_ready()
    gradient.block_until_ready()
    assert np.isfinite(energy).all()
    assert np.isfinite(gradient).all()
    assert np.linalg.norm(np.asarray(gradient)) > 0

    if args.also_torch:
        import torch

        api = tmol_jax.get_backend("torch")
        device = torch.device(args.device)
        torch_pose = api.pose_stack_from_file(args.pdb, device=device)
        # Torch's loader may place polar hydrogens differently, so compare the
        # two scorers on one set of coordinates.
        coordinates = np.asarray(torch_pose.coords.detach().cpu())
        assert coordinates.shape == tuple(pose.coords.shape)
        energy, gradient = score_function.jitted_value_and_grad(pose)(coordinates)
        torch_coords = torch_pose.coords.detach().clone().requires_grad_(True)
        torch_scorer = api.beta2016_score_function(
            device=device
        ).render_whole_pose_scoring_module(
            torch_pose,
        )
        torch_energy = torch_scorer(torch_coords)
        torch_gradient = torch.autograd.grad(torch_energy.sum(), torch_coords)[0]
        assert torch.isfinite(torch_energy).all()
        assert torch.isfinite(torch_gradient).all()
        np.testing.assert_allclose(
            np.asarray(energy), torch_energy.detach().cpu().numpy(), atol=5e-3
        )
        np.testing.assert_allclose(
            np.asarray(gradient), torch_gradient.cpu().numpy(), atol=0.05
        )

    if args.shared:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from check_loaded_runtime import check_loaded

        # CPU runners also test CUDA wheels without launching GPU kernels.
        if args.device == "cuda" or args.cuda_target:
            import tmol_jax_native

            target = tmol_jax_native.library_path("cuda").parent.name.rsplit("_", 1)[1]
            if args.cuda_target and args.cuda_target != target:
                raise RuntimeError(
                    f"Expected {args.cuda_target} but JAX loaded {target}"
                )
            check_loaded(target)
        if args.device == "cpu":
            check_loaded("cpu", cuda_target=args.cuda_target)

    print(
        f"tmol-jax {args.version} {args.device}: "
        f"energy={float(np.asarray(energy).sum()):.6f} "
        f"gradient_norm={float(np.linalg.norm(np.asarray(gradient))):.6f}"
    )


if __name__ == "__main__":
    main()
