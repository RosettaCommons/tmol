"""Shared PyTorch + Torch-free JAX EnergyTensorPlan / EnergyTensorStore contracts."""

from __future__ import annotations

from contextlib import nullcontext
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from .execution import both_backends

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tmol/tests/data/pdb"
UBQ = DATA / "1ubq.pdb"
DSLF = DATA / "bysize_015_res_1lu6.pdb"
DNA = DATA / "1bna.pdb"


def _jax_x64_ctx(backend):
    return backend.module.enable_x64() if backend.framework == "jax" else nullcontext()


def test_torch_free_jax_tensor_energy_subprocess_isolation(tmp_path):
    pytest.importorskip("jax")
    import tmol_jax

    pkg_root = str(Path(tmol_jax.__file__).parents[1])
    env = os.environ.copy()
    env.update(JAX_PLATFORMS="cpu")
    code = textwrap.dedent(f"""
        import sys

        class _BlockTorch:
            @staticmethod
            def find_spec(name, *_):
                if name == "torch" or name.startswith("torch."):
                    raise ModuleNotFoundError("torch is blocked in Torch-free test")
                return None

        sys.meta_path.insert(0, _BlockTorch)
        sys.path.insert(0, {pkg_root!r})
        import tmol_jax
        assert 'torch' not in sys.modules
        from tmol_jax.score import (
            BoundEnergyTensors,
            EnergyTensorPlan,
            EnergyTensorStore,
            ScoringTensorParameters,
        )
        import jax
        with jax.enable_x64():
            pose = tmol_jax.pose_stack_from_file(
                {str(UBQ)!r}, residue_start=0, residue_end=6, optimize_hydrogens=False
            )
            store_dir = {str(tmp_path / 'jax_pure_store')!r}
            EnergyTensorStore.from_poses(store_dir, {{'u6': pose}})
            with EnergyTensorStore(store_dir) as store:
                b = store['u6']
                assert isinstance(b, BoundEnergyTensors)
                h = b.heavy_coords(pose)
                val, grad = jax.value_and_grad(lambda x: store.score('u6', x, seed=3).sum())(h)
                assert 'torch' not in sys.modules
                assert float(val) == float(val) and grad.shape == (b.n_heavy, 3)
    """)
    proc = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_backend_tensor_store_parity_and_batched_opth(backend, tmp_path):
    if backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")
    api = backend.api()
    dev = backend.device

    with _jax_x64_ctx(backend), backend.device_ctx():
        poses = {
            "ubq_a": api.pose_stack_from_file(
                UBQ,
                residue_start=0,
                residue_end=10,
                optimize_hydrogens=False,
                device=dev,
            ),
            "ubq_b": api.pose_stack_from_file(
                UBQ,
                residue_start=12,
                residue_end=24,
                optimize_hydrogens=False,
                device=dev,
            ),
            "dslf": api.pose_stack_from_file(
                DSLF, optimize_hydrogens=False, device=dev
            ),
            "dna": api.pose_stack_from_file(
                DNA,
                residue_start=0,
                residue_end=4,
                optimize_hydrogens=False,
                device=dev,
            ),
        }
        store_dir = tmp_path / f"store_{backend.name}"
        api.score.EnergyTensorStore.from_poses(store_dir, poses, seal=False)
        manifest = api.score.EnergyTensorStore.seal(store_dir, sqlite_threshold=1)
        assert "rows_sqlite" in manifest
        assert manifest["parameters"]["file"] == "parameters.bin"

        with api.score.EnergyTensorStore(
            store_dir, prefetch_workers=2, cuda_streams=2, device=dev
        ) as store:
            keys = list(poses)
            bounds = [store[k] for k in keys]
            rng = np.random.default_rng(19)
            heavies = []
            for k, b in zip(keys, bounds, strict=True):
                h0 = backend.numpy(b.heavy_coords(poses[k])).astype(np.float64)
                jitter = 0.015 * rng.standard_normal(h0.shape)
                h_np = (h0 + jitter).astype(np.float64)
                if backend.framework == "torch":
                    t_h = backend.module.tensor(
                        h_np,
                        dtype=backend.module.float64,
                        device=dev,
                        requires_grad=True,
                    )
                    heavies.append(t_h)
                else:
                    heavies.append(backend.module.device_put(h_np, dev))

            seeds = [5, 11, 17, 23]
            if backend.framework == "torch":
                torch = backend.module
                single_e, single_g = [], []
                for k, h, s in zip(keys, heavies, seeds, strict=True):
                    h_c = h.detach().clone().requires_grad_(True)
                    e_i = store.score(k, h_c, seed=s)
                    (g_i,) = torch.autograd.grad(e_i.sum(), h_c)
                    single_e.append(float(e_i.detach().cpu().item()))
                    single_g.append(g_i.detach().cpu().numpy())

                batch_e = store.score_batch(keys, heavies, seed=seeds)
                w = torch.tensor([0.7, -1.3, 0.5, 1.1], dtype=torch.float64, device=dev)
                batch_g = [
                    g.detach().cpu().numpy()
                    for g in torch.autograd.grad((batch_e * w).sum(), heavies)
                ]
                np.testing.assert_allclose(
                    batch_e.detach().cpu().numpy(), single_e, rtol=1e-5, atol=1e-8
                )
                for g_b, g_s, wi in zip(
                    batch_g, single_g, [0.7, -1.3, 0.5, 1.1], strict=True
                ):
                    np.testing.assert_allclose(g_b, g_s * wi, rtol=1e-5, atol=1e-8)

                # Unsummed & unweighted channel check
                ch_w = store.score(
                    "ubq_a", heavies[0].detach(), seed=5, sum_terms=False
                )
                assert np.isclose(
                    float(ch_w.sum().detach().cpu().item()),
                    single_e[0],
                    rtol=1e-5,
                    atol=1e-8,
                )
            else:
                jax = backend.module
                jnp = jax.numpy
                single_e, single_g = [], []
                for k, h, s in zip(keys, heavies, seeds, strict=True):
                    e_i, g_i = jax.value_and_grad(
                        lambda x, kk=k, ss=s: store.score(kk, x, seed=ss).sum()
                    )(h)
                    single_e.append(float(np.asarray(e_i)))
                    single_g.append(np.asarray(g_i))

                w_np = np.asarray([0.7, -1.3, 0.5, 1.1], dtype=np.float64)
                w_dev = jax.device_put(w_np, dev)

                def batch_loss(xs):
                    ev = store.score_batch(keys, xs, seed=seeds)
                    return jnp.sum(ev * w_dev), ev

                (_, batch_ev), batch_grads = jax.value_and_grad(
                    batch_loss, has_aux=True
                )(tuple(heavies))
                np.testing.assert_allclose(
                    np.asarray(batch_ev), single_e, rtol=1e-5, atol=1e-8
                )
                for g_b, g_s, wi in zip(batch_grads, single_g, w_np, strict=True):
                    np.testing.assert_allclose(
                        np.asarray(g_b), g_s * wi, rtol=1e-5, atol=1e-8
                    )

                # Verify online OptH + float64 beta2016 parity on completed live pose
                b0 = bounds[0]
                comp0 = b0.optimize_hydrogens(
                    b0.complete(heavies[0].astype(jnp.float32)), seed=seeds[0]
                )
                live0 = (
                    comp0.astype(jnp.float64)
                    .at[0, b0.source_heavy_to_packed]
                    .set(heavies[0])
                )
                pose0_64 = poses["ubq_a"].replace(coords=live0)
                online_sc = api.beta2016_score_function(
                    device=dev
                ).render_whole_pose_scoring_module(pose0_64)
                ref_e, ref_g = online_sc.value_and_grad()(live0)
                np.testing.assert_allclose(
                    single_e[0], float(np.asarray(ref_e[0])), rtol=1e-5, atol=1e-8
                )
                np.testing.assert_allclose(
                    single_g[0],
                    np.asarray(ref_g)[0, np.asarray(b0.source_heavy_to_packed)],
                    rtol=1e-5,
                    atol=1e-8,
                )

                ch_w = store.score("ubq_a", heavies[0], seed=seeds[0], sum_terms=False)
                batch_terms = store.score_batch(
                    keys[:2], heavies[:2], seed=seeds[:2], sum_terms=False
                )
                np.testing.assert_allclose(
                    np.asarray(batch_terms[0]),
                    np.asarray(ch_w)[:, 0],
                    rtol=1e-5,
                    atol=1e-8,
                )
                np.testing.assert_allclose(
                    np.asarray(batch_terms).sum(axis=1),
                    single_e[:2],
                    rtol=1e-5,
                    atol=1e-8,
                )
                with pytest.raises(ValueError, match="Nonfinite coordinates"):
                    store.score_batch(
                        keys[:2], [heavies[0], heavies[1].at[0, 0].set(jnp.nan)]
                    )
                assert np.isclose(
                    float(np.asarray(ch_w).sum()), single_e[0], rtol=1e-5, atol=1e-8
                )


def test_bidirectional_shared_archive_between_pytorch_and_jax(tmp_path):
    torch, t_api, t_dev, jax, j_api, j_dev = both_backends()
    import tmol.score

    with jax.enable_x64():
        assert (
            t_api.score.ScoringTensorParameters().runtime_id
            == j_api.score.ScoringTensorParameters().runtime_id
        )

        # 1. Prepare single plan & sealed dataset store in PyTorch -> consume in JAX
        t_poses = {
            "ubq": t_api.pose_stack_from_file(
                UBQ,
                residue_start=0,
                residue_end=12,
                optimize_hydrogens=False,
                device=t_dev,
            ),
            "dslf": t_api.pose_stack_from_file(
                DSLF, optimize_hydrogens=False, device=t_dev
            ),
            "dna": t_api.pose_stack_from_file(
                DNA,
                residue_start=0,
                residue_end=4,
                optimize_hydrogens=False,
                device=t_dev,
            ),
        }
        torch_plan_path = tmp_path / "torch_ubq.bin"
        t_api.score.EnergyTensorPlan.from_pose(t_poses["ubq"]).save(torch_plan_path)
        torch_store_dir = tmp_path / "torch_prepared_store"
        t_api.score.EnergyTensorStore.from_poses(torch_store_dir, t_poses)

        t_bound_single = t_api.score.EnergyTensorPlan.load(
            torch_plan_path, device=t_dev
        )
        j_bound_from_torch = j_api.score.EnergyTensorPlan.load(
            torch_plan_path, device=j_dev
        )

        rng = np.random.default_rng(101)
        h_ubq_np = t_bound_single.heavy_coords(
            t_poses["ubq"]
        ).detach().cpu().numpy().astype(np.float64) + 0.01 * rng.standard_normal(
            (t_bound_single.n_heavy, 3)
        )
        t_h = torch.tensor(
            h_ubq_np, dtype=torch.float64, device=t_dev, requires_grad=True
        )
        t_e = t_bound_single(t_h, seed=9)
        (t_g,) = torch.autograd.grad(t_e.sum(), t_h)

        j_h = jax.device_put(h_ubq_np, j_dev)
        j_e, j_g = jax.value_and_grad(lambda x: j_bound_from_torch(x, seed=9).sum())(
            j_h
        )
        np.testing.assert_allclose(
            float(np.asarray(j_e)),
            float(t_e.detach().cpu().item()),
            rtol=1e-5,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            np.asarray(j_g), t_g.detach().cpu().numpy(), rtol=1e-5, atol=1e-8
        )

        # Open the PyTorch-sealed EnergyTensorStore via `with tmol.use_backend("jax"):`
        keys = ["ubq", "dslf", "dna"]
        with t_api.score.EnergyTensorStore(torch_store_dir, device=t_dev) as t_store:
            batch_np = [
                t_store[k]
                .heavy_coords(t_poses[k])
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
                + 0.008 * rng.standard_normal((t_store[k].n_heavy, 3))
                for k in keys
            ]
            t_xs = [
                torch.tensor(arr, dtype=torch.float64, device=t_dev, requires_grad=True)
                for arr in batch_np
            ]
            t_be = t_store.score_batch(keys, t_xs, seed=7)
            t_bgrads = [
                g.detach().cpu().numpy() for g in torch.autograd.grad(t_be.sum(), t_xs)
            ]

        with tmol.use_backend("jax") as jax_ns:
            assert (
                tmol.get_backend(tmol.active_backend()).score.EnergyTensorStore
                is j_api.score.EnergyTensorStore
            )
            assert jax_ns.score.EnergyTensorStore is j_api.score.EnergyTensorStore
            with jax_ns.score.EnergyTensorStore(
                torch_store_dir, device=j_dev
            ) as j_store:
                j_xs = tuple(jax.device_put(arr, j_dev) for arr in batch_np)

                def batch_loss(xs):
                    energies = j_store.score_batch(keys, xs, seed=7)
                    return energies.sum(), energies

                (_, j_be), j_bgrads = jax.value_and_grad(batch_loss, has_aux=True)(j_xs)
                np.testing.assert_allclose(
                    np.asarray(j_store.score_batch(keys, j_xs, seed=7)),
                    np.asarray(j_be),
                    rtol=1e-5,
                    atol=1e-8,
                )
                np.testing.assert_allclose(
                    np.asarray(j_be),
                    t_be.detach().cpu().numpy(),
                    rtol=1e-5,
                    atol=1e-8,
                )
                for jg, tg in zip(j_bgrads, t_bgrads, strict=True):
                    np.testing.assert_allclose(np.asarray(jg), tg, rtol=1e-5, atol=1e-8)

        # 2. Reverse direction: Prepare single plan & sealed dataset store in JAX -> consume in PyTorch
        j_poses = {
            "ubq": j_api.pose_stack_from_file(
                UBQ,
                residue_start=0,
                residue_end=12,
                optimize_hydrogens=False,
                device=j_dev,
            ),
            "dslf": j_api.pose_stack_from_file(
                DSLF, optimize_hydrogens=False, device=j_dev
            ),
            "dna": j_api.pose_stack_from_file(
                DNA,
                residue_start=0,
                residue_end=4,
                optimize_hydrogens=False,
                device=j_dev,
            ),
        }
        jax_plan_path = tmp_path / "jax_ubq.bin"
        j_api.score.EnergyTensorPlan.from_pose(j_poses["ubq"]).save(jax_plan_path)
        jax_store_dir = tmp_path / "jax_prepared_store"
        j_api.score.EnergyTensorStore.from_poses(jax_store_dir, j_poses)

        t_bound_from_jax = t_api.score.EnergyTensorPlan.load(
            jax_plan_path, device=t_dev
        )
        t_h2 = torch.tensor(
            h_ubq_np, dtype=torch.float64, device=t_dev, requires_grad=True
        )
        t_e2 = t_bound_from_jax(t_h2, seed=9)
        (t_g2,) = torch.autograd.grad(t_e2.sum(), t_h2)
        np.testing.assert_allclose(
            float(t_e2.detach().cpu().item()),
            float(t_e.detach().cpu().item()),
            rtol=1e-5,
            atol=1e-8,
        )
        np.testing.assert_allclose(
            t_g2.detach().cpu().numpy(),
            t_g.detach().cpu().numpy(),
            rtol=1e-5,
            atol=1e-8,
        )

        with t_api.score.EnergyTensorStore(
            jax_store_dir, device=t_dev
        ) as t_from_jax_store:
            t_xs2 = [
                torch.tensor(arr, dtype=torch.float64, device=t_dev, requires_grad=True)
                for arr in batch_np
            ]
            t_be2 = t_from_jax_store.score_batch(keys, t_xs2, seed=7)
            t_bgrads2 = [
                g.detach().cpu().numpy()
                for g in torch.autograd.grad(t_be2.sum(), t_xs2)
            ]
            np.testing.assert_allclose(
                t_be2.detach().cpu().numpy(),
                t_be.detach().cpu().numpy(),
                rtol=1e-5,
                atol=1e-8,
            )
            for tg2, tg1 in zip(t_bgrads2, t_bgrads, strict=True):
                np.testing.assert_allclose(tg2, tg1, rtol=1e-5, atol=1e-8)
