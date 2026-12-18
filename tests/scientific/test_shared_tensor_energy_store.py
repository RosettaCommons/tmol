"""Shared PyTorch + Torch-free JAX EnergyTensorPlan / EnergyTensorStore contracts."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import zstandard

from tmol_core.scoring.channels import PAIR_LAYOUTS, TERM_CHANNELS
from tmol_core.scoring.tensor_store import encode_tensor_record

from .execution import assert_fd, both_backends

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "tmol/tests/data/pdb"
UBQ = DATA / "1ubq.pdb"
DSLF = DATA / "bysize_015_res_1lu6.pdb"
DNA = DATA / "1bna.pdb"


@pytest.mark.jax_only
def test_torch_free_jax_tensor_energy_subprocess_isolation(tmp_path):
    import tmol_jax
    from tmol_jax.database import default_directory

    pkg_root = str(Path(tmol_jax.__file__).parents[1])
    env = dict(
        os.environ, JAX_PLATFORMS="cpu", TMOL_JAX_DATABASE=str(default_directory())
    )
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
        from tmol_jax.io.structure import default_packed_block_types

        db = tmol_jax.ParameterDatabase.get_default()
        assert default_packed_block_types().chem_db is db.chemical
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


def _poses(api, device, *, split=False):
    def load(path, **crop):
        return api.pose_stack_from_file(
            path, optimize_hydrogens=False, device=device, **crop
        )

    poses = (
        {
            "ubq_a": load(UBQ, residue_start=0, residue_end=10),
            "ubq_b": load(UBQ, residue_start=12, residue_end=24),
        }
        if split
        else {"ubq": load(UBQ, residue_start=0, residue_end=12)}
    )
    return {
        **poses,
        "dslf": load(DSLF),
        "dna": load(DNA, residue_start=0, residue_end=4),
    }


def _jitter(bound, pose, rng, scale):
    from tmol_core.runtime import to_numpy

    h = to_numpy(bound.heavy_coords(pose), np.float64)
    return h + scale * rng.standard_normal(h.shape)


def _value_and_grad(module, device, score, inputs, weights=1.0):
    """Return host energies and one gradient per input for the same weighted loss."""
    if module.__name__ == "torch":
        xs = [module.tensor(x, device=device, requires_grad=True) for x in inputs]
        energies = score(xs)
        loss = (energies * module.as_tensor(weights, device=device)).sum()
        grads = module.autograd.grad(loss, xs)
        return energies.detach().cpu().numpy(), [
            g.detach().cpu().numpy() for g in grads
        ]

    xs = module.device_put(tuple(inputs), device)

    def loss(coords):
        energies = score(coords)
        return (energies * module.device_put(weights, device)).sum(), energies

    (_, energies), grads = module.value_and_grad(loss, has_aux=True)(xs)
    return np.asarray(energies), [np.asarray(g) for g in grads]


def _close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-8)


def _compare(result, reference):
    _close(result[0], reference[0])
    for actual, expected in zip(result[1], reference[1], strict=True):
        _close(actual, expected)


def test_context_frame_degenerate_anchors(backend):
    from tmol_core.io.context import context_frame_xyz

    # An early coordinate prediction can collapse two frame anchors.
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]], dtype=np.float32)

    def place(xs):
        return context_frame_xyz(xs[0], (0, 1, 2), 1.0, 1.2, 0.4, backend.xp)

    xyz, (grad,) = _value_and_grad(backend.module, backend.device, place, [points])
    np.testing.assert_array_equal(xyz, points[2])
    assert np.isfinite(grad).all()


def test_backend_tensor_store_parity_and_batched_opth(backend, tmp_path):
    if backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")
    api, mod, dev = backend.api(), backend.module, backend.device
    with backend.double_precision():
        poses = _poses(api, dev, split=True)
        store_cls = api.score.EnergyTensorStore
        store_cls.from_poses(tmp_path, poses, seal=False)
        for threshold in (len(poses), 1):
            store_cls.seal(tmp_path, sqlite_threshold=threshold)
            validated = {}
            manifest = store_cls.seal(
                tmp_path,
                sqlite_threshold=threshold,
                row_validator=validated.__setitem__,
            )
            assert validated.keys() == poses.keys()
        assert "rows_sqlite" in manifest
        assert manifest["parameters"]["file"] == "parameters.bin"

        with store_cls(
            tmp_path, prefetch_workers=2, cuda_streams=2, device=dev
        ) as store:
            bound = store["ubq_a"]
            with pytest.raises(ValueError, match="Invalid heavy-atom mapping"):
                api.score.EnergyTensorPlan.from_pose(
                    poses["ubq_a"],
                    source_heavy_to_packed=bound.source_heavy_to_packed + 0.25,
                )
            keys, seeds = list(poses), [5, 11, 17, 23]
            rng = np.random.default_rng(19)
            inputs = [_jitter(store[k], poses[k], rng, 0.015) for k in keys]
            weights = np.array([0.7, -1.3, 0.5, 1.1])
            singles = []
            for k, seed, h in zip(keys, seeds, inputs, strict=True):

                def score_one(xs):
                    return store.score(k, xs[0], seed=seed)

                singles.append(_value_and_grad(mod, dev, score_one, [h]))

            energies = [e.item() for e, _ in singles]
            grads = [g[0] for _, g in singles]
            batch = _value_and_grad(
                mod,
                dev,
                lambda xs: store.score_batch(keys, xs, seed=seeds),
                inputs,
                weights,
            )
            _compare(
                batch, (energies, [g * w for g, w in zip(grads, weights, strict=True)])
            )

            reversed_batch = _value_and_grad(
                mod,
                dev,
                lambda xs: store.score_batch(keys[::-1], xs, seed=seeds[::-1]),
                inputs[::-1],
            )
            _compare(reversed_batch, (energies[::-1], grads[::-1]))

            # Swap VAL 5 in just one replica. The store may cache its rows,
            # but has to choose the permutation from each live set of coordinates.
            pose = poses["ubq_a"]
            val = pose.packed_block_types.active_block_types[
                int(pose.block_type_ind[0, 4])
            ]
            offset = int(pose.block_coord_offset[0, 4])
            ids = tuple(offset + val.atom_to_idx[n] for n in ("CB", "CA", "CG1", "CG2"))
            packed = backend.numpy(bound.source_heavy_to_packed).tolist()
            rows = [packed.index(i) for i in ids]
            x = inputs[0][rows]
            sign = int(np.sign(np.linalg.det(x[1:] - x[0])))
            plan = (api.io.MethylBranch("VAL", ids, sign),)
            swap = np.arange(len(packed))
            swap[rows[2:]] = rows[2:][::-1]
            named = _value_and_grad(
                mod,
                dev,
                lambda xs: store.score_batch(
                    keys[:2] + keys[:1],
                    xs,
                    seed=seeds[:2] + seeds[:1],
                    methyl_branches={keys[0]: plan, keys[1]: ()},
                ),
                [inputs[0], inputs[1], inputs[0][swap]],
            )
            _compare(named, (energies[:2] + energies[:1], grads[:2] + [grads[0][swap]]))

            xs = [backend.array(h) for h in inputs[:2]]
            if backend.framework == "jax":
                b0 = store[keys[0]]
                comp = b0.optimize_hydrogens(
                    b0.complete(xs[0].astype(mod.numpy.float32)), seed=seeds[0]
                )
                live = (
                    comp.astype(mod.numpy.float64)
                    .at[0, b0.source_heavy_to_packed]
                    .set(xs[0])
                )
                scorer = api.beta2016_score_function(
                    device=dev
                ).render_whole_pose_scoring_module(poses[keys[0]].replace(coords=live))
                _close(energies[0], np.asarray(scorer(live))[0])
                with pytest.raises(TypeError, match="eager coordinates"):
                    mod.jit(lambda x: store.score(keys[0], x))(xs[0])
                with pytest.raises(ValueError, match="Nonfinite coordinates"):
                    store.score_batch(keys[:2], [xs[0], xs[1].at[0, 0].set(np.nan)])

            # A rigid translation moves all hydrogens with their parents.
            np.testing.assert_allclose(grads[0].sum(axis=0), 0, atol=1e-4)
            channels = store.score(keys[0], xs[0], seed=seeds[0], sum_terms=False)
            terms = store.score_batch(keys[:2], xs, seed=seeds[:2], sum_terms=False)
            _close(backend.numpy(channels).sum(), energies[0])
            _close(backend.numpy(terms)[0], backend.numpy(channels)[:, 0])
            _close(backend.numpy(terms).sum(axis=1), energies[:2])


@pytest.mark.parametrize("optimize", [False, True])
def test_heavy_gradient_includes_hydrogen_motion(backend, api, device, optimize):
    if backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")
    with backend.double_precision():
        pose = api.pose_stack_from_file(
            UBQ, residue_end=10, device=device, optimize_hydrogens=False
        )
        score = api.score.EnergyTensorPlan.from_pose(
            pose, optimize_hydrogens=optimize
        ).bind(device=device)
        heavy = backend.array(backend.numpy(score.heavy_coords(pose)), np.float64)
        _, grad = backend.scorer_value_and_grad(score, heavy)
        np.testing.assert_allclose(grad.sum(axis=0), 0, atol=1e-4)
        # Probe a smooth branch of the seeded orientation choice.
        assert_fd(
            lambda x: score(x).sum(),
            heavy,
            grad,
            seed=19,
            step=0.005,
            device=device,
            rtol=0.005,
            atol=0.03,
        )


def test_composed_coordinate_gradients(backend, api, device, tmp_path):
    if backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")
    pose = api.pose_stack_from_file(
        UBQ, residue_end=10, device=device, optimize_hydrogens=False
    )
    sfxn = api.beta2016_score_function(device=device)
    score = sfxn.render_whole_pose_scoring_module(pose)
    bound = api.score.EnergyTensorPlan.from_pose(pose, scorer=sfxn).bind(
        dtype=pose.coords.dtype
    )
    builder = api.score.render_leaf_atom_module(pose)
    heavy = pose.coords[0, builder.source_heavy_to_packed]
    opth = api.score.render_opt_h_module(pose, flip_NHQ=False)

    def composed(x):
        return score(opth(builder(x), seed=42))

    expected = backend.scorer_value_and_grad(lambda x: bound(x, seed=42), heavy)

    def check():
        actual = backend.scorer_value_and_grad(composed, heavy)
        for result, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(result, reference, rtol=2e-5, atol=2e-5)

    check()

    def reload(module, name):
        path = tmp_path / name
        module.save(path)
        return api.score.TensorModule.load(path, device="cpu").to(device)

    builder = reload(builder, "leaf.bin")
    opth = reload(opth, "opth.bin")
    score = reload(api.score.render_scoring_module(pose, sfxn), "scorer.bin")
    check()
    with pytest.raises(ValueError, match="layout"):
        score(heavy)
    with pytest.raises(ValueError, match="layout"):
        opth(heavy)
    with pytest.raises(ValueError, match="flip_NHQ"):
        api.score.render_opt_h_module(pose, flip_NHQ=True)


@pytest.mark.parametrize("key", PAIR_LAYOUTS)
def test_individual_pair_module(backend, api, device, default_database, key):
    """A single pair term must work without the fused LJLK + Elec plan."""
    if backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")
    pose = api.pose_stack_from_file(
        UBQ, residue_end=10, device=device, optimize_hydrogens=False
    )
    score = api.ScoreFunction(default_database, device=device)
    for channel in TERM_CHANNELS[key]:
        score.set_weight(api.ScoreType[channel], 1.0)
    live = score.render_whole_pose_scoring_module(pose)
    portable = api.score.render_scoring_module(pose, score)

    def evaluate(module):
        return backend.scorer_value_and_grad(
            lambda x: module(x, sum_terms=False), pose.coords
        )

    for actual, expected in zip(evaluate(portable), evaluate(live), strict=True):
        np.testing.assert_allclose(
            actual, expected, rtol=2e-5, atol=2e-5, equal_nan=False
        )


def test_portable_charge_snapshot(
    backend, api, device, default_database, monkeypatch, tmp_path
):
    if backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")
    pose = api.extended_pose_stack_from_sequences("AAA", device=device)
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.fa_elec, 1.0)
    block = pose.block_type(0, 0)
    charges = {atom.name: 0.0 for atom in block.atoms}
    monkeypatch.setattr(block, "elec_partial_charges", charges, raising=False)

    def evaluate(module):
        return backend.scorer_value_and_grad(module, pose.coords)

    path = tmp_path / "charge.bin"
    api.score.render_scoring_module(pose, score).save(path)
    original = evaluate(score.render_whole_pose_scoring_module(pose))
    charges["CB"] = 0.75
    updated = evaluate(score.render_whole_pose_scoring_module(pose))
    assert not np.allclose(original[0], updated[0])
    saved = api.score.TensorModule.load(path, device=device)
    fresh = api.score.render_scoring_module(pose, score)
    for module, expected in ((saved, original), (fresh, updated)):
        for got, want in zip(evaluate(module), expected, strict=True):
            np.testing.assert_allclose(got, want, rtol=2e-5, atol=2e-5, equal_nan=False)


def test_reference_only_plan_has_zero_gradient(backend, api, device, default_database):
    pose = api.extended_pose_stack_from_sequences("AGA", device=device)
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.ref, 1.0)
    scorer = score.render_whole_pose_scoring_module(pose)
    opth = api.score.render_opt_h_module(pose)
    result, grad = backend.scorer_value_and_grad(opth, pose.coords)
    np.testing.assert_array_equal(result, backend.numpy(pose.coords))
    np.testing.assert_array_equal(grad, np.ones_like(result))
    # Torch also accepts the rendered module. JAX exports from the score function.
    plan = api.score.EnergyTensorPlan.from_pose(
        pose,
        scorer=scorer if backend.framework == "torch" else score,
        optimize_hydrogens=False,
    )
    bound = plan.bind(dtype=pose.coords.dtype, device=device)
    energy, grad = backend.scorer_value_and_grad(bound, bound.heavy_coords(pose))
    np.testing.assert_allclose(
        energy,
        backend.numpy(scorer(pose.coords)),
        rtol=1.3e-6,
        atol=1e-5,
        strict=True,
        equal_nan=False,
    )
    assert np.count_nonzero(grad) == 0


def test_invalid_tensor_records_fail_before_device_transfer(api, device, tmp_path):
    plan = api.score.EnergyTensorPlan
    path = tmp_path / "malformed.bin"
    raw = encode_tensor_record({"x": np.arange(4, dtype=np.int64)})
    compress = zstandard.ZstdCompressor().compress

    # Keep a valid layout but point outside its table of tensors.
    path.write_bytes(compress(raw.replace(b'"tensor":0', b'"tensor":9', 1)))
    with pytest.raises(ValueError, match="Invalid tensor record tag"):
        plan.load(path, device=device)

    # A matching checksum must not hide a truncated compression frame.
    truncated = compress(raw)[:-1]
    path.write_bytes(truncated)
    spec = {
        "file": path.name,
        "bytes": len(truncated),
        "decoded_bytes": len(raw),
        "sha256": hashlib.sha256(truncated).hexdigest(),
    }
    with pytest.raises(ValueError, match="Invalid compressed|Truncated"):
        plan._load_plan(tmp_path, spec, device=device)


def test_unknown_schema_fails_before_loading_tables(backend, tmp_path):
    if backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")
    (tmp_path / "manifest.json").write_text(
        '{"schema": "future", "runtime_id": "test"}'
    )
    with pytest.raises(ValueError, match="schema"):
        backend.api().score.EnergyTensorStore(
            tmp_path, runtime_id="test", device=backend.device
        )


@pytest.mark.cross_backend
def test_na_pose_and_rotamer_records_between_pytorch_and_jax(tmp_path, pytestconfig):
    """Include NA torsions in OptH as well as in the final energy."""
    torch, tm, t_dev, jax, tj, j_dev = both_backends(pytestconfig.getoption("backend"))
    backends = ((torch, tm, t_dev), (jax, tj, j_dev))
    with jax.enable_x64():
        for module, api, device in backends:
            pose = api.pose_stack_from_file(
                DATA / "3zp8.pdb",
                residue_end=5,
                optimize_hydrogens=False,
                device=device,
            )
            plan = api.score.EnergyTensorPlan.from_pose(
                pose, orientation_score=api.beta2016_score_function(device=device)
            )
            state = plan._state
            for record in (state["scoring"], state["packing"]["scoring"]):
                (na,) = [t for t in record["terms"] if t["name"] == "NaTorsion"]
                assert na["arguments"][0] == ("scalar", True)
                assert all(ref[0] == "local" for ref in na["arguments"][1:8])
                assert all(ref[0] == "shared" for ref in na["arguments"][8:-2])
            path = tmp_path / f"{module.__name__}.bin"
            plan.save(path)
            inputs = [_jitter(plan.bind(), pose, np.random.default_rng(42), 0.01)]
            results = []
            for reader, target, dev in backends:
                bound = target.score.EnergyTensorPlan.load(path, device=dev)
                results.append(
                    _value_and_grad(
                        reader, dev, lambda xs: bound(xs[0], seed=9), inputs
                    )
                )
            _compare(*results)
            # A stale record must fail before a backend indexes into the old layout.
            na["arguments"] = na["arguments"][:-1]
            with pytest.raises(ValueError, match="NaTorsion tensor layout"):
                plan.bind()


@pytest.mark.cross_backend
def test_bidirectional_shared_archive_between_pytorch_and_jax(tmp_path, pytestconfig):
    torch, t_api, t_dev, jax, j_api, j_dev = both_backends(
        pytestconfig.getoption("backend")
    )
    import tmol.score
    from tmol_core.runtime import backend_for_device

    with jax.enable_x64():
        assert (
            t_api.score.ScoringTensorParameters().runtime_id
            == j_api.score.ScoringTensorParameters().runtime_id
        )
        rng = np.random.default_rng(101)

        def write(api, device, root):
            poses = _poses(api, device)
            scorer = api.beta2016_score_function(
                api.ParameterDatabase.get_default(), device=device
            )
            scorer.set_options({"soft_rep": True, "ref_weights": {"MET": 4.0}})
            # Include backbone torsions that the default OptH scorer omits.
            api.score.EnergyTensorPlan.from_pose(
                poses["ubq"],
                scorer=scorer,
                orientation_score=api.beta2016_score_function(device=device),
            ).save(root / "ubq.bin")
            api.score.EnergyTensorStore.from_poses(root, poses)
            api.score.render_leaf_atom_module(poses["ubq"]).save(root / "leaf.bin")
            api.score.render_opt_h_module(poses["ubq"]).save(root / "opth.bin")
            api.score.render_scoring_module(poses["ubq"], scorer).save(
                root / "score.bin"
            )
            return poses

        torch_root, jax_root = tmp_path / "torch", tmp_path / "jax"
        poses = write(t_api, t_dev, torch_root)
        keys = list(poses)
        with t_api.score.EnergyTensorStore(torch_root, device=t_dev) as store:
            single = [_jitter(store["ubq"], poses["ubq"], rng, 0.01)]
            batch = [_jitter(store[k], poses[k], rng, 0.008) for k in keys]

        def read(api, module, device, root):
            bound = api.score.EnergyTensorPlan.load(root / "ubq.bin", device=device)
            one = _value_and_grad(
                module, device, lambda xs: bound(xs[0], seed=9), single
            )
            builder, opth, score = (
                api.score.TensorModule.load(root / name, device=device)
                for name in ("leaf.bin", "opth.bin", "score.bin")
            )
            staged = _value_and_grad(
                module,
                device,
                lambda xs: score(opth(builder(xs[0]), seed=9)),
                [single[0].astype(np.float32)],
            )
            with api.score.EnergyTensorStore(root, device=device) as store:

                def score(xs):
                    return store.score_batch(keys, xs, seed=7)

                many = _value_and_grad(module, device, score, batch)
                backend = backend_for_device(device)
                xs = [backend.from_numpy(x, device=device) for x in batch]
                _close(backend.to_numpy(score(xs)), many[0])
                terms = store.score_batch(keys, xs, seed=7, sum_terms=False)
                _close(backend.to_numpy(terms).sum(axis=1), many[0])
            return one, many, staged

        one, many, staged = read(t_api, torch, t_dev, torch_root)
        with tmol.use_backend("jax") as ns:
            assert (
                tmol.get_backend(tmol.active_backend()).score.EnergyTensorStore
                is j_api.score.EnergyTensorStore
            )
            assert ns.score.EnergyTensorStore is j_api.score.EnergyTensorStore
            j_one, j_many, j_staged = read(ns, jax, j_dev, torch_root)
            _compare(j_one, one)
            _compare(j_many, many)

        write(j_api, j_dev, jax_root)
        t_one, t_many, t_staged = read(t_api, torch, t_dev, jax_root)
        _compare(t_one, one)
        _compare(t_many, many)
        for actual in (j_staged, t_staged):
            np.testing.assert_allclose(actual[0], staged[0], rtol=2e-5, atol=1e-4)
            np.testing.assert_allclose(actual[1], staged[1], rtol=2e-5, atol=1e-4)
