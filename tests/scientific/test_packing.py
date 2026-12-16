"""Parametrized packing, sparse rotamer scoring, streaming IG, and annealing tests."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest

from .molecules import DOMAIN_CASES, fragment_fixture

DATA = Path(__file__).resolve().parents[2] / "tmol/tests/data"


def _independent_annealer_tables(counts, baseline=5.0):
    n_res, n_rots = len(counts), sum(counts)
    oneb_off = np.zeros((2, n_res), np.int32)
    oneb_off[1] = np.cumsum([0, *counts[:-1]], dtype=np.int32)
    e1b = np.full((n_rots,), baseline, np.float32)
    for r, c in enumerate(counts):
        if c > 1:
            e1b[oneb_off[1, r] + 1 : oneb_off[1, r] + c] += 10.0
    return (
        np.array([0, n_res], np.int32),
        np.array([0, n_rots], np.int32),
        np.array([0, 0], np.int32),
        np.array([[0] * n_res, counts], np.int32),
        oneb_off,
        np.repeat(np.arange(n_res, dtype=np.int32), counts),
        np.zeros((2 * n_res + 1,), np.int64),
        np.zeros((0,), np.int32),
        np.zeros((0,), np.int64),
        np.zeros((0,), np.int64),
        e1b,
        np.zeros((0,), np.float32),
    )


@pytest.mark.parametrize("counts", ([0, 0], [2, 3]))
def test_annealer_determinism_and_empty_pose(backend, counts):
    """Verify CPU/CUDA annealer determinism, seed reproducibility, and empty-pose handling."""
    if backend.framework != "jax":
        pytest.skip("JAX native annealer contract")
    import jax
    from tmol_jax._ffi import encode_i64
    from tmol_jax.pack.annealing import anneal_cpu, anneal_cuda, cuda_phase_seeds

    tables = _independent_annealer_tables(counts)
    with backend.device_ctx():
        args = tuple(
            jax.device_put(encode_i64(a) if a.dtype == np.int64 else a, backend.device)
            for a in tables
        )
        if backend.requested_device == "cuda":
            seeds = jax.device_put(cuda_phase_seeds(42, 0), backend.device)
            max_rot = int(tables[1].max(initial=0))

            def run():
                return anneal_cuda(
                    *args,
                    chunk_size=2,
                    phase_seeds=seeds,
                    max_rotamers=max_rot,
                    n_trajectories=16,
                )

        else:

            def run():
                return anneal_cpu(*args, chunk_size=2, n_trajectories=16, seed=42)

        s1, c1 = run()
        s2, c2 = run()
    np.testing.assert_array_equal(np.asarray(s1), np.asarray(s2))
    np.testing.assert_array_equal(np.asarray(c1), np.asarray(c2))
    np.testing.assert_array_equal(np.asarray(s1)[0], 0.0)
    np.testing.assert_allclose(
        np.asarray(s1)[1], 5.0 * sum(c > 0 for c in counts), atol=1e-5
    )


def _repack_task(backend, pose, sfxn, *, bump=False):
    mod = backend.api()
    if backend.framework == "torch":
        from tmol.pack import (
            IncludeCurrentSampler,
            create_dunbrack_sampler_from_database,
        )

        task = mod.PackerTask(pose, mod.PackerPalette())
        task.restrict_to_repacking()
        task.add_conformer_sampler(IncludeCurrentSampler())
        task.add_conformer_sampler(
            create_dunbrack_sampler_from_database(sfxn.param_db, device=backend.device)
        )
        if bump:
            task.or_bump_check(True)
        return task
    from tmol_jax.pack import (
        DunbrackChiSampler,
        IncludeCurrentSampler,
        NaChiRotamerSampler,
        PackerPalette,
        PackerTask,
    )

    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    task.add_conformer_sampler(DunbrackChiSampler.from_database(sfxn.param_db))
    task.add_conformer_sampler(NaChiRotamerSampler.from_database(sfxn.param_db))
    if bump:
        task.or_bump_check(True)
    return task


def test_na_sampling_pucker_matches_scoring(backend):
    """Match small and large selections, masking absent atoms before the gather."""
    from tmol_core.pack.na_sampling import na_sampling_pucker
    from tmol_core.runtime import get_runtime
    from tmol_core.scoring.na_torsion_reference import pucker_weights

    be = get_runtime(backend.framework)
    xyz = np.random.default_rng(42).standard_normal((512, 5, 3)).astype(np.float32)
    expected = pucker_weights(xyz, 0.05).argmax(-1)
    indices = np.arange(xyz.shape[0] * 5).reshape(-1, 5)
    indices[2, 0] = -1
    expected[2] = -1
    coords = be.from_numpy(xyz.reshape(-1, 3), device=backend.device)
    for count in (24, len(indices)):
        rings = indices[:count]
        if count == len(indices):
            rings = be.from_numpy(rings, device=backend.device)
        actual = na_sampling_pucker(coords, rings, rings >= 0, 0.05)
        np.testing.assert_array_equal(actual, expected[:count])


def test_rotamer_scoring_matches_whole_pose_and_imposition_ad(backend):
    """Verify sparse rotamer scoring matches whole-pose beta2016 and imposition AD is finite."""
    if backend.framework != "jax":
        pytest.skip("JAX rotamer scorer & imposition AD contract")
    import jax
    import jax.numpy as jnp
    from tmol_jax.pack import IncludeCurrentSampler, PackerPalette, PackerTask
    from tmol_jax.pack.imposition import prepare_pose_imposition
    from tmol_jax.pack.interaction_graph import build_interaction_graph
    from tmol_jax.pack.rotamers import build_rotamers

    backend.molecule(DOMAIN_CASES["mixed_batch"], terms=())
    backend.use_beta2016()
    pose, sfxn = backend.pose, backend.score_function
    with backend.device_ctx():
        task = PackerTask(pose, PackerPalette())
        task.restrict_to_repacking()
        task.add_conformer_sampler(IncludeCurrentSampler())
        _, rotamers = build_rotamers(pose, task)
        vals, idx = sfxn.render_rotamer_scoring_module(pose, rotamers)(rotamers.coords)
        assert np.isfinite(np.asarray(vals)).all()
        wp = np.asarray(sfxn.render_whole_pose_scoring_module(pose)(pose.coords))
        np.testing.assert_allclose(
            np.bincount(
                np.asarray(idx[0]), weights=np.asarray(vals), minlength=pose.n_poses
            ),
            wp,
            rtol=2e-4,
            atol=5e-3,
        )

        graph = build_interaction_graph(rotamers, vals, idx, chunk_size=16)
        plan = prepare_pose_imposition(
            pose,
            rotamers,
            graph["retained"],
            jnp.zeros(
                (pose.n_poses, 1, graph["retained"]["block_rotamer_counts"].shape[1]),
                jnp.int32,
            ),
        )
        val, grad = jax.value_and_grad(
            lambda c: sfxn.render_whole_pose_scoring_module(pose)(
                plan.coordinates(c)
            ).sum()
        )(rotamers.coords)
        assert np.isfinite(float(val)) and np.isfinite(np.asarray(grad)).all()


@pytest.mark.parametrize(
    "name,bump,soft_rep",
    [
        ("ligand", False, False),
        ("connected_noncanonical", False, False),
        ("d_peptide", False, False),
        ("dna", False, False),
        ("mixed_batch", False, False),
        ("mixed_batch", True, False),
        ("d_peptide", False, True),
    ],
)
def test_end_to_end_packing_and_streaming_ig(
    backend, monkeypatch, name, bump, soft_rep
):
    """Verify pack_rotamers across diverse molecules, bump-check, soft_rep, and streaming IG."""
    backend.molecule(DOMAIN_CASES[name], terms=())
    backend.use_beta2016()
    sfxn, mod = backend.score_function, backend.api()
    if soft_rep:
        sfxn.set_options({"soft_rep": True})
    with backend.device_ctx():
        task = _repack_task(backend, backend.pose, sfxn, bump=bump)
        packed = mod.pack_rotamers(
            backend.pose,
            sfxn,
            task,
            **({"seed": 19} if backend.framework == "jax" else {}),
        )
        assert np.isfinite(
            backend.numpy(sfxn.render_whole_pose_scoring_module(packed)(packed.coords))
        ).all()
        if backend.framework != "jax" or name != "mixed_batch":
            return

        from tmol_jax.pack import packing

        if bump:
            monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", "1")
            pose = backend.pose
            with patch.object(
                type(pose),
                "_select_poses",
                autospec=True,
                side_effect=type(pose)._select_poses,
            ) as select:
                chunked = mod.pack_rotamers(pose, sfxn, task, seed=19)
            assert (
                sum(call.args[0] is pose for call in select.call_args_list)
                == pose.n_poses
            )
            np.testing.assert_array_equal(chunked.block_type_ind, packed.block_type_ind)
            assert np.isfinite(np.asarray(chunked.coords)).all()
            return

        stream = Mock(wraps=packing.streaming_interaction_graph)
        monkeypatch.setattr(packing, "streaming_interaction_graph", stream)
        monkeypatch.setattr(packing, "should_stream_interaction_graph", lambda *_: True)
        monkeypatch.setattr(packing, "use_complete_table", lambda *_: False)
        streamed = mod.pack_rotamers(backend.pose, sfxn, task, seed=19)
        stream.assert_called_once()
        assert np.isfinite(
            np.asarray(sfxn.render_whole_pose_scoring_module(streamed)(streamed.coords))
        ).all()


def test_repack_metal_and_fragment_complexes(backend):
    """Verify packing on metal + fragmented complexes."""
    if backend.framework != "jax":
        pytest.skip("JAX metal + fragment repack check")
    import tmol_jax as tj

    with backend.device_ctx():
        zn, zctx = tj.pose_stack_from_file(
            str(DATA / "metal_fixtures/zn_tetrahedral_3ks3.cif.zst"),
            prepare_ligands=True,
            return_context=True,
        )
        zsfxn = tj.beta2016_score_function(zctx.parameter_database)
        e0 = float(zsfxn.render_whole_pose_scoring_module(zn)(zn.coords).sum())
        zp = tj.pack_rotamers(zn, zsfxn, _repack_task(backend, zn, zsfxn), seed=7)
        e1 = float(zsfxn.render_whole_pose_scoring_module(zp)(zp.coords).sum())
        assert np.isfinite(e0) and np.isfinite(e1) and e1 <= e0 + 1.0

        _, annotated, params = fragment_fixture()
        fp, fctx = tj.pose_stack_from_atom_array(
            annotated,
            ligand_params_files=[str(params)],
            prepare_ligands=True,
            return_context=True,
        )
        assert fp.split_block_mapping is not None
        fsfxn = tj.beta2016_score_function(fctx.parameter_database)
        fp_out = tj.pack_rotamers(fp, fsfxn, _repack_task(backend, fp, fsfxn), seed=7)
        assert np.isfinite(
            float(fsfxn.render_whole_pose_scoring_module(fp_out)(fp_out.coords).sum())
        )


def test_fallback_covers_physical_blocks_across_design_choices(backend):
    from tmol_core.pack.samplers import IncludeCurrentSampler
    from tmol_core.pack.task import PackerTask, SetPackerTask

    with backend.device_ctx():
        pose = backend.api().pose_stack_from_file(
            str(DATA / "pdb/1ubq.pdb"),
            residue_end=6,
            optimize_hydrogens=False,
            device=backend.device,
        )
        task = PackerTask(pose)
        (fallback,) = task.conformer_samplers
        current = IncludeCurrentSampler()
        task.add_conformer_sampler(current)
        sites = np.arange(6)[None, :]
        task.disable_packing_by_block_mask(sites == 1)
        task.disable_sampler_by_block_mask(current, sites == 2)
        task.disable_sampler_by_block_mask(fallback, (sites == 2) | (sites == 3))
        snap = SetPackerTask.from_packer_task(task)
        blocks = backend.numpy(snap.cons_bt_block)
        original = (
            backend.numpy(snap.cons_bt_block_type)
            == backend.numpy(pose.block_type_ind)[0, blocks]
        )
        counts, rows, _ = current.create_samples_for_poses(pose, snap)
        np.testing.assert_array_equal(blocks[backend.numpy(rows)], [0, 3, 4, 5])

        # A different identity already covers block 0. Blocks 1 and 2 are
        # fixed, 3 disables fallback only, and 4 has no successful samples.
        built = np.zeros(counts.shape, dtype=np.int32)
        built[np.flatnonzero((blocks == 0) & ~original)[0]] = 2
        built[(blocks == 5) & original] = 1
        counts, rows, _ = fallback.create_samples_for_poses(
            pose, snap, built_rotamer_counts=built
        )
        expected = original & np.isin(blocks, [1, 2, 4])
        np.testing.assert_array_equal(backend.numpy(counts), expected)
        np.testing.assert_array_equal(backend.numpy(rows), np.flatnonzero(expected))
        with pytest.raises(ValueError, match="one row"):
            fallback.create_samples_for_poses(
                pose, snap, built_rotamer_counts=built[1:]
            )


def test_jax_copy_plan_refreshes_changed_sampler_metadata(backend):
    if backend.framework != "jax":
        pytest.skip("JAX sampler metadata contract")
    import attr
    from tmol_jax.pack import DunbrackChiSampler, prepare_atom_copy_plan

    api = backend.api()
    with backend.device_ctx():
        pose = api.pose_stack_from_file(
            str(DATA / "pdb/1ubq.pdb"),
            residue_end=6,
            optimize_hydrogens=False,
            device=backend.device,
        )
        sampler = DunbrackChiSampler.from_database(api.ParameterDatabase.get_default())
        pbt = pose.packed_block_types
        original = prepare_atom_copy_plan(pbt, [sampler])
        residue = pbt.active_block_types[0]
        annotation = residue.mc_fingerprints
        assert prepare_atom_copy_plan(pbt, [sampler]) is original
        assert residue.mc_fingerprints is annotation
        sampler.metadata = attr.evolve(sampler.metadata, library_indices={})
        updated = prepare_atom_copy_plan(pbt, [sampler])
        assert residue.mc_fingerprints is not annotation
        assert updated is not original


def test_packer_task_mutation_isolation(backend):
    """Mutating a PackerTask after building rotamers must not corrupt prior snapshots."""
    mod = backend.api()
    with backend.device_ctx():
        pose = mod.pose_stack_from_file(
            str(DATA / "pdb/1ubq.pdb"),
            residue_start=0,
            residue_end=6,
            device=backend.device,
        )
        sfxn = mod.beta2016_score_function(device=backend.device)
        task = _repack_task(backend, pose, sfxn)
        from tmol_core.pack.task import SetPackerTask

        snap = SetPackerTask.from_packer_task(task)
        allowed_before = backend.numpy(snap.per_block_is_block_type_allowed).copy()
        n_samplers = len(snap.conformer_samplers)
        mask = np.zeros(pose.block_type_ind.shape, dtype=bool)
        mask[0, 1] = True
        if backend.framework == "torch":
            from tmol.pack.rotamer._build_rotamers import build_rotamers

            poses_before, rotamers = build_rotamers(pose, snap, sfxn.param_db.chemical)
            n_rots = int(rotamers.coords.shape[1])
            task.per_block_is_block_type_allowed[0, 1] = False
            task.conformer_samplers.clear()
            np.testing.assert_array_equal(
                backend.numpy(snap.per_block_is_block_type_allowed), allowed_before
            )
            assert len(snap.conformer_samplers) == n_samplers
            assert int(rotamers.coords.shape[1]) == n_rots
            assert poses_before.n_poses == pose.n_poses
        else:
            from tmol_jax.pack.rotamers import build_rotamers

            _, rotamers = build_rotamers(pose, task)
            n_rots = int(rotamers.coords.shape[1])
            task.disable_packing_by_block_mask(mask)
            task.conformer_samplers.clear()
            np.testing.assert_array_equal(
                backend.numpy(snap.per_block_is_block_type_allowed), allowed_before
            )
            assert len(snap.conformer_samplers) == n_samplers
            assert int(rotamers.coords.shape[1]) == n_rots


def test_jax_wide_graph_energy_buffer_beyond_int32_bytes(backend):
    """Cast a >2 GiB byte buffer whose energy-element extent fits int32."""
    if backend.framework != "jax" or backend.requested_device != "cuda":
        pytest.skip("large native JAX CUDA accumulation buffer regression")
    import jax
    import jax.numpy as jnp

    from tmol_jax._dlpack import dlpack_stream_ig

    stats = backend.device.memory_stats() or {}
    if stats.get("bytes_limit", 0) < 8 * 1024**3:
        pytest.skip("requires at least 8 GiB of device memory")
    n_values = np.iinfo(np.int32).max // 8 + 1
    with backend.device_ctx():
        wide = jnp.zeros((n_values, 8), dtype=jnp.uint8)
        values = np.array([1.25, -2.5, 0.75], np.float64).view(np.uint8).reshape(3, 8)
        wide = wide.at[jnp.array([0, 1, n_values - 1])].set(values)
        bg, one, two = dlpack_stream_ig(
            7, (wide,), n_outputs=3, iattrs=(1, 1, n_values - 2)
        )
        jax.block_until_ready((bg, one, two))
        np.testing.assert_array_equal(np.asarray(bg), [1.25])
        np.testing.assert_array_equal(np.asarray(one), [-2.5])
        assert two.shape == (n_values - 2,)
        assert float(two[-1]) == 0.75
        assert int(jnp.count_nonzero(two)) == 1


def test_rotamer_candidate_order_across_pages(backend):
    """Sparse hits across two full warps, a tail, lockstep and an absent site."""
    sizes = [3, 65, 35, 0]
    starts = np.cumsum([0, *sizes[:-1]], dtype=np.int32)
    sites = np.zeros((1, 4, 4), np.float32)
    sites[:, :, 3] = 5
    spheres = np.zeros((sum(sizes), 4), np.float32)
    spheres[:, 0] = np.arange(len(spheres)) % 5
    groups = [0, -1, 0, -1]
    inputs = (
        sites,
        np.array([[0, 0, 0, -1]], np.int32),
        np.array([sizes], np.int32),
        starts[None, :],
        spheres,
        np.array([groups], np.int32),
    )
    expected = []
    for a, b in zip(*np.triu_indices(len(sizes))):
        for i in range(sizes[a]):
            for j in range(sizes[b]):
                x, y = starts[a] + i, starts[b] + j
                if a == b or groups[a] == groups[b] >= 0:
                    hit = i == j
                else:
                    hit = abs(spheres[x, 0] - spheres[y, 0]) < 2
                if hit:
                    expected.append((0, x, y))

    if backend.framework == "torch":
        from tmol.score.hbond.potentials._compiled import _hbond_rotamer_dispatch_page

        args = [
            backend.module.as_tensor(x, device=backend.requested_device) for x in inputs
        ]

        def page(first, stop):
            return _hbond_rotamer_dispatch_page(
                args[1], args[0], *args[2:], 2.0, first, stop
            )

    else:
        from tmol_jax._dlpack import dlpack_rotamer_candidates

        args = backend.module.device_put(inputs, backend.device)

        def page(first, stop):
            return dlpack_rotamer_candidates(
                1, args, n_outputs=1, iattrs=(first, stop - first, 1), fattrs=(2.0,)
            )[0]

    pages = [backend.numpy(page(i, j)) for i, j in [(0, 2), (2, 7), (7, 10)]]
    np.testing.assert_array_equal(np.concatenate(pages, axis=1).T, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_jax_sparse_join(backend, dtype):
    if backend.framework != "jax":
        pytest.skip("JAX eager sparse table assembly")
    from tmol_jax._dlpack import dlpack_stream_ig

    if dtype == np.float64 and not backend.module.config.x64_enabled:
        pytest.skip("JAX x64 disabled")
    values = np.arange(7, dtype=dtype)
    indices = np.arange(21, dtype=np.int32).reshape(3, 7)
    pages = tuple(
        np.ascontiguousarray(part)
        for array in (values, indices)
        for part in np.split(array, [2, 2], axis=-1)
    )
    inputs = backend.module.device_put(pages, backend.device)
    result = dlpack_stream_ig(8, inputs, n_outputs=2)
    for actual, expected in zip(result, (values, indices), strict=True):
        np.testing.assert_array_equal(np.asarray(actual), expected)
        assert actual.dtype == expected.dtype
    with pytest.raises(ValueError):
        dlpack_stream_ig(8, (inputs[0], inputs[-1]), n_outputs=2)


def test_jax_candidate_page_bounds(backend):
    if backend.framework != "jax":
        pytest.skip("JAX eager candidate pages")
    from tmol_jax._dlpack import dlpack_rotamer_candidates

    ids = np.arange(21, dtype=np.int32).reshape(3, 7)
    operands = (backend.module.device_put(ids, backend.device),)

    def page(start, count):
        return dlpack_rotamer_candidates(
            5, operands, n_outputs=1, iattrs=(start, count)
        )[0]

    np.testing.assert_array_equal(np.asarray(page(2, 5)), ids[:, 2:])
    for start, count in [(-1, 3), (1, -1), (5, 3)]:
        with pytest.raises(ValueError, match="page bounds"):
            page(start, count)
