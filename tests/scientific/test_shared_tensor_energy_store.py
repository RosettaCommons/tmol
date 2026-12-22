"""Fixed-topology scoring contracts for both frontends."""

import json

import numpy as np
import pytest
import zstandard

from tests.data import DATA
from tmol_core.scoring.channels import NATIVE_SCORES, TERM_CHANNELS
from tmol_core.scoring.tensor_energy import encode_tensor_record
from .execution import Execution, assert_fd
from .molecules import DISULFIDE_CASES, DOMAIN_CASES, METAL_CASES
from .pose import pdb_fragment


@pytest.fixture(autouse=True)
def tensor_backend(backend):
    if backend and backend.requested_device == "mps":
        pytest.skip("Tensor energy plans support CPU and CUDA")


@pytest.fixture
def pose(ubiquitin):
    return ubiquitin(10)


def _compare(actual, expected, *, rtol=2e-5, atol=2e-5):
    for got, want in zip(actual, expected, strict=True):
        np.testing.assert_allclose(got, want, rtol=rtol, atol=atol, equal_nan=False)


def test_context_frame_degenerate_anchors(backend):
    from tmol_core.io.context import context_frame_xyz

    points = backend.array([[0, 0, 0], [1, 0, 0], [1, 0, 0]], np.float32)

    def place(x):
        return context_frame_xyz(x, (0, 1, 2), 1.0, 1.2, 0.4, backend.xp)

    xyz, grad = backend.scorer_value_and_grad(place, points)
    np.testing.assert_array_equal(xyz, backend.numpy(points)[2])
    assert np.isfinite(grad).all()


def _padded(rows):
    width = max(map(len, rows))
    return np.stack([np.pad(x, ((0, width - len(x)), (0, 0))) for x in rows])


def test_batch_matches_single_poses(backend, api, device, tmp_path, pose, dna_pdb):
    store = api.score.EnergyTensorStore
    poses = {
        "ubq": pose,
        "dna": pdb_fragment(api, dna_pdb, device, 4),
        "ss": pdb_fragment(api, DATA / "pdb/bysize_015_res_1lu6.pdb", device),
    }
    for i, (key, p) in enumerate(poses.items()):
        with store.writer(
            tmp_path,
            shard_index=i,
            shard_count=len(poses),
            manifest_extra={"split": "train"},
        ) as writer:
            writer.add_pose(key, p, optimize_hydrogens=key != "dna")
    seal = store.seal(tmp_path, sqlite_threshold=1)
    assert seal["split"] == "train"
    assert seal["rows_sqlite"]["count"] == len(poses)
    with store.writer(tmp_path) as writer:
        with pytest.raises(ValueError, match="record fields"):
            writer.update_metadata("ubq", {"n_heavy": -1})
        assert store.seal(tmp_path, sqlite_threshold=1) == seal
        writer.update_metadata("ubq", {"revision": 2})
    with pytest.raises(ValueError, match="changed after sealing"):
        store(tmp_path, device=device)
    store.seal(tmp_path, sqlite_threshold=1)

    with (
        backend.double_precision(),
        store(tmp_path, device=device, prefetch_workers=2, cuda_streams=4) as dataset,
    ):
        assert dataset.metadata("ubq")["revision"] == 2
        keys = ["dna", "ubq", "ss", "ubq"]
        dataset.prefetch(keys)
        seeds = [5, 11, 17, 23]
        weights = np.array([0.7, -1.3, 0.5, 1.1])
        rng = np.random.default_rng(19)
        inputs, values, grads = [], [], []
        for k, seed in zip(keys, seeds, strict=True):
            x = backend.numpy(dataset[k].heavy_coords(poses[k]))
            h = x + rng.normal(0, 0.015, x.shape)
            e, g = backend.scorer_value_and_grad(
                lambda v: dataset.score(k, v, seed=seed), backend.array(h)
            )
            inputs.append(h)
            values.append(e.item())
            grads.append(g)

        assert dataset.stats()["loads"] == len(poses)
        # Only the active subset anneals. Repeated keys still need their own seeds.
        xs = backend.array(_padded(inputs))

        def batch(x):
            return dataset.score_batch(keys, x, seed=seeds)

        def reversed_batch(x):
            rows = [v[: len(h)] for v, h in zip(x, inputs, strict=True)]
            return dataset.score_batch(keys[::-1], rows[::-1], seed=seeds[::-1])

        if backend.framework == "jax":
            # A rejected first trace must leave cached plans usable for gradients.
            dataset.clear_cache()
            with pytest.raises(TypeError, match="eager coordinates"):
                backend.module.jit(batch)(xs)

        for fn, order in ((batch, 1), (reversed_batch, -1)):
            w = backend.array(weights[::order].copy())
            result = backend.scorer_value_and_grad(fn, xs, weights=w)
            expected = _padded(grads) * weights[:, None, None]
            _compare(result, (values[::order], expected), rtol=1e-5, atol=1e-8)

        terms = dataset(keys, xs, seed=seeds, sum_terms=False)
        np.testing.assert_allclose(
            backend.numpy(terms).sum(axis=1), values, atol=1e-8, rtol=1e-5
        )
        with pytest.raises(ValueError, match="Padded heavy_coords"):
            dataset(keys, xs[..., :2])
        with pytest.raises(TypeError, match="store.score"):
            dataset(keys[0], xs)
        if backend.framework == "jax":
            with pytest.raises(ValueError, match="Nonfinite coordinates"):
                dataset(keys, xs.at[1, 0].set(np.nan))


def test_acquired_weights_do_not_change_store_scores(
    backend, api, device, tmp_path, default_database, pose
):
    store = api.score.EnergyTensorStore
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.fa_elec, 1.0)
    with store.writer(tmp_path) as writer:
        writer.add_pose("a", pose, scorer=score, optimize_hydrogens=False)
    store.seal(tmp_path)
    with store(tmp_path, device=device) as dataset:
        first = dataset["a"]
        h = first.heavy_coords(pose)
        expected = backend.numpy(dataset.score("a", h))
        assert expected.item() != 0
        local = dataset.acquire_batch(["a"])["a"]
        assert local is not first
        if backend.framework == "torch":
            local.scorer.weights.zero_()
            np.testing.assert_array_equal(backend.numpy(local(h)), 0)
        else:
            # JAX binds the same fixed weights into both fused and per-term scoring.
            with pytest.raises(AttributeError, match="weights"):
                local.scorer.weights = local.scorer.weights * 0
        np.testing.assert_allclose(backend.numpy(dataset(["a"], [h])), expected)
        assert dataset.stats()["loads"] == 1
    # Closing the store releases its references, including the cached scorer.
    np.testing.assert_allclose(backend.numpy(first(h)), expected)


def test_rejected_plan_releases_new_parameter_tables(
    api, device, tmp_path, default_database, pose
):
    store = api.score.EnergyTensorStore
    with store.writer(tmp_path) as writer:
        for key in ("hbond", "dunbrack_rot"):
            score = api.ScoreFunction(default_database, device=device)
            score.set_weight(api.ScoreType[key], 1.0)
            writer.add_pose(key, pose, scorer=score, optimize_hydrogens=False)
    store.seal(tmp_path)
    with store(tmp_path, device=device, max_cached_gpu_bytes=0) as dataset:
        first = dataset["hbond"]
        # Allow reuse of existing tables, but no additional conversions.
        used = dataset.parameters.nbytes
        dataset.max_parameter_bytes = used
        with pytest.raises(ValueError, match="max_parameter_bytes"):
            dataset["dunbrack_rot"]
        assert dataset.parameters.nbytes == used
        assert dataset["hbond"].n_heavy == first.n_heavy


def test_batch_diagnostics_require_matching_channels(
    backend, api, device, tmp_path, default_database, pose
):
    store = api.score.EnergyTensorStore
    with store.writer(tmp_path) as writer:
        for key in ("ref", "fa_elec", "fa_lk"):
            score = api.ScoreFunction(default_database, device=device)
            score.set_weight(api.ScoreType[key], 1.0)
            writer.add_pose(key, pose, scorer=score, optimize_hydrogens=False)
    store.seal(tmp_path)
    with store(tmp_path, device=device) as dataset:
        h = dataset["ref"].heavy_coords(pose)
        # Ref and Elec each occupy one column, but the column means different things.
        for key in ("fa_elec", "fa_lk"):
            keys = ["ref", key]
            expected = [backend.numpy(dataset.score(k, h)).item() for k in keys]
            np.testing.assert_allclose(backend.numpy(dataset(keys, [h, h])), expected)
            with pytest.raises(ValueError, match="score channels"):
                dataset(keys, [h, h], sum_terms=False)


def test_leaf_source_order_accepts_integer_indices(api, backend, pose):
    render = api.score.render_leaf_atom_module
    builder = render(pose)
    ids = builder.source_heavy_to_packed
    reverse = backend.array(backend.numpy(ids)[::-1].copy(), np.int32)
    rebuilt = render(pose, reverse)(pose.coords[0, reverse])
    backend.assert_close(rebuilt, builder(pose.coords[0, ids]))
    with pytest.raises(ValueError, match="heavy-atom mapping"):
        render(pose, backend.array(backend.numpy(ids), np.float32))


def test_overwrite_updates_a_flat_record(api, device, tmp_path, pose):
    store = api.score.EnergyTensorStore
    with store.writer(tmp_path) as writer:
        writer.add_pose("example", pose, optimize_hydrogens=False)
        # Older stores kept rows and records directly under their directories.
        for folder in ("rows", "records"):
            (path,) = (tmp_path / folder).glob("*/*")
            path.rename(path.parent.parent / path.name)

        updated = writer.add_pose("example", pose, overwrite=True)
        assert writer.read_row("example") == updated

    store.seal(tmp_path)
    with store(tmp_path, device=device) as dataset:
        assert dataset["example"]._opth is not None


def test_writer_distinguishes_a_key_from_its_storage_name(api, tmp_path, pose):
    with api.score.EnergyTensorStore.writer(tmp_path) as writer:
        original = writer.add_pose("example", pose, optimize_hydrogens=False)
        alias = original["digest"]
        assert alias not in writer
        with pytest.raises(FileNotFoundError):
            writer.update_metadata(alias, {"split": "test"})
        for overwrite in (False, True):
            with pytest.raises(ValueError, match="Key digest collision"):
                writer.add_pose(alias, pose, overwrite=overwrite)
        assert writer.read_row("example") == original


def test_overlapping_writers_keep_each_others_parameters(
    backend, api, device, default_database, tmp_path, pose
):
    store = api.score.EnergyTensorStore
    score = api.ScoreFunction(default_database, device=device)
    expected = {}
    with store.writer(tmp_path) as first, store.writer(tmp_path) as second:
        # Both handles start with an empty shard. Alternate new weight tables.
        for i, writer in enumerate((first, second, first), 1):
            score.set_weight(api.ScoreType.ref, float(i))
            writer.add_pose(str(i), pose, scorer=score, optimize_hydrogens=False)
            live = score.render_whole_pose_scoring_module(pose)
            expected[str(i)] = backend.numpy(live(pose.coords))
    store.seal(tmp_path)
    with store(tmp_path, device=device) as dataset:
        for key, value in expected.items():
            bound = dataset[key]
            np.testing.assert_allclose(
                backend.numpy(bound(bound.heavy_coords(pose))), value, rtol=2e-6
            )


def test_resumed_writer_preserves_metadata(
    api, device, default_database, tmp_path, pose
):
    store = api.score.EnergyTensorStore
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.ref, 1.0)
    with store.writer(tmp_path) as writer:
        original = writer.add_pose(
            "example", pose, scorer=score, optimize_hydrogens=False
        )
    store.seal(tmp_path)
    tagged = store.seal(tmp_path, manifest_extra={"revision": None})
    assert tagged["revision"] is None
    with store.writer(tmp_path, manifest_extra={"split": "train"}) as writer:
        assert "example" in writer
    with pytest.raises(ValueError, match="manifest_extra.*split"):
        store.writer(tmp_path, manifest_extra={"split": "test"})
    updated = store.seal(tmp_path)
    assert updated["split"] == "train" and updated["revision"] is None

    # A rejected overwrite must not add the default scorer's tables to this shard.
    with store.writer(tmp_path) as writer:
        before = writer.parameters.nbytes
        with pytest.raises(TypeError, match="JSON"):
            writer.add_pose(
                "example", pose, metadata={"path": tmp_path}, overwrite=True
            )
        assert writer.parameters.nbytes == before
        assert writer.read_row("example") == original
        with pytest.raises(TypeError, match="JSON"):
            writer.update_metadata("example", {"path": tmp_path})
        with pytest.raises(ValueError, match="JSON"):
            writer.update_metadata("example", {"score": float("nan")})
    with pytest.raises(TypeError, match="JSON"):
        store.seal(tmp_path, manifest_extra={"path": tmp_path})
    with store(tmp_path, device=device) as dataset:
        assert dataset.manifest == updated
        assert dataset.metadata("example") == original


@pytest.mark.parametrize(
    "stem", ["sf4_ferredoxin_2fdn", "feo_myohemerythrin_2mhr", "cua_ba3_2cua"]
)
def test_cluster_virtuals_follow_their_anchors(api, backend, metal_fixture, stem):
    from tmol_core.chemical import _is_metal_cluster

    pose, _ = metal_fixture(stem)
    builder = api.score.render_leaf_atom_module(pose)
    ids = builder.source_heavy_to_packed
    virtual = [
        int(pose.block_coord_offset[0, r]) + bt.atom_to_idx[name]
        for r in range(pose.max_n_blocks)
        if _is_metal_cluster(bt := pose.block_type(0, r))
        for name in bt.properties.virtual
    ]
    assert virtual and set(virtual).isdisjoint(backend.numpy(ids))
    heavy = pose.coords[0, ids]
    expected = pose.coords[:, virtual]
    backend.assert_close(builder(heavy)[:, virtual], expected, rtol=0, atol=1e-5)
    moved = builder(heavy[:, [1, 2, 0]] + 1)
    backend.assert_close(
        moved[:, virtual], expected[..., [1, 2, 0]] + 1, rtol=0, atol=2e-5
    )


def test_missing_zinc_donor_moves_with_its_frame(api, backend, metal_fixture):
    from .io.metal_fixtures import residue_index

    pose, _ = metal_fixture("zn_cterm_oxt_1yjo")
    # OXT on residue A6 coordinates zinc. Rebuild it before placing virtuals.
    donor = residue_index(pose, "A", 6)
    oxt = (
        int(pose.block_coord_offset[0, donor])
        + pose.block_type(0, donor).atom_to_idx["OXT"]
    )
    source = api.score.render_leaf_atom_module(pose).source_heavy_to_packed
    ids = source[source != oxt]
    builder = api.score.render_leaf_atom_module(pose, ids)
    heavy = pose.coords[0, ids]
    rotated = builder(heavy[:, [1, 2, 0]])
    backend.assert_close(rotated, builder(heavy)[..., [1, 2, 0]], rtol=1e-5, atol=2e-5)


def _val5_indices(pose):
    val = pose.block_type(0, 4)
    offset = int(pose.block_coord_offset[0, 4])
    return tuple(offset + val.atom_to_idx[n] for n in ("CB", "CA", "CG1", "CG2"))


def test_methyl_order_is_per_sample(backend, api, pose, device, tmp_path):
    store_cls = api.score.EnergyTensorStore
    poses = {"a": pose, "b": pose, "unmapped": pose}
    store_cls.from_poses(tmp_path, poses, optimize_hydrogens=False)
    with backend.double_precision(), store_cls(tmp_path, device=device) as store:
        bound = store["a"]
        h = backend.numpy(bound.heavy_coords(pose)).astype(np.float64)
        ids = _val5_indices(pose)
        packed = backend.numpy(bound.source_heavy_to_packed).tolist()
        rows = [packed.index(k) for k in ids]
        sign = int(np.sign(np.linalg.det(h[rows[1:]] - h[rows[0]])))
        swap = np.arange(len(h))
        swap[rows[2:]] = rows[2:][::-1]
        branches = {
            k: (api.io.MethylBranch("VAL", ids, s),)
            for k, s in (("a", sign), ("b", -sign))
        }
        evaluate = backend.scorer_value_and_grad
        e, g = evaluate(bound, backend.array(h))
        other, flipped = evaluate(bound, backend.array(h[swap]))

        def normalized(x):
            keys = ["a", "b", "unmapped", "a"]
            return store.score_batch(keys, x, methyl_branches=branches)

        result = evaluate(normalized, backend.array(np.stack([h, h, h[swap], h[swap]])))
        expected = (
            [e.item(), other.item(), other.item(), e.item()],
            [g, flipped[swap], flipped, g[swap]],
        )
        _compare(result, expected, rtol=1e-5, atol=1e-8)


def test_methyl_branches_partial_mapping_and_list_cache(
    api, backend, device, tmp_path, pose, monkeypatch
):
    gly = api.extended_pose_stack_from_sequences(["GGG"], device=device)
    poses = {"gly": gly, "ubq": pose}
    store_cls = api.score.EnergyTensorStore
    store_cls.from_poses(tmp_path, poses, optimize_hydrogens=False)
    with store_cls(tmp_path, device=device) as store:
        keys = list(poses)
        plans = store.acquire_batch(keys)
        coords = [plans[k].heavy_coords(p) for k, p in poses.items()]
        branches = {"ubq": [api.io.MethylBranch("VAL", _val5_indices(pose), 1)]}
        expected, _ = api.io.normalize_methyl_branches(
            coords[1], plans["ubq"].source_heavy_to_packed, tuple(branches["ubq"])
        )
        assert not np.array_equal(backend.numpy(expected), backend.numpy(coords[1]))
        evaluate = store._evaluate_batch
        cached = []

        # Check the permutation exactly before CUDA reductions can round differently.
        def check_order(keys, bounds, heavies, seeds, **options):
            backend.assert_close(heavies[0], coords[0])
            backend.assert_close(heavies[1], expected)
            assert bounds[0]._methyl is None
            cached.append(bounds[1]._methyl)
            return evaluate(keys, bounds, heavies, seeds, **options)

        monkeypatch.setattr(store, "_evaluate_batch", check_order)
        store.score_batch(keys, coords, methyl_branches=branches)
        store.score_batch(keys, coords, methyl_branches=branches)
        first, second = cached
        assert first is not None and second is first


@pytest.mark.parametrize("optimize", [False, True])
def test_heavy_gradient_includes_hydrogen_motion(backend, api, device, pose, optimize):
    with backend.double_precision():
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


def test_composed_coordinate_gradients(backend, api, device, pose):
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

    evaluate = backend.scorer_value_and_grad
    expected = evaluate(lambda x: bound(x, seed=42), heavy)
    _compare(evaluate(composed, heavy), expected)
    score = api.score.render_scoring_module(pose, sfxn)
    _compare(evaluate(composed, heavy), expected)
    with pytest.raises(ValueError, match="layout"):
        score(heavy)
    with pytest.raises(ValueError, match="layout"):
        opth(heavy)
    with pytest.raises(ValueError, match="flip_NHQ"):
        api.score.render_opt_h_module(pose, flip_NHQ=True)


@pytest.mark.jax_only
def test_jax_cache_includes_prepared_opth(backend, api, device, tmp_path):
    # Many movable hydroxyls make the prepared indices larger than the record.
    pose = api.extended_pose_stack_from_sequences("S" * 24, device=device)
    store = api.score.EnergyTensorStore
    store.from_poses(tmp_path, {"a": pose})
    with store(tmp_path, device=device) as dataset:
        bound = dataset["a"]
        diagonal = bound._opth.scorer._diag_cache["idx"]
        cost = bound._owned_gpu_bytes()
        heavy = bound.heavy_coords(pose)
        assert np.isfinite(backend.numpy(bound(heavy))).all()
        assert bound._opth.scorer._diag_cache["idx"] is diagonal
        if backend.requested_device == "cuda":
            assert cost > dataset.metadata("a")["record"]["decoded_bytes"]
            assert dataset.stats()["cached_gpu_bytes"] == cost
            dataset.clear_cache()
            dataset.max_cached_gpu_bytes = cost - 1
            assert dataset["a"].n_heavy == bound.n_heavy
            assert dataset.stats()["cached_entries"] == 0
            dataset.max_cached_gpu_bytes = cost
            assert dataset["a"].n_heavy == bound.n_heavy
            assert dataset.stats()["cached_gpu_bytes"] == cost
        else:
            assert cost == 0


@pytest.mark.jax_only
def test_jax_traced_diagnostics_reuse_bound_tables(
    backend, api, device, default_database, pose
):
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.fa_elec, 0.7)
    score.set_weight(api.ScoreType.lk_ball, 0.4)
    params = api.score.ScoringTensorParameters()
    plan = api.score.EnergyTensorPlan.from_pose(
        pose, parameters=params, scorer=score, optimize_hydrogens=False
    )
    params = params.to(device)
    bound = plan.bind(params, dtype=pose.coords.dtype)
    used = params.nbytes

    def channels(coords):
        return bound.scorer(coords, sum_terms=False)

    # Tracing first must leave the bound scorer usable with eager coordinates.
    traced = backend.module.jit(channels)(pose.coords)
    np.testing.assert_allclose(channels(pose.coords), traced, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(
        bound.scorer(pose.coords), traced.sum(axis=0), rtol=2e-5, atol=2e-5
    )
    assert params.nbytes == used


def test_rejected_export_preserves_shared_parameters(api, device, default_database):
    pose = api.extended_pose_stack_from_sequences("ASL", device=device)
    params = api.score.ScoringTensorParameters()
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.ref, 1.0)
    prepare = api.score.EnergyTensorPlan.from_pose
    plan = prepare(pose, params, scorer=score, optimize_hydrogens=False)
    used = params.nbytes

    # OptH can add tables before the final scorer is rejected.
    with pytest.raises((TypeError, ValueError), match="tensor export"):
        prepare(pose, params, scorer=object())
    assert params.nbytes == used
    assert plan.bind(params, device=device).n_heavy > 0


def test_shared_parameters_exclude_pose_topology_and_mobility(api, device, pose):
    """Reusing a palette must never reuse another pose's connections or mask."""
    plan = api.score.EnergyTensorPlan.from_pose(
        pose, parameters=api.score.ScoringTensorParameters(), optimize_hydrogens=False
    )
    terms = {term["name"]: term for term in plan._state["scoring"]["terms"]}
    # Different term wrappers around the same pose must reuse the local topology.
    separation = terms["LJLK"]["arguments"][:2]
    assert separation == terms["Elec"]["arguments"][:2]
    assert all(kind == "local" for kind, _ in separation)
    for name, prefix in (("BackboneTorsion", 2), ("CartBonded", 1), ("Dunbrack", 1)):
        args = terms[name]["arguments"]
        assert all(kind == "local" for kind, _ in args[:prefix])
        assert all(kind == "shared" for kind, _ in args[prefix:-1])
        assert args[-1][0] == "local"


@pytest.mark.parametrize("key", NATIVE_SCORES)
def test_individual_native_module(
    backend, api, device, default_database, ubiquitin, key
):
    """Each native pattern must also work outside the fused scorer."""
    # Choose a pose by chemistry, independent of the kernel's argument layout.
    case = {
        NATIVE_SCORES["disulfide"].preparation: DISULFIDE_CASES["ll"],
        NATIVE_SCORES["metal"].preparation: METAL_CASES["zinc_site"],
        NATIVE_SCORES["genbonded"].preparation: DOMAIN_CASES["connected_noncanonical"],
    }.get(NATIVE_SCORES[key].preparation)
    if case is None:
        pose = ubiquitin(10)
        score = api.ScoreFunction(default_database, device=device)
        for channel in TERM_CHANNELS[key]:
            score.set_weight(api.ScoreType[channel], 1.0)
    else:
        backend.molecule(case, terms=TERM_CHANNELS[key])
        pose, score = backend.pose, backend.score_function
    live = score.render_whole_pose_scoring_module(pose)
    portable = api.score.render_scoring_module(pose, score)

    def evaluate(module):
        return backend.scorer_value_and_grad(
            lambda x: module(x, sum_terms=False), pose.coords
        )

    expected = evaluate(live)
    assert np.any(expected[0]) and np.any(expected[1])
    _compare(evaluate(portable), expected)


def test_export_owns_pose_topology(backend, api, device, default_database, tmp_path):
    pose = api.extended_pose_stack_from_sequences("LSVL", device=device)
    fields = (
        "block_type_ind",
        "inter_residue_connections",
        "block_coord_offset",
        "chain_id",
    )
    buffers = {name: backend.numpy(getattr(pose, name)).copy() for name in fields}
    buffers["inter_block_bondsep"] = backend.numpy(
        pose.inter_block_bondsep.to_dense()
    ).copy()
    staged = pose.replace(**buffers)
    score = api.ScoreFunction(default_database, device=device)
    score.set_weight(api.ScoreType.fa_elec, 1.0)
    live = score.render_whole_pose_scoring_module(staged)
    scorer = live if backend.framework == "torch" else score
    plan = api.score.EnergyTensorPlan.from_pose(staged, scorer=scorer)
    path = tmp_path / "plan.bin"
    before = plan.save(path)
    for array in buffers.values():
        array.fill(0)
    assert plan.save(path) == before
    bound = plan.bind(dtype=pose.coords.dtype)
    _compare(
        backend.scorer_value_and_grad(bound.scorer, pose.coords),
        backend.scorer_value_and_grad(live, pose.coords),
    )
    if backend.framework == "torch":
        with pytest.raises(ValueError, match="topology"):
            api.score.render_scoring_module(staged, live)


def test_portable_charge_snapshot(
    backend, api, device, default_database, monkeypatch, tmp_path
):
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
        _compare(evaluate(module), expected)


def test_empty_scorer_round_trip(
    backend, api, device, default_database, pose, tmp_path
):
    score = api.ScoreFunction(default_database, device=device)
    path = tmp_path / "empty.bin"
    api.score.render_scoring_module(pose, score).save(path)
    restored = api.score.TensorModule.load(path, device=device)
    energy, grad = backend.scorer_value_and_grad(restored, pose.coords)
    np.testing.assert_array_equal(energy, 0)
    np.testing.assert_array_equal(grad, 0)
    assert restored(pose.coords, sum_terms=False).shape == (0, pose.n_poses)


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
    expected = backend.numpy(scorer(pose.coords))
    np.testing.assert_allclose(energy, expected, rtol=1.3e-6, atol=1e-5, strict=True)
    assert np.count_nonzero(grad) == 0
    # Even coordinate-independent terms must check the full-pose layout.
    with pytest.raises(ValueError, match="layout"):
        bound.scorer(bound.heavy_coords(pose))
    with backend.double_precision():
        precise = plan.bind(dtype=backend.xp.float64, device=device).fork()
        with pytest.raises(ValueError, match="float64"):
            precise.scorer(pose.coords)


@pytest.mark.jax_only
def test_export_rejects_overridden_scoring_term(api, pose):
    from tmol_jax.score.terms import RefEnergyTerm

    class ShiftedRef(RefEnergyTerm):
        @classmethod
        def evaluate(cls, term_state, coords):
            return {api.ScoreType.ref: term_state.astype(coords.dtype) + 7.0}

    class CustomScore(api.ScoreFunction):
        def _create_term_for_score_type(self, score_type):
            return ShiftedRef(self.param_db)

    score = CustomScore()
    score.set_weight(api.ScoreType.ref, 1.0)
    # A stock reference record would silently lose the extra energy.
    with pytest.raises(ValueError, match="ShiftedRef"):
        api.score.render_scoring_module(pose, score)


def test_scalar_and_vector_parameters_keep_distinct_shapes(
    api, backend, device, tmp_path
):
    params = api.score.ScoringTensorParameters()
    vector = backend.array([3.0], np.float32)
    scalar_key = params._add(vector[0])
    vector_key = params._add(vector)
    path = tmp_path / "parameters.bin"
    params.save(path)
    loaded = api.score.ScoringTensorParameters.load(path, device=device)
    assert loaded._tables[scalar_key].shape == ()
    assert loaded._tables[vector_key].shape == (1,)


def test_obsolete_score_layout_requires_reexport(api, pose):
    plan = api.score.EnergyTensorPlan.from_pose(pose, optimize_hydrogens=False)
    plan._state["scoring"]["schema"] = "tmol.tensor-scoring.v1"
    with pytest.raises(ValueError, match="schema"):
        plan.bind()


def test_score_record_requires_registered_channel_counts(api, default_database, pose):
    score = api.ScoreFunction(default_database, device=pose.coords.device)
    score.set_weight(api.ScoreType.fa_ljatr, 1.0)
    score.set_weight(api.ScoreType.fa_elec, 1.0)
    plan = api.score.EnergyTensorPlan.from_pose(
        pose, scorer=score, optimize_hydrogens=False
    )
    ljlk, elec = plan._state["scoring"]["terms"]
    # The total weight count still matches, but the boundary moved by one.
    ljlk["n_score_types"] = elec["n_score_types"] = 2
    with pytest.raises(ValueError, match="LJLK.*channels"):
        plan.bind()


def test_invalid_tensor_records_fail_before_device_transfer(api, device, tmp_path):
    plan = api.score.EnergyTensorPlan
    path = tmp_path / "malformed.bin"
    raw = encode_tensor_record({"x": np.arange(4, dtype=np.int64)})
    compress = zstandard.ZstdCompressor().compress

    path.write_bytes(compress(raw.replace(b'"tensor":0', b'"tensor":9', 1)))
    with pytest.raises(ValueError, match="Invalid tensor record tag"):
        plan.load(path, device=device)

    path.write_bytes(compress(raw)[:-1])
    with pytest.raises(ValueError, match="Invalid compressed|Truncated"):
        plan.load(path, device=device)


def test_unknown_schema_fails_before_loading_tables(api, device, tmp_path):
    (tmp_path / "manifest.json").write_text(
        '{"schema": "future", "runtime_id": "test"}'
    )
    with pytest.raises(ValueError, match="schema"):
        api.score.EnergyTensorStore(tmp_path, runtime_id="test", device=device)


def test_corrupt_manifest_raises_value_error(api, device, tmp_path, pose):
    store = api.score.EnergyTensorStore
    store.from_poses(tmp_path, {"ubq": pose}, optimize_hydrogens=False)
    path = tmp_path / "manifest.json"
    manifest = json.loads(path.read_text())
    for payload in ("{bad json", "[]", "null"):
        path.write_text(payload)
        with pytest.raises(ValueError, match="manifest JSON"):
            store(tmp_path, device=device)

    # Keep a valid runtime and schema so each bad field reaches its own check.
    for field, value, message in (
        ("parameters", None, "parameter manifest"),
        ("rows", 123, "row manifest"),
        ("rows_sqlite", {"file": "rows.sqlite", "count": True}, "SQLite row index"),
    ):
        path.write_text(json.dumps({**manifest, field: value}))
        with pytest.raises(ValueError, match=message):
            store(tmp_path, device=device)


def test_seed_validation_across_store_plan_and_opth(api, device, tmp_path, pose):
    store_cls = api.score.EnergyTensorStore
    store_cls.from_poses(tmp_path, {"ubq": pose}, optimize_hydrogens=True)
    opth = api.score.render_opt_h_module(pose)
    with store_cls(tmp_path, device=device) as store:
        bound = store["ubq"]
        heavy = bound.heavy_coords(pose)
        full = bound.complete(heavy)
        for bad in (True, 1.5, "7", b"7", 1 << 100):
            with pytest.raises(ValueError, match="seed"):
                store.score("ubq", heavy, seed=bad)
            for seed in (bad, [bad]):
                with pytest.raises(ValueError, match="seed"):
                    store.score_batch(["ubq"], [heavy], seed=seed)
            with pytest.raises(ValueError, match="seed"):
                bound.optimize_hydrogens(full, seed=bad)
            with pytest.raises(ValueError, match="seed"):
                opth(full, seed=bad)


@pytest.mark.jax_only
def test_jax_f64_store_scored_after_disabling_x64(api, backend, device, tmp_path, pose):
    store_cls = api.score.EnergyTensorStore
    with backend.double_precision():
        store_cls.from_poses(tmp_path, {"ubq": pose}, optimize_hydrogens=False)
        with store_cls(tmp_path, device=device, dtype=backend.xp.float64) as store:
            heavy = store["ubq"].heavy_coords(pose).astype(backend.xp.float32)
            with backend.module.enable_x64(False):
                with pytest.raises(ValueError, match="jax_enable_x64"):
                    store.score("ubq", heavy)


def test_tensor_energy_rejects_wrong_type_inputs(api, device, pose):
    plan = api.score.EnergyTensorPlan
    with pytest.raises(TypeError, match="PoseStack"):
        plan.from_pose(None)
    with pytest.raises(TypeError, match="ScoringTensorParameters"):
        plan.from_pose(pose, api.beta2016_score_function(device=device))
    bound = plan.from_pose(pose, optimize_hydrogens=False).bind()
    for bad in (None, [[0.0, 0.0, 0.0]]):
        with pytest.raises(TypeError, match="PoseStack or tensor coordinates"):
            bound.heavy_coords(bad)
    opth = api.score.render_opt_h_module(pose)
    with pytest.raises(TypeError, match="Expected tensor coordinates"):
        opth(None)


@pytest.mark.cross_backend
def test_tensor_energy_rejects_cross_backend_inputs(tmp_path, ubq_pdb):
    pytest.importorskip("torch")
    pytest.importorskip("jax")
    from tmol_core.backend import use_backend

    with use_backend("torch") as torch_api:
        pose_t = pdb_fragment(torch_api, ubq_pdb, "cpu", 5)
        sfxn_t = torch_api.beta2016_score_function(device="cpu")
    with use_backend("jax") as jax_api:
        pose_j = pdb_fragment(jax_api, ubq_pdb, "cpu", 5)
    torch_score, jax_score = torch_api.score, jax_api.score
    params_t = torch_score.ScoringTensorParameters()
    params_j = jax_score.ScoringTensorParameters()
    with pytest.raises(TypeError, match="requires a torch PoseStack"):
        torch_score.render_leaf_atom_module(pose_j)
    with pytest.raises(TypeError, match="requires a jax PoseStack"):
        jax_score.render_opt_h_module(pose_t)
    with pytest.raises(TypeError, match="requires a torch PoseStack"):
        torch_score.render_scoring_module(pose_j, sfxn_t)

    path = tmp_path / "plan.bin"
    for name, score, pose, other_pose, params, other_params in (
        ("torch", torch_score, pose_t, pose_j, params_t, params_j),
        ("jax", jax_score, pose_j, pose_t, params_j, params_t),
    ):
        plan_cls = score.EnergyTensorPlan
        with pytest.raises(TypeError, match=f"requires a {name} PoseStack"):
            plan_cls.from_pose(other_pose)
        with pytest.raises(TypeError, match="ScoringTensorParameters"):
            plan_cls.from_pose(pose, other_params)
        plan = plan_cls.from_pose(pose, params, optimize_hydrogens=False)
        plan.save(path)
        with pytest.raises(TypeError, match="ScoringTensorParameters"):
            plan.bind(other_params)
        with pytest.raises(TypeError, match="ScoringTensorParameters"):
            plan_cls.load(path, other_params)
        bound = plan.bind(params)
        with pytest.raises(ValueError, match="share a device"):
            bound.heavy_coords(other_pose)


@pytest.mark.cross_backend
def test_portable_archives(tmp_path, pytestconfig):
    """Both writers and both readers must agree, including custom scores and NA OptH."""
    from tmol_core.backend import use_backend

    lanes = pytestconfig.getoption("backend")
    torch, jax = [
        Execution(f"{name}-cuda" if f"{name}-cuda" in lanes else f"{name}-cpu")
        for name in ("torch", "jax")
    ]

    def write(api, device, root):
        pose = pdb_fragment(api, DATA / "pdb/1ubq.pdb", device, 12)
        rna = pdb_fragment(api, DATA / "pdb/3zp8.pdb", device, 5)
        score = api.beta2016_score_function(
            api.ParameterDatabase.get_default(), device=device
        )
        score.set_options({"soft_rep": True, "ref_weights": {"MET": 4.0}})
        api.score.EnergyTensorStore.from_poses(root, {"ubq": pose, "rna": rna})
        api.score.render_leaf_atom_module(pose).save(root / "leaf.bin")
        api.score.render_opt_h_module(pose).save(root / "opth.bin")
        api.score.render_scoring_module(pose, score).save(root / "score.bin")
        plan = api.score.EnergyTensorPlan.from_pose(
            rna,
            scorer=score,
            orientation_score=api.beta2016_score_function(device=device),
        )
        plan.save(root / "rna.bin")
        for record in (plan._state["scoring"], plan._state["packing"]["scoring"]):
            (term,) = [t for t in record["terms"] if t["name"] == "NaTorsion"]
            na = term["arguments"]
            assert na[0] == ("scalar", True)
            assert all(ref[0] == "local" for ref in na[1:8])
            assert all(ref[0] == "shared" for ref in na[8:-2])
        term["arguments"] = na[:-1]
        with pytest.raises(ValueError, match="NaTorsion tensor layout"):
            plan.bind()
        return {"ubq": pose, "rna": rna}

    def read(b, api, root, inputs):
        plan = api.score.EnergyTensorPlan.load(root / "rna.bin", device=b.device)
        leaf, opth, score = (
            api.score.TensorModule.load(root / name, device="cpu").to(b.device)
            for name in ("leaf.bin", "opth.bin", "score.bin")
        )
        evaluate = b.scorer_value_and_grad
        with api.score.EnergyTensorStore(root, device=b.device) as store:
            return (
                evaluate(lambda x: plan(x, seed=9), b.array(inputs[1])),
                evaluate(
                    lambda x: score(opth(leaf(x), seed=9)),
                    b.array(inputs[0], np.float32),
                ),
                evaluate(
                    lambda x: store(["ubq", "rna"], x, seed=7), b.array(_padded(inputs))
                ),
            )

    torch_root, jax_root = tmp_path / "torch", tmp_path / "jax"
    with jax.double_precision():
        with use_backend("torch") as api, torch.device_ctx():
            poses = write(api, torch.device, torch_root)
            with api.score.EnergyTensorStore(torch_root, device=torch.device) as store:
                inputs = [
                    torch.numpy(store[k].heavy_coords(p)).astype(np.float64)
                    for k, p in poses.items()
                ]
            inputs = [h + 0.01 * np.sin(h) for h in inputs]
            reference = read(torch, api, torch_root, inputs)
        with use_backend("jax") as api, jax.device_ctx():
            from_torch = read(jax, api, torch_root, inputs)
            poses = write(api, jax.device, jax_root)
            jax_roundtrip = read(jax, api, jax_root, inputs)
            # Archive the configured precision even when the pose is float32.
            precise = api.ScoreFunction(weight_dtype=np.float64)
            weight = 1.0 + 2.0**-30
            precise.set_weight(api.ScoreType.ref, weight)
            plan = api.score.EnergyTensorPlan.from_pose(
                poses["ubq"], scorer=precise, optimize_hydrogens=False
            )
            plan.save(jax_root / "precise.bin")
            assert plan.bind().scorer.weights.item() == weight
        with use_backend("torch") as api, torch.device_ctx():
            from_jax = read(torch, api, jax_root, inputs)
            bound = api.score.EnergyTensorPlan.load(
                jax_root / "precise.bin", device=torch.device
            )
            assert bound.scorer.weights.item() == weight
        for plan, stages, batch in (from_torch, from_jax, jax_roundtrip):
            _compare(plan, reference[0], rtol=1e-5, atol=1e-8)
            _compare(stages, reference[1], atol=1e-4)
            _compare(batch, reference[2], rtol=1e-5, atol=1e-8)


@pytest.mark.cross_backend
def test_hydrogen_direction_rounding_matches_between_cpu_frontends():
    """A rounded coordinate can cross a float32 boundary far from the origin."""
    torch = pytest.importorskip("torch")
    jax = pytest.importorskip("jax")
    from tmol.io.details._tensor_leaf_atoms import _hydrogen_sqrt
    from tmol_core.scoring.tensor_leaf import hydrogen_positions
    from tmol_jax.score.tensor_energy import _place_hydrogens_jax

    n = 4096
    rng = np.random.default_rng(459)
    xyz = rng.uniform(30, 160, (1, n * 5, 3)).astype(np.float32)
    parent = np.arange(n, dtype=np.int32)
    neighbors = parent[:, None] + n * np.arange(1, 4, dtype=np.int32)
    xyz[0, neighbors] = xyz[0, parent, None] + rng.normal(size=(n, 3, 3))
    frames = (
        np.zeros_like(parent),
        parent + 4 * n,
        parent,
        np.full((n, 1), 1.09, np.float32),
        neighbors,
        np.ones_like(neighbors, dtype=bool),
    )
    with jax.default_device(jax.devices("cpu")[0]):
        actual = _place_hydrogens_jax(
            jax.device_put(xyz), jax.tree.map(jax.device_put, frames)
        )
    ref = torch.from_numpy(xyz.copy())
    pose, target, placed = hydrogen_positions(
        ref, jax.tree.map(torch.from_numpy, frames), torch, sqrt=_hydrogen_sqrt
    )
    ref[pose, target] = placed
    np.testing.assert_array_equal(np.asarray(actual), ref.numpy())
