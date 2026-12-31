"""JAX native compact block-neighbor parity and batched scoring tests."""

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest


def _bruteforce_neighbors(coords, types, reach, movable=None):
    left, right = np.triu_indices(types.shape[1])
    d2 = np.square(coords[:, left] - coords[:, right]).sum(axis=-1)
    thr2 = np.asarray(reach, dtype=coords.dtype) ** 2
    valid = (types[:, left] >= 0) & (types[:, right] >= 0) & ~(d2 >= thr2)
    if movable is not None:
        valid &= (movable[:, left] != 0) | (movable[:, right] != 0)
    return np.flatnonzero(valid.reshape(-1)).astype(np.int32)


def _make_topology(jnp, n_poses, n_blocks, types):
    n_rots = n_poses * n_blocks
    offset = jnp.arange(n_rots, dtype=jnp.int32)
    bind = jnp.tile(jnp.arange(n_blocks, dtype=jnp.int32), n_poses)
    pind = jnp.repeat(jnp.arange(n_poses, dtype=jnp.int32), n_blocks)
    btype = jnp.asarray(types, dtype=jnp.int32)
    n_atoms = jnp.ones((1,), dtype=jnp.int32)
    return (offset, bind, pind, btype, n_atoms)


@pytest.mark.jax_only
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "mode",
    ["dense", "sparse_hash", "outlier", "frozen", "nan_inf", "single_block", "empty"],
)
def test_jax_pose_block_neighbors_parity(device, dtype, mode):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tmol_jax.score.terms import pose_block_neighbors

    if dtype is np.float64 and not jax.config.jax_enable_x64:
        pytest.skip("JAX x64 is disabled")
    if mode == "empty":
        coords = jax.device_put(jnp.zeros((2, 0, 3), dtype=dtype), device)
        topo = tuple(
            jax.device_put(t, device)
            for t in _make_topology(jnp, 2, 0, np.empty((2, 0), dtype=np.int32))
        )
        nb = np.asarray(pose_block_neighbors(coords, topo, 6.0))
        assert nb.tolist() == [0]
        return

    if mode == "single_block":
        n_poses, n_blocks = 12, 1
        coords = np.arange(n_poses * 3, dtype=dtype).reshape(n_poses, 1, 3)
        coords[2, 0, 0] = np.nan
        coords[3, 0, 1] = np.inf
        types = np.zeros((n_poses, 1), dtype=np.int32)
        types[[1, 7], 0] = -1
        movable = (np.arange(n_poses) % 3 != 0)[:, None].astype(np.int32)
    else:
        n_poses, n_blocks = (2, 220) if mode in ("sparse_hash", "outlier") else (4, 80)
        idx = np.arange(n_blocks, dtype=dtype)
        if mode == "sparse_hash":
            one = np.stack((idx * 80, (idx % 37) * 80, (idx // 37) * 80), axis=-1)
            one[12] = one[11] + np.asarray([2.0, 0.0, 0.0], dtype=dtype)
        elif mode == "outlier":
            one = np.stack((idx * 20, np.zeros_like(idx), np.zeros_like(idx)), axis=-1)
            one[12] = one[11] + np.asarray([2.0, 0.0, 0.0], dtype=dtype)
        else:
            one = np.stack(
                (2.5 * (idx % 10), 2.5 * ((idx // 10) % 4), 2.5 * (idx // 40)),
                axis=-1,
            )
        coords = np.broadcast_to(one[None], (n_poses, n_blocks, 3)).copy()
        coords += np.arange(n_poses, dtype=dtype)[:, None, None] * dtype(0.25)
        if mode == "outlier":
            coords[0, -1, 0] = dtype(1e15)
            coords[1, -1] = np.asarray([0.0, 1e15, 0.0], dtype=dtype)
        types = np.zeros((n_poses, n_blocks), dtype=np.int32)
        types[:, ::17] = -1
        if mode == "nan_inf":
            coords[0, 3, 0] = np.nan
            coords[1, 5, 1] = np.inf
        movable = (
            None
            if mode != "frozen"
            else (
                (np.arange(n_blocks)[None, :] + np.arange(n_poses)[:, None]) % 4 == 0
            ).astype(np.int32)
        )
    expected = _bruteforce_neighbors(coords, types, 6.0, movable)
    topo = tuple(
        jax.device_put(t, device) for t in _make_topology(jnp, n_poses, n_blocks, types)
    )
    mov_j = None if movable is None else jax.device_put(jnp.asarray(movable), device)
    nb = np.asarray(
        pose_block_neighbors(
            jax.device_put(jnp.asarray(coords), device), topo, 6.0, mov_j
        )
    )
    assert int(nb[0]) == expected.size
    live = nb[1 : 1 + expected.size]
    if device.platform == "cpu":
        assert_array_equal(live, expected)
    else:
        assert_array_equal(np.sort(live), expected)
    assert_array_equal(
        nb[1 + expected.size :],
        np.full(nb.size - 1 - expected.size, -1, dtype=np.int32),
    )


@pytest.mark.jax_only
def test_jax_pose_block_neighbors_tail_cleared_after_dense_call(device):
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from tmol_jax.score.terms import pose_block_neighbors

    n_blocks = 32
    cap = 1 + n_blocks * (n_blocks + 1) // 2
    coords = jax.device_put(jnp.zeros((1, n_blocks, 3), dtype=jnp.float32), device)
    dense_topo = tuple(
        jax.device_put(t, device)
        for t in _make_topology(
            jnp, 1, n_blocks, np.zeros((1, n_blocks), dtype=np.int32)
        )
    )
    empty_topo = tuple(
        jax.device_put(t, device)
        for t in _make_topology(
            jnp, 1, n_blocks, np.full((1, n_blocks), -1, dtype=np.int32)
        )
    )
    run_nb = jax.jit(lambda c, t: pose_block_neighbors(c, t, 6.0))

    dense_nb = np.asarray(run_nb(coords, dense_topo))
    assert int(dense_nb[0]) == cap - 1
    assert_array_equal(
        np.sort(dense_nb[1:]) if device.platform != "cpu" else dense_nb[1:],
        np.arange(cap - 1, dtype=np.int32),
    )

    expected_empty = np.full((cap,), -1, dtype=np.int32)
    expected_empty[0] = 0
    for _ in range(4):
        empty_nb = np.asarray(run_nb(coords, empty_topo))
        assert_array_equal(empty_nb, expected_empty)


@pytest.mark.jax_only
def test_jax_batched_nonbonded_scoring_matches_single_pose(api, device, ubiquitin):
    single = ubiquitin(24)
    batch = api.PoseStackBuilder.from_poses([single] * 4, device=device)
    sf = api.beta2016_score_function(device=device)
    s_single = np.asarray(sf.render_whole_pose_scoring_module(single)(single.coords))
    s_batch = np.asarray(sf.render_whole_pose_scoring_module(batch)(batch.coords))
    assert_allclose(s_batch, np.repeat(s_single, 4), rtol=1e-5, atol=1e-5)
