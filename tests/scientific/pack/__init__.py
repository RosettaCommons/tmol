"""Cross-check the production annealer against a fresh whole-pose score."""

import numpy as np
import pytest

from tmol_core.backend import get_backend
from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
from tmol_core.pack.task import PackerTask
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.runtime import to_numpy


def setup_pose_stack_and_task(poses, device, dun_sampler):
    pose_stack = PoseStackBuilder.from_poses(poses, device=device)
    task = PackerTask(pose_stack)
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    task.add_conformer_sampler(dun_sampler)
    task.add_conformer_sampler(FixedAAChiSampler())
    return pose_stack, task


def get_packer_sfxn(default_database, device):
    api = get_backend()
    st = api.ScoreType
    sfxn = api.ScoreFunction(param_db=default_database, device=device)
    sfxn.set_weight(st.fa_ljatr, 1.0)
    sfxn.set_weight(st.fa_ljrep, 0.55)
    sfxn.set_weight(st.fa_lk, 1.0)
    sfxn.set_weight(st.fa_elec, 1.0)
    sfxn.set_weight(st.hbond, 1.0)
    sfxn.set_weight(st.lk_ball_iso, -0.38)
    sfxn.set_weight(st.lk_ball, 0.92)
    sfxn.set_weight(st.lk_bridge, -0.33)
    sfxn.set_weight(st.lk_bridge_uncpl, -0.33)
    sfxn.set_weight(st.dunbrack_rot, 0.76)
    sfxn.set_weight(st.dunbrack_rotdev, 0.69)
    sfxn.set_weight(st.dunbrack_semirot, 0.78)
    sfxn.set_weight(st.cart_lengths, 0.5)
    sfxn.set_weight(st.cart_angles, 0.5)
    sfxn.set_weight(st.cart_torsions, 0.5)
    sfxn.set_weight(st.cart_impropers, 0.5)
    sfxn.set_weight(st.cart_hxltorsions, 0.5)
    sfxn.set_weight(st.omega, 0.48)
    sfxn.set_weight(st.rama, 1.0)
    sfxn.set_weight(st.ref, 1.0)
    sfxn.set_weight(st.disulfide, 1.0)
    sfxn.set_weight(st.constraint, 1.0)

    return sfxn


def packing_driver(backend):
    if backend.framework == "torch":
        from tmol.pack import _pack_rotamers as driver
    else:
        from tmol_jax.pack import packing as driver
    return driver


def pack_and_check_score(backend, pose, score, task, *, grouped=False):
    """Observe the actual graph and winning trajectory without replaying the packer."""
    driver = packing_driver(backend)
    cuda = backend.requested_device == "cuda"

    def record(name):
        run = getattr(driver, name)
        results = []

        def capture(*args, **kwargs):
            result = run(*args, **kwargs)
            results.append(result)
            return result

        patch.setattr(driver, name, capture)
        return results

    with pytest.MonkeyPatch.context() as patch:
        if backend.framework == "torch":
            graphs = record("_calculate_packer_energies")
            trials = record("_anneal_on")
        else:
            graphs = record("build_interaction_graph")
            trials = record("anneal_cuda" if cuda else "anneal_cpu")
        packed = backend.api().pack_rotamers(pose, score, task, seed=11)

    (graph,) = graphs
    ((energies, _),) = trials
    if backend.framework == "torch":
        *_, collapse, background, _, _ = graph
    else:
        collapse = graph["retained"].get("group_collapse")
        background = graph["background"]
    if grouped:
        assert collapse is not None, "the connected group must be folded together"
    # The annealer omits interactions between background blocks.
    best = to_numpy(energies[:, 0] + background)
    with backend.double_precision():
        coords = packed.coords
        if cuda:
            coords = backend.xp.asarray(coords, dtype=backend.xp.float64)
        actual = score.render_whole_pose_scoring_module(packed)(coords)
        np.testing.assert_allclose(
            best, to_numpy(actual), atol=1e-3, rtol=1e-5, equal_nan=False
        )
    return packed
