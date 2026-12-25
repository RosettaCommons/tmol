import pytest
from pytest import approx

import torch
import numpy

from tmol.tests import gradcheck

parametrize_atom_pairs = pytest.mark.parametrize(
    "iname,jname", [("CNH2", "COO"), ("Ntrp", "OOC")]  # standard, donor/acceptor
)


@pytest.mark.parametrize("bonded_path_length", [2, 4, 5])
@parametrize_atom_pairs
def test_lj_gradcheck(ljlk_params, iname, jname, bonded_path_length):
    import tmol.tests.score.ljlk.potentials._compiled as compiled

    iidx = ljlk_params.atom_type_index.get_loc(iname)
    jidx = ljlk_params.atom_type_index.get_loc(jname)
    i_params = ljlk_params.type_params[iidx]
    j_params = ljlk_params.type_params[jidx]

    global_params = ljlk_params.global_params

    gradcheck(
        lambda dist: compiled.LJScore.apply(
            dist, bonded_path_length, i_params, j_params, global_params
        ).sum(),
        (torch.linspace(1, 8, 20, dtype=torch.double).requires_grad_(True),),
        eps=1e-4,
    )


@parametrize_atom_pairs
def test_lj_spotcheck(ljlk_params, iname, jname):
    """Check boundary conditionas and invarients in lj potential."""

    import tmol.tests.score.ljlk.potentials._compiled as compiled

    iidx = ljlk_params.atom_type_index.get_loc(iname)
    jidx = ljlk_params.atom_type_index.get_loc(jname)

    i = ljlk_params.type_params[iidx]
    j = ljlk_params.type_params[jidx]
    g = ljlk_params.global_params

    sigma = compiled.lj_sigma(i, j, g)
    epsilon = numpy.sqrt(i.lj_wdepth * j.lj_wdepth).numpy()

    def eval_lj(dist, bonded_path_length=5):
        dist = (
            dist.clone().detach()
            if isinstance(dist, torch.Tensor)
            else torch.tensor(dist)
        )

        return (
            compiled.LJScore.apply(
                dist.requires_grad_(True), bonded_path_length, i, j, g
            )
            .detach()
            .numpy()
        )

    def eval_lj_alone(dist, bonded_path_length=5):
        dist = (
            dist.clone().detach()
            if isinstance(dist, torch.Tensor)
            else torch.tensor(dist)
        )

        return compiled.LJScore.apply(
            dist.requires_grad_(False), bonded_path_length, i, j, g
        ).numpy()

    def eval_d_lj_d_dist(dist, bonded_path_length=5):
        dist = (
            dist.clone().detach()
            if isinstance(dist, torch.Tensor)
            else torch.tensor(dist)
        )

        compiled.LJScore.apply(
            dist.requires_grad_(True), bonded_path_length, i, j, g
        ).sum().backward()

        return dist.grad.numpy()

    # Linear region
    assert eval_lj(0.6 * sigma - 1.0) == approx(
        eval_lj(0.6 * sigma) - eval_d_lj_d_dist(0.6 * sigma)
    )
    assert eval_d_lj_d_dist(numpy.linspace(0, 0.6 * sigma)) == approx(
        float(eval_d_lj_d_dist(0.6 * sigma))
    )

    # Minimum value at sigma
    assert eval_lj(sigma) == approx(-epsilon)
    assert eval_lj(numpy.linspace(0, 8, 1000)).min() == approx(
        -epsilon, abs=1e-5, rel=0
    )

    # Interpolate to 0
    assert eval_lj(4.5) == approx(compiled.vdw_V(4.5, sigma, epsilon))
    assert eval_lj(4.5) == approx(compiled.vdw_V_dV(4.5, sigma, epsilon)[0])
    assert eval_d_lj_d_dist(4.5) == approx(compiled.vdw_V_dV(4.5, sigma, epsilon)[1])

    assert eval_lj(6.0) == 0.0
    assert eval_d_lj_d_dist(6.0) == (0.0)

    # Bonded path length weights
    ds = torch.linspace(0.0, 8.0, 100)
    torch.testing.assert_close(eval_lj(ds, 4), eval_lj(ds, 5) * 0.2)
    assert (eval_lj(ds, 2) == 0.0).all()

    torch.testing.assert_close(eval_lj(ds), eval_lj_alone(ds))


def test_fused_ljlk_elec_handles_atom_type_above_int16_max(torch_device):
    """Fused LJLK+Elec pose kernel must not truncate atom type indices via int16."""
    from pathlib import Path
    from tmol import beta2016_score_function, pose_stack_from_file
    from tmol._load_ext import _load_bridge
    from tmol.score._score_function import _ljlk_elec_native_arguments

    pdb = Path(__file__).resolve().parents[3] / "data" / "pdb" / "1ubq.pdb"
    pose = pose_stack_from_file(pdb, device=torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    scorer = sfxn.render_whole_pose_scoring_module(pose)
    fused = scorer._execution_modules[scorer._fused_ljlk_elec_module_index]
    neighbors = scorer._build_shared_block_neighbors(pose.coords)
    flat, tensors = _ljlk_elec_native_arguments(
        fused.ljlk_module, fused.elec_module, pose.coords
    )
    tensors.append(neighbors)

    bridge = _load_bridge()
    empty_w = pose.coords.new_empty(0)
    expected = bridge.ljlk_elec_pose_score(
        flat, tensors, empty_w, False, fused.n_valid_rots
    )[0]

    offset = 32768
    remapped = list(tensors)
    atom_types = remapped[14]
    remapped[14] = torch.where(atom_types >= 0, atom_types + offset, atom_types)
    type_params = remapped[19]
    padded = torch.zeros(
        (offset + type_params.shape[0], type_params.shape[1]),
        dtype=type_params.dtype,
        device=type_params.device,
    )
    padded[offset:] = type_params
    remapped[19] = padded

    actual = bridge.ljlk_elec_pose_score(
        flat, remapped, empty_w, False, fused.n_valid_rots
    )[0]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
