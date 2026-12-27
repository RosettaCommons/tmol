"""Check independent water tiles across an odd rotamer count and CTA tail."""

import torch

import tmol
from tmol._load_ext import _load_bridge
from tmol.pose import repeat_pose_stack
from tmol.score._standard_terms import _water_inputs


def test_water_gen_odd_batch_matches_single_pose(torch_device):
    pose = tmol.extended_pose_stack_from_sequences(["DFK"], device=torch_device)
    # 343 x 3 = 1029 rotamers: half-warps, an odd tail, and a partial CTA.
    batch = repeat_pose_stack(pose, 343)
    full = tmol.beta2016_score_function(device=torch_device)
    score = tmol.ScoreFunction(full.param_db, device=torch_device)
    score.set_weight(tmol.ScoreType.lk_ball, 1.0)
    shifts = torch.tensor([0.0, 1.0, -2.0], device=torch_device)
    offsets = shifts[torch.arange(343, device=torch_device) % 3]
    coords = batch.coords + offsets[:, None, None]

    def generate(p, xyz):
        term = score.render_whole_pose_scoring_module(p).term_modules[0]
        x = xyz.detach().flatten(0, -2).requires_grad_()
        params = term.term_parameters
        args = _water_inputs((x, *term.common_parameters), params, params[29])
        assert args[0].numel() == 3 * xyz.shape[0]
        w = _load_bridge().water_gen(x, args)
        # Nonuniform derivatives distinguish hydrogen, acceptor, and slot indices.
        dw = torch.nan_to_num(w.detach()).sin()
        (dx,) = torch.autograd.grad(w, x, dw)
        return w.detach(), dx

    water, grad = generate(batch, coords)
    refs = [generate(pose, x[None]) for x in coords[:3]]
    refs = (refs * 115)[:343]
    torch.testing.assert_close(
        water, torch.cat([w for w, _ in refs]), rtol=0, atol=0, equal_nan=True
    )
    torch.testing.assert_close(
        grad, torch.cat([g for _, g in refs]), rtol=1e-5, atol=1e-5
    )
