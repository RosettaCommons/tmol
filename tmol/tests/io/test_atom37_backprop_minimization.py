"""Gradients through atom37 loading are good enough to minimize with.

The same structure, loaded with optH, is minimized two ways with the same
torch optimizer:

1. on the coordinates of the PoseStack loaded from atom37, and
2. on the atom37 coordinates themselves, reloading (optH included) and
   rescoring the pose on every evaluation, so that the gradients come back
   through loading into the original atoms.

If loading backpropagates correctly, the second minimization reaches nearly
the energy of the first. If gradients through loading are wrong, the line
search stalls near the starting energy.
"""

import torch

from tmol import beta2016_score_function
from tmol.io import pose_stack_from_canonical_aa_atom37
from tests.scientific.io.atom37 import protein_atom37_slots, ubiquitin_atomworks


def _lbfgs(x, energy, max_iter):
    optimizer = torch.optim.LBFGS(
        [x],
        lr=1,
        max_iter=max_iter,
        history_size=50,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-5,
        tolerance_change=1e-7,
    )

    def closure():
        optimizer.zero_grad()
        total = energy(x)
        total.backward()
        assert torch.isfinite(total)
        assert torch.isfinite(x.grad).all()
        return total

    optimizer.step(closure)
    with torch.no_grad():
        return float(energy(x))


def _load_and_minimize_both_ways(atom37, residue_type, chain_iid, optimize_hydrogens):
    """(start, minimized pose coords, minimized atom37) energies, and the grad
    of the starting energy with respect to atom37."""
    device = atom37.device
    max_iter = 100

    def load(coords):
        return pose_stack_from_canonical_aa_atom37(
            coords,
            residue_type,
            chain_iid,
            optimize_hydrogens=optimize_hydrogens,
            packer_seed=0,
        )

    sfxn = beta2016_score_function(device=device)
    pose = load(atom37)
    # Loading atom37 neither flips nor retypes, so one rendering scores every
    # pose loaded below.
    scorer = sfxn.render_whole_pose_scoring_module(pose)

    def through_loading(x):
        loaded = load(x)
        assert torch.equal(loaded.block_type_ind, pose.block_type_ind)
        return scorer(loaded.coords).sum()

    atom37_coords = atom37.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(through_loading(atom37_coords), atom37_coords)

    # 1. minimize the loaded pose's coordinates
    pose_coords = pose.coords.detach().clone().requires_grad_(True)
    with torch.no_grad():
        start = float(scorer(pose_coords).sum())
    pose_min = _lbfgs(pose_coords, lambda x: scorer(x).sum(), max_iter)

    # 2. minimize the atom37 coordinates, through loading
    with torch.no_grad():
        torch.testing.assert_close(
            float(through_loading(atom37_coords)), start, rtol=1e-5, atol=1e-3
        )
    atom37_min = _lbfgs(atom37_coords, through_loading, max_iter)

    return start, pose_min, atom37_min, grad


def test_minimizing_atom37_through_loading_matches_minimizing_the_pose(
    torch_device,
):
    atom37, residue_type, chain_iid = (
        torch.as_tensor(x, device=torch_device) for x in ubiquitin_atomworks()
    )

    start, pose_min, atom37_min, grad = _load_and_minimize_both_ways(
        atom37, residue_type, chain_iid, optimize_hydrogens=True
    )
    off_start, off_pose_min, off_atom37_min, _ = _load_and_minimize_both_ways(
        atom37, residue_type, chain_iid, optimize_hydrogens=False
    )
    report = (
        "energies (optH on / off): "
        f"start {start:.2f} / {off_start:.2f}, "
        f"minimized pose coords {pose_min:.2f} / {off_pose_min:.2f}, "
        f"minimized atom37 through loading {atom37_min:.2f} / {off_atom37_min:.2f}"
    )

    # the score backpropagates into every atom37 atom loading uses, and only those
    used = protein_atom37_slots(residue_type.cpu().numpy())
    torch.testing.assert_close(
        (grad != 0).any(-1), torch.as_tensor(used[None], device=torch_device)
    )

    assert pose_min < start, report

    # Minimizing pose coordinates moves every hydrogen freely, with or without
    # optH. Minimizing atom37 with optH, the gradients reach the original atoms
    # and optH re-places polar hydrogens, so it ends as low (on 1UBQ, all three
    # within ~2.4 after 100 iterations).
    finals = torch.tensor([atom37_min, pose_min, off_pose_min])
    assert finals.max() - finals.min() < 5.0, report

    # Without optH, the atom37 scheme can turn a polar hydrogen only by moving
    # the heavy atoms it is built from (on 1UBQ, it ends ~36 higher).
    assert off_atom37_min - atom37_min > 30.0, report


def test_tensor_plan_minimizes_like_all_atom_pose(torch_device):
    from tmol.score import EnergyTensorPlan

    pose = pose_stack_from_canonical_aa_atom37(
        *(torch.as_tensor(t, device=torch_device) for t in ubiquitin_atomworks()),
        optimize_hydrogens=False,
    )
    bound = EnergyTensorPlan.from_pose(pose).bind(device=torch_device)
    heavy = bound.heavy_coords(pose).detach().clone()
    full = bound.optimize_hydrogens(bound.complete(heavy), seed=0).double()
    torch.testing.assert_close(bound(heavy, seed=0), bound.scorer(full))
    pose_min = _lbfgs(full.requires_grad_(), lambda x: bound.scorer(x).sum(), 100)
    heavy_min = _lbfgs(heavy.requires_grad_(), lambda x: bound(x, seed=0).sum(), 100)
    assert abs(heavy_min - pose_min) < 5, (heavy_min, pose_min)
