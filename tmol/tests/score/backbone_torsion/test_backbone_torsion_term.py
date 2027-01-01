import math

import attr
import numpy as np
import pytest
import torch

from tmol import PackerPalette, PackerTask, pose_stack_from_file
from tmol.pack import (
    IncludeCurrentSampler,
    SetPackerTask,
    build_rotamers,
    create_dunbrack_sampler_from_database,
)
from tmol.score import BackboneTorsionEnergyTerm

_tc = torch.testing.assert_close


def _ubq_pose(pdb, dev, **kw):
    return pose_stack_from_file(pdb, device=dev, optimize_hydrogens=False, **kw)


def _fp64_leaf(coords):
    return coords.to(torch.float64).detach().requires_grad_(True)


def _setup_backbone_term(pose, db, dev):
    term = BackboneTorsionEnergyTerm(param_db=db, device=dev)
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    return term


def _check_grad_and_noncontig(coords, loss_fn):
    loss = loss_fn(coords)
    (grad,) = torch.autograd.grad(loss, coords)
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    nc = coords.detach().transpose(-2, -1).contiguous().transpose(-2, -1)
    nc.requires_grad_(True)
    assert not nc.is_contiguous()
    loss_nc = loss_fn(nc)
    (grad_nc,) = torch.autograd.grad(loss_nc, nc)
    _tc(loss_nc, loss, rtol=1e-12, atol=1e-12)
    _tc(grad_nc, grad, rtol=1e-12, atol=1e-12)
    return grad


def _check_central_fd(coords, grad, loss_fn, indices, eps=1e-6):
    base = coords.detach()
    with torch.no_grad():
        for idx in indices:
            for ax in range(3):
                p, m = base.clone(), base.clone()
                p[(*idx, ax)] += eps
                m[(*idx, ax)] -= eps
                fd = (loss_fn(p) - loss_fn(m)) / (2.0 * eps)
                _tc(grad[(*idx, ax)], fd, rtol=1e-5, atol=1e-6)


def test_annotate_restypes(
    fresh_default_packed_block_types, default_database, torch_device
):
    term = BackboneTorsionEnergyTerm(param_db=default_database, device=torch_device)
    pbt = fresh_default_packed_block_types
    tables = term.setup_packed_block_types(pbt)
    assert hasattr(pbt, "_backbone_torsion_annotation")
    assert all(t.device == torch_device for t in tables)
    # The packed annotation is reused, not rebuilt.
    rep = term.setup_packed_block_types(pbt)
    assert all(a is b for a, b in zip(tables, rep))


def test_reject_incomplete_omega_table(ubq_pdb, default_database, torch_device):
    pose = _ubq_pose(ubq_pdb, torch_device)
    # A private database keeps the broken tables out of shared annotations.
    term = BackboneTorsionEnergyTerm(
        param_db=attr.evolve(default_database), device=torch_device
    )
    prepare = term.prepare_native

    def incomplete(pbt):
        *tables, omega_params = prepare(pbt)
        return (*tables, omega_params[:-1])

    term.prepare_native = incomplete
    term.setup_poses(pose)
    term.setup_packed_block_types(pose.packed_block_types)
    scorer = term.render_whole_pose_scoring_module(pose)
    with pytest.raises((ValueError, RuntimeError), match="buffer shape mismatch"):
        scorer(pose.coords)


@pytest.mark.parametrize("grid_size", [1, 2, 3])
def test_small_periodic_rama_tables_preserve_constant_energy_and_zero_gradient(
    ubq_pdb, default_database, torch_device, grid_size
):
    ev, rama = attr.evolve, default_database.scoring.rama
    step, sh = 2.0 * math.pi / grid_size, (grid_size, grid_size)
    tbls = tuple(
        ev(
            r,
            table=np.full(sh, float(i + 1), dtype=np.float32),
            bbstep=(step, step),
            bbstart=(0.0, 0.0),
        )
        for i, r in enumerate(rama.rama_tables)
    )
    sc_db = ev(default_database.scoring, rama=ev(rama, rama_tables=tbls))
    db = ev(default_database, scoring=sc_db)
    pose = _ubq_pose(ubq_pdb, torch_device)
    term = _setup_backbone_term(pose, db, torch_device)
    coords = _fp64_leaf(pose.coords)
    vals = term.render_whole_pose_scoring_module(pose)(coords)
    (grad,) = torch.autograd.grad(vals[0].sum(), coords)
    tol = 1e-12 if grid_size == 1 else 1e-4
    exp = torch.tensor(830.0, device=torch_device, dtype=torch.float64)
    _tc(vals[0].sum(), exp, rtol=0.0, atol=tol)
    assert grad.abs().max().item() < tol


@pytest.mark.parametrize("block_pair", [False, True])
def test_whole_pose_fp64_gradient_and_noncontiguous_coords(
    ubq_pdb, default_database, torch_device, block_pair
):
    pose = _ubq_pose(ubq_pdb, torch_device, residue_end=22)
    term = _setup_backbone_term(pose, default_database, torch_device)
    mname = (
        "render_block_pair_scoring_module"
        if block_pair
        else "render_whole_pose_scoring_module"
    )
    sc = getattr(term, mname)(pose)
    coords = _fp64_leaf(pose.coords)
    w = torch.tensor([1.3, 0.7], device=torch_device, dtype=torch.float64)

    def loss_fn(c):
        v = sc(c)
        return (v * w.view((2,) + (1,) * (v.ndim - 1))).sum()

    grad = _check_grad_and_noncontig(coords, loss_fn)
    # Central finite-difference oracle on N-term, interior, pre-Pro/Pro, and C-term atoms.
    offs = pose.block_coord_offset[0].tolist()
    atoms = [(0, offs[r] + a) for r in (0, 1, 9, 17, 18, 20, 21) for a in range(3)]
    _check_central_fd(coords, grad, loss_fn, atoms)


def test_rotamer_scoring_matches_whole_pose_and_fp64_finite_differences(
    ubq_pdb, default_database, torch_device
):
    pose = _ubq_pose(
        ubq_pdb, torch_device, residue_end=10, missing_density_distance_threshold=0.0
    )

    def make_rots(*samplers):
        task = PackerTask(pose, PackerPalette())
        task.restrict_to_repacking()
        for s in samplers:
            task.add_conformer_sampler(s)
        st = SetPackerTask.from_packer_task(task)
        return build_rotamers(pose, st, pose.packed_block_types.chem_db)

    # Single-rotamer parity against whole-pose scoring.
    p_cur, r_cur = make_rots(IncludeCurrentSampler())
    t_cur = _setup_backbone_term(p_cur, default_database, torch_device)
    whole = t_cur.render_whole_pose_scoring_module(p_cur)(
        p_cur.coords.to(torch.float64)
    )
    rot_v, _ = t_cur.render_rotamer_scoring_module(p_cur, r_cur)(
        r_cur.coords.to(torch.float64)
    )
    _tc(rot_v.sum(dim=1), whole.squeeze(1), rtol=1e-10, atol=1e-10)

    # Multi-rotamer warp-coalesced FP64 gradient oracle + non-contiguous check.
    dun = create_dunbrack_sampler_from_database(default_database, device=torch_device)
    p_m, r_m = make_rots(IncludeCurrentSampler(), dun)
    t_m = _setup_backbone_term(p_m, default_database, torch_device)
    rot_sc = t_m.render_rotamer_scoring_module(p_m, r_m)
    rc = _fp64_leaf(r_m.coords)
    w = torch.tensor([1.1, 0.9], device=torch_device, dtype=torch.float64).view(2, 1)

    def rot_loss(c):
        vals, _ = rot_sc(c)
        return (vals * w).sum()

    grad = _check_grad_and_noncontig(rc, rot_loss)
    nz = torch.nonzero(grad.abs().sum(dim=1) > 1e-6, as_tuple=False)[:, 0]
    assert nz.numel() >= 6
    mid = nz.numel() // 2
    idx = nz[:4].tolist() + nz[mid : mid + 2].tolist() + nz[-4:].tolist()
    _check_central_fd(rc, grad, rot_loss, [(i,) for i in idx])


@pytest.mark.parametrize(
    "missing_phi", [True, False], ids=["cis-omega", "collinear-trans"]
)
def test_unmerged_gradients_ignore_zero_scale_torsions(
    ubq_pdb, default_database, torch_device, missing_phi
):
    pose = _ubq_pose(ubq_pdb, torch_device, residue_end=3)
    term = _setup_backbone_term(pose, default_database, torch_device)
    whole = term.render_whole_pose_scoring_module(pose)
    pairs = term.render_block_pair_scoring_module(pose)
    x = pose.coords.detach().double().squeeze(0)

    def atom(b, name):
        return (
            int(pose.block_coord_offset[0, b]) + pose.block_type(0, b).atom_to_idx[name]
        )

    ca, c, n, nca = atom(1, "CA"), atom(1, "C"), atom(2, "N"), atom(2, "CA")
    if missing_phi:
        # Non-planar cis omega depends on none of the missing atom's coordinates.
        pts, ch, ats = [(0, 1, 0), (0, 0, 0), (1, 0, 0), (1, 1, 1)], 1, [ca]
    else:
        # Collinear final three atoms yield zero normal; triple product picks trans branch.
        pts = [(1 + 2**-52, 1, 5), (0, 0, 0), (-1, -1, -1), (-2, -2, 0)]
        ch, ats = 0, [c, n]
    x[[ca, c, n, nca]] = x.new_tensor(pts)

    x.requires_grad_()
    exp = torch.autograd.grad(pairs(x[None])[ch, 0, 1, 2], x)[0][ats]
    assert torch.isfinite(exp).all() and exp.abs().max() > 0
    with torch.no_grad():
        if missing_phi:
            x[atom(0, "C")] = math.nan
        else:
            x[nca, 2] = -2

    # Only the last bond is movable; inspect raw Jacobian channels before autograd sums them.
    tail = whole._static_tail_for_coords(x)
    movable = x.new_tensor([[0, 0, 1]], dtype=torch.int32)
    _, jac = whole.term_score_poses(x, *tail[:-2], movable, tail[-1])
    assert torch.isnan(jac[1 - ch, ats]).all()
    _tc(jac[ch, ats], exp, rtol=1e-12, atol=1e-12)
