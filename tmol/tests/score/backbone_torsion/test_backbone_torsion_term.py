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


def test_annotate_restypes(
    fresh_default_packed_block_types, default_database, torch_device
):
    backbone_torsion_energy = BackboneTorsionEnergyTerm(
        param_db=default_database, device=torch_device
    )

    pbt = fresh_default_packed_block_types
    tables = backbone_torsion_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "_backbone_torsion_annotation")
    assert all(t.device == torch_device for t in tables)
    # The packed annotation is reused, not rebuilt.
    repeated = backbone_torsion_energy.setup_packed_block_types(pbt)
    assert all(a is b for a, b in zip(tables, repeated))


def test_reject_incomplete_omega_table(ubq_pdb, default_database, torch_device):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    # A private database keeps the broken tables out of shared annotations.
    database = attr.evolve(default_database)
    term = BackboneTorsionEnergyTerm(param_db=database, device=torch_device)
    prepare = term.prepare_native

    def incomplete(pbt):
        # Keep the dtype and rank valid but omit one table's grid parameters.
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
    rama = default_database.scoring.rama
    step = 2.0 * math.pi / grid_size
    tables = tuple(
        attr.evolve(
            row,
            table=np.full((grid_size, grid_size), float(idx + 1), dtype=np.float32),
            bbstep=(step, step),
            bbstart=(0.0, 0.0),
        )
        for idx, row in enumerate(rama.rama_tables)
    )
    local_db = attr.evolve(
        default_database,
        scoring=attr.evolve(
            default_database.scoring, rama=attr.evolve(rama, rama_tables=tables)
        ),
    )
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    term = BackboneTorsionEnergyTerm(param_db=local_db, device=torch_device)
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    scorer = term.render_whole_pose_scoring_module(pose)

    coords = pose.coords.to(torch.float64).detach().requires_grad_(True)
    values = scorer(coords)
    (grad,) = torch.autograd.grad(values[0].sum(), coords)

    expected = torch.tensor(830.0, device=torch_device, dtype=torch.float64)
    tol = 1e-12 if grid_size == 1 else 1e-4
    torch.testing.assert_close(values[0].sum(), expected, rtol=0.0, atol=tol)
    assert grad.abs().max().item() < tol


def _setup_backbone_term(pose, default_database, torch_device):
    term = BackboneTorsionEnergyTerm(param_db=default_database, device=torch_device)
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    return term


@pytest.mark.parametrize("block_pair", [False, True])
def test_whole_pose_fp64_gradient_and_noncontiguous_coords(
    ubq_pdb, default_database, torch_device, block_pair
):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=22,
        optimize_hydrogens=False,
    )
    term = _setup_backbone_term(pose, default_database, torch_device)
    scorer = (
        term.render_block_pair_scoring_module(pose)
        if block_pair
        else term.render_whole_pose_scoring_module(pose)
    )

    coords = pose.coords.to(torch.float64).detach().requires_grad_(True)
    weights = torch.tensor([1.3, 0.7], device=torch_device, dtype=torch.float64)

    def weighted_loss(c):
        vals = scorer(c)
        return (vals * weights.view((2,) + (1,) * (vals.ndim - 1))).sum()

    loss = weighted_loss(coords)
    (grad,) = torch.autograd.grad(loss, coords)
    assert torch.isfinite(loss)
    assert torch.isfinite(grad).all()

    # Check non-contiguous coordinate layout produces identical values and gradients.
    noncontig = (
        coords.detach()
        .transpose(1, 2)
        .contiguous()
        .transpose(1, 2)
        .requires_grad_(True)
    )
    assert not noncontig.is_contiguous()
    loss_nc = weighted_loss(noncontig)
    (grad_nc,) = torch.autograd.grad(loss_nc, noncontig)
    torch.testing.assert_close(loss_nc, loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad_nc, grad, rtol=1e-12, atol=1e-12)

    # Central finite-difference oracle on N-term, canonical interior, pre-Pro/Pro,
    # and C-term backbone atoms.
    offsets = pose.block_coord_offset[0].tolist()
    sample_residues = [0, 1, 9, 17, 18, 20, 21]
    eps = 1e-6
    base = coords.detach()
    with torch.no_grad():
        for res in sample_residues:
            base_atom = offsets[res]
            for atom_local in range(3):
                atom_idx = base_atom + atom_local
                for axis in range(3):
                    p = base.clone()
                    p[0, atom_idx, axis] += eps
                    m = base.clone()
                    m[0, atom_idx, axis] -= eps
                    fd = (weighted_loss(p) - weighted_loss(m)) / (2.0 * eps)
                    torch.testing.assert_close(
                        grad[0, atom_idx, axis], fd, rtol=1e-5, atol=1e-6
                    )


def test_rotamer_scoring_matches_whole_pose_and_fp64_finite_differences(
    ubq_pdb, default_database, torch_device
):
    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    # Single-rotamer parity against whole-pose scoring.
    task_cur = PackerTask(pose, PackerPalette())
    task_cur.restrict_to_repacking()
    task_cur.add_conformer_sampler(IncludeCurrentSampler())
    pose_cur, rot_cur = build_rotamers(
        pose,
        SetPackerTask.from_packer_task(task_cur),
        pose.packed_block_types.chem_db,
    )
    term_cur = _setup_backbone_term(pose_cur, default_database, torch_device)
    whole_vals = term_cur.render_whole_pose_scoring_module(pose_cur)(
        pose_cur.coords.to(torch.float64)
    )
    rot_vals, _ = term_cur.render_rotamer_scoring_module(pose_cur, rot_cur)(
        rot_cur.coords.to(torch.float64)
    )
    torch.testing.assert_close(
        rot_vals.sum(dim=1), whole_vals.squeeze(1), rtol=1e-10, atol=1e-10
    )

    # Multi-rotamer warp-coalesced FP64 gradient oracle + non-contiguous check.
    task_multi = PackerTask(pose, PackerPalette())
    task_multi.restrict_to_repacking()
    task_multi.add_conformer_sampler(IncludeCurrentSampler())
    task_multi.add_conformer_sampler(
        create_dunbrack_sampler_from_database(default_database, device=torch_device)
    )
    pose_multi, rot_multi = build_rotamers(
        pose,
        SetPackerTask.from_packer_task(task_multi),
        pose.packed_block_types.chem_db,
    )
    term_multi = _setup_backbone_term(pose_multi, default_database, torch_device)
    rot_scorer = term_multi.render_rotamer_scoring_module(pose_multi, rot_multi)

    rcoords = rot_multi.coords.to(torch.float64).detach().requires_grad_(True)
    weights = torch.tensor([1.1, 0.9], device=torch_device, dtype=torch.float64)

    def rot_loss(c):
        vals, _ = rot_scorer(c)
        return (vals * weights.view(2, 1)).sum()

    loss = rot_loss(rcoords)
    (grad,) = torch.autograd.grad(loss, rcoords)
    assert torch.isfinite(loss)
    assert torch.isfinite(grad).all()

    rcoords_nc = (
        rcoords.detach()
        .transpose(0, 1)
        .contiguous()
        .transpose(0, 1)
        .requires_grad_(True)
    )
    assert not rcoords_nc.is_contiguous()
    loss_nc = rot_loss(rcoords_nc)
    (grad_nc,) = torch.autograd.grad(loss_nc, rcoords_nc)
    torch.testing.assert_close(loss_nc, loss, rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(grad_nc, grad, rtol=1e-12, atol=1e-12)

    # Check a representative set of rotamer atoms with nonzero backbone gradients.
    nonzero_atoms = torch.nonzero(grad.abs().sum(dim=1) > 1e-6, as_tuple=False)[:, 0]
    assert nonzero_atoms.numel() >= 6
    mid = nonzero_atoms.numel() // 2
    sample_atoms = (
        nonzero_atoms[:4].tolist()
        + nonzero_atoms[mid : mid + 2].tolist()
        + nonzero_atoms[-4:].tolist()
    )
    eps = 1e-6
    base = rcoords.detach()
    with torch.no_grad():
        for atom_idx in sample_atoms:
            for axis in range(3):
                p = base.clone()
                p[atom_idx, axis] += eps
                m = base.clone()
                m[atom_idx, axis] -= eps
                fd = (rot_loss(p) - rot_loss(m)) / (2.0 * eps)
                torch.testing.assert_close(
                    grad[atom_idx, axis], fd, rtol=1e-5, atol=1e-6
                )


@pytest.mark.parametrize(
    "missing_phi", [True, False], ids=["cis-omega", "collinear-trans"]
)
def test_unmerged_gradients_ignore_zero_scale_torsions(
    ubq_pdb, default_database, torch_device, missing_phi
):
    pose = pose_stack_from_file(
        ubq_pdb, device=torch_device, residue_end=3, optimize_hydrogens=False
    )
    term = _setup_backbone_term(pose, default_database, torch_device)
    whole = term.render_whole_pose_scoring_module(pose)
    pairs = term.render_block_pair_scoring_module(pose)
    x = pose.coords.detach().double().squeeze(0)

    def atom(block, name):
        return (
            int(pose.block_coord_offset[0, block])
            + pose.block_type(0, block).atom_to_idx[name]
        )

    ca, c, n, next_ca = atom(1, "CA"), atom(1, "C"), atom(2, "N"), atom(2, "CA")
    if missing_phi:
        # Non-planar cis omega depends on none of the missing atom's coordinates.
        x[[ca, c, n, next_ca]] = x.new_tensor(
            [(0, 1, 0), (0, 0, 0), (1, 0, 0), (1, 1, 1)]
        )
        channel, atoms = 1, [ca]
    else:
        # After making the last three atoms collinear, the final normal is zero.
        # The triple product rounds to nonzero, selecting the trans branch at ±pi/2.
        x[[ca, c, n, next_ca]] = x.new_tensor(
            [(1 + 2**-52, 1, 5), (0, 0, 0), (-1, -1, -1), (-2, -2, 0)]
        )
        channel, atoms = 0, [c, n]

    # Reference: one block pair and channel, with nonsingular coordinates.
    x.requires_grad_()
    expected = torch.autograd.grad(pairs(x[None])[channel, 0, 1, 2], x)[0][atoms]
    assert torch.isfinite(expected).all() and expected.abs().max() > 0
    with torch.no_grad():
        if missing_phi:
            x[atom(0, "C")] = math.nan
        else:
            x[next_ca, 2] = -2

    # Only the last bond is movable. Inspect its two raw Jacobian channels
    # before autograd sums them. The active singular derivative stays undefined.
    tail = whole._static_tail_for_coords(x)
    movable = x.new_tensor([[0, 0, 1]], dtype=torch.int32)
    _, jac = whole.term_score_poses(x, *tail[:-2], movable, tail[-1])
    assert torch.isnan(jac[1 - channel, atoms]).all()
    torch.testing.assert_close(jac[channel, atoms], expected, rtol=1e-12, atol=1e-12)
