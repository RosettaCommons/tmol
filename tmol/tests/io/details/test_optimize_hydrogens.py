import copy

import torch

from tests.scientific.io.hydrogens import his68_as_his_d
from tmol import beta2016_score_function, pose_stack_from_atom_array
from tmol.io.details._missing_atoms import _build_coords_from_icoors
from tmol.io.details._missing_atoms import (
    _block_atoms,
    _optimize_hydrogens,
    _resolve_uaids,
)
from tmol.numeric import coord_dihedrals
from tmol.pack._pack_rotamers import _build_missing_sidechains

_close = torch.testing.assert_close


def _atoms_named(pose, res_name, atom_name):
    """(pose, block, block atom, pose atom) of each atom_name in a res_name block."""
    pbt = pose.packed_block_types
    rows = [
        (0, b, a, int(pose.block_coord_offset[0, b]) + a)
        for b, t in enumerate(pose.block_type_ind[0].tolist())
        if t >= 0
        and (bt := pbt.active_block_types[t]).base_name == res_name
        and (a := bt.atom_to_idx.get(atom_name)) is not None
    ]
    return torch.tensor(rows, dtype=torch.int64, device=pose.device).unbind(1)


def _is_hydrogen(pose):
    """Whether each real atom of a pose, in pose order, is a hydrogen."""
    p, b, a = _block_atoms(pose)
    return pose.packed_block_types.atom_is_hydrogen[
        pose.block_type_ind64[p, b], a
    ].bool()


def _primary_frame_dihedral(pose, coords, p, b, a, i):
    uaids = pose.packed_block_types.build_missing_leaf_atom_icoor_ann.anc_uaids
    types, c = pose.block_type_ind64[p, b], coords.double()
    f0, f1, f2 = (_resolve_uaids(pose, p, b, uaids[types, a, k]) for k in range(3))
    return coord_dihedrals(c[p, f2], c[p, f1], c[p, f0], c[p, i]).float()


def _pose(atoms, device):
    return pose_stack_from_atom_array(atoms, device=device, optimize_hydrogens=False)


def _with_grad_coords(pose):
    coords = pose.coords.detach().clone().requires_grad_(True)
    out = copy.copy(pose)
    out.coords = coords
    return out, coords


def _pack(pose, sfxn, *, flip_NHQ, **kw):
    mask = torch.zeros_like(pose.block_type_ind64, dtype=torch.bool)
    return _build_missing_sidechains(
        pose, sfxn, None, mask, has_missing_atoms=False, seed=0, flip_NHQ=flip_NHQ, **kw
    )


def _assert_grad_parent(opt_c, c, moved_i, old_i, par_i, thr, allow_unused=False):
    moved = (opt_c[0, moved_i] - c[0, old_i]).norm(dim=-1) > thr
    assert torch.any(moved)
    (grad,) = torch.autograd.grad(
        opt_c[0, moved_i[moved]].sum(), c, allow_unused=allow_unused
    )
    assert torch.count_nonzero(grad[0, old_i[moved]]) == 0
    assert torch.all(grad[0, par_i[moved]].abs().sum(-1) > 0)


def test_dihedrals_replace_stored_phi(biotite_1ubq, torch_device):
    pose = _pose(biotite_1ubq, torch_device)
    p, b, a, i = _atoms_named(pose, "SER", "HG")
    pbt, coords = pose.packed_block_types, pose.coords.clone()
    coords[p, i] = torch.nan
    targets = torch.zeros(
        (*pose.block_type_ind.shape, pbt.max_n_atoms),
        dtype=torch.bool,
        device=torch_device,
    )
    targets[p, b, a] = True

    def build(dihedrals=None):
        return _build_coords_from_icoors(
            pbt,
            coords,
            targets,
            torch.isnan(coords).any(-1),
            pose.block_coord_offset,
            pose.block_type_ind,
            pose.inter_residue_connections,
            dihedrals=dihedrals,
        )

    default = build()
    unchanged = torch.full_like(coords[..., 0], torch.nan)
    _close(build(unchanged), default)

    wanted = torch.linspace(-3.0, 3.0, i.shape[0], device=torch_device)
    dihedrals = unchanged.clone()
    dihedrals[p, i] = wanted
    built = build(dihedrals)
    _close(_primary_frame_dihedral(pose, built, p, b, a, i), wanted, atol=1e-4, rtol=0)
    # Every other atom is copied, and the bond to the parent keeps its length.
    others = torch.ones_like(built[..., 0], dtype=torch.bool)
    others[p, i] = False
    _close(built[others], default[others], equal_nan=True)
    og = _atoms_named(pose, "SER", "OG")[3]
    _close(
        (built[p, i] - built[p, og]).norm(dim=-1),
        (default[p, i] - default[p, og]).norm(dim=-1),
    )


def test_optimized_hydrogens_match_packing_and_carry_gradients(
    biotite_1ubq, torch_device
):
    pose, sfxn = _pose(biotite_1ubq, torch_device), beta2016_score_function(
        device=torch_device
    )
    packed = _pack(pose, sfxn, flip_NHQ=False, optimize_hydrogens=True)
    pose, coords = _with_grad_coords(pose)
    opt, layout = _optimize_hydrogens(pose, sfxn, seed=0)
    assert layout is None

    real, is_h = opt.real_atoms, _is_hydrogen(opt)
    _close(opt.coords[real], packed.coords[real], atol=1e-3, rtol=0)
    # No NHQ flips: types (histidine tautomers) and every heavy atom stay put.
    _close(opt.block_type_ind, pose.block_type_ind)
    _close(opt.coords[real][~is_h], coords.detach()[real][~is_h], rtol=0, atol=0)
    # A hydroxyl hydrogen optH turned follows the atoms it is built from.
    hg, og = _atoms_named(opt, "SER", "HG")[3], _atoms_named(opt, "SER", "OG")[3]
    _assert_grad_parent(opt.coords, coords, hg, hg, og, 1e-3, allow_unused=True)


def test_optimized_flips_match_packing_and_carry_gradients(biotite_1ubq, torch_device):
    pose = _pose(his68_as_his_d(biotite_1ubq), torch_device)
    sfxn = beta2016_score_function(device=torch_device)
    packed = _pack(pose, sfxn, flip_NHQ=True)
    given, coords = _with_grad_coords(pose)
    opt, new_for_old = _optimize_hydrogens(given, sfxn, seed=0, flip_NHQ=True)

    # His68 changed tautomer, so the layout is the packed pose's.
    _close(opt.block_type_ind, packed.block_type_ind)
    assert not torch.equal(opt.block_type_ind, pose.block_type_ind)
    real = opt.real_atoms
    _close(opt.coords[real], packed.coords[real], atol=1e-3, rtol=0)
    # A flipped amide oxygen follows the atoms it is built from.
    old_od1, old_cg = (
        _atoms_named(pose, "ASN", "OD1")[3],
        _atoms_named(pose, "ASN", "CG")[3],
    )
    od1, cg = new_for_old[0, old_od1], new_for_old[0, old_cg]
    _close(opt.coords[0, cg], coords.detach()[0, old_cg], rtol=0, atol=0)
    _assert_grad_parent(opt.coords, coords, od1, old_od1, old_cg, 0.5)


def test_build_optimizes_hydrogens_differentiably(biotite_1ubq, torch_device):
    from tmol.io import build_context_from_atom_array, canonical_form_from_biotite
    from tmol.io._pose_stack_from_biotite import (
        _pose_stack_from_canonical_form_and_context,
    )

    ctx = build_context_from_atom_array(biotite_1ubq, device=torch_device)
    cf = canonical_form_from_biotite(
        biotite_1ubq, device=torch_device, canonical_ordering=ctx.canonical_ordering
    )
    coords = cf.coords.clone().requires_grad_(True)
    cf.coords = coords
    pose, details = _pose_stack_from_canonical_form_and_context(
        cf,
        ctx,
        optimize_hydrogens=True,
        atom37_coords=None,
        backprop_compatible_rebuild=True,
        return_atom_mapping=True,
        packer_seed=0,
    )
    assert torch.isfinite(pose.coords[pose.real_atoms]).all()
    pose.coords[pose.real_atoms].sum().backward()
    assert torch.count_nonzero(coords.grad) > 0

    # Mapping points each input atom at the pose atom it became.
    can, ps = details["can_atom_mapping"], details["ps_atom_mapping"]
    src = cf.coords[can[:, 0], can[:, 1], can[:, 2]]
    given = torch.isfinite(src).all(-1)
    moved = (pose.coords[ps[:, 0], ps[:, 1]] - src).norm(dim=-1) > 1e-3
    assert torch.count_nonzero(given & ~moved) > 0.9 * torch.count_nonzero(given)


def test_minimized_hydrogens_lower_the_energy_and_keep_gradients(
    biotite_1ubq, torch_device
):
    pose, coords = _with_grad_coords(_pose(biotite_1ubq, torch_device))
    sfxn = beta2016_score_function(device=torch_device)
    sampled, _ = _optimize_hydrogens(pose, sfxn, seed=0)
    minimized, _ = _optimize_hydrogens(pose, sfxn, seed=0, minimize=True)

    def energy(p):
        return sfxn.render_whole_pose_scoring_module(p)(p.coords.detach()).sum()

    assert energy(minimized) < energy(sampled)
    _close(minimized.block_type_ind, sampled.block_type_ind)
    real, is_h = minimized.real_atoms, _is_hydrogen(minimized)
    shift = (minimized.coords[real] - sampled.coords[real]).norm(dim=-1)
    assert torch.any(shift[is_h] > 1e-2)
    _close(minimized.coords[real][~is_h], sampled.coords[real][~is_h])
    minimized.coords[real].sum().backward()
    assert torch.isfinite(coords.grad).all() and torch.count_nonzero(coords.grad) > 0
