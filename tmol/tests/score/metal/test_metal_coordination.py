"""Torch-specific coordination editing and bridging restraints."""

import torch

from tests.scientific.io.metal_fixtures import FIXTURE_DIR, residue_index, metal_bonds
from tests.scientific.score import metal_oracle
from tests.scientific.score.metal_oracle import global_index
from tmol.io._pose_stack_construction import (
    _add_metal_coordination,
    _remove_metal_coordination,
)
from tmol import (
    atom_array_from_file,
    pose_stack_from_atom_array,
)
from tmol.score._standard_terms import MetalCoordinationEnergyTerm


def render(term, pose_stack, block_pair=False):
    for bt in pose_stack.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose_stack.packed_block_types)
    term.setup_poses(pose_stack)
    if block_pair:
        return term.render_block_pair_scoring_module(pose_stack)
    return term.render_whole_pose_scoring_module(pose_stack)


def metal_atom(pose_stack, block):
    bt = pose_stack.packed_block_types.active_block_types[
        pose_stack.block_type_ind64[0, block]
    ]
    return bt.atom_to_idx[bt.metal_sites[0].metal_atom]


def bridged_sod(device):
    """3F7L with His61 ND1 bonded to both its zinc and the copper."""
    structure = atom_array_from_file(FIXTURE_DIR / "cu_zn_sod_3f7l.cif.zst")
    pose_stack, context = pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        return_context=True,
        optimize_hydrogens=False,
    )
    cu, zn, his61, his118 = (
        residue_index(pose_stack, "A", r) for r in (201, 203, 61, 118)
    )
    (site,) = [
        k
        for (m, k), (d, _) in metal_bonds(pose_stack).items()
        if m == cu and d == his118
    ]
    co = context.canonical_ordering
    opened = _remove_metal_coordination(co, pose_stack, 0, cu, site)
    return _add_metal_coordination(co, opened, 0, cu, his61, "ND1", site=site), cu, zn


def test_bridge_matches_oracle(default_database, torch_device):
    pose_stack, cu, zn = bridged_sod(torch_device)
    rows, _ = metal_oracle.bridges(default_database, pose_stack)
    assert [(b1, b2) for _, b1, _, b2, _ in rows] in ([(cu, zn)], [(zn, cu)])

    term = MetalCoordinationEnergyTerm(default_database, device=torch_device)
    coords = pose_stack.coords.detach().clone().double()
    # bring the zinc inside the wall
    cu_at, zn_at = (
        global_index(pose_stack, 0, b, metal_atom(pose_stack, b)) for b in (cu, zn)
    )
    toward = coords[0, cu_at] - coords[0, zn_at]
    coords[0, zn_at] += toward * (1 - 1.5 / float(toward.norm()))
    coords.requires_grad_(True)

    expected = metal_oracle.block_pair_energies(
        torch, default_database, pose_stack, coords
    )
    lo, hi = min(cu, zn), max(cu, zn)
    assert float(expected[0, lo, hi]) > 1.0
    (expected_grad,) = torch.autograd.grad(expected.sum(), coords)

    whole = render(term, pose_stack)(coords)
    torch.testing.assert_close(whole[0], expected.sum(dim=(1, 2)))
    (grad,) = torch.autograd.grad(whole.sum(), coords)
    torch.testing.assert_close(grad, expected_grad)
    # the wall pushes the zinc away from the copper
    assert float(grad[0, zn_at] @ toward) > 0

    pairs = render(term, pose_stack, block_pair=True)(coords)
    torch.testing.assert_close(pairs[0], expected)


def test_bridge_is_zero_beyond_its_floor(default_database, torch_device):
    pose_stack, cu, zn = bridged_sod(torch_device)
    coords = pose_stack.coords.detach().clone().double()
    rows, params = metal_oracle.bridges(default_database, pose_stack)
    (_, b1, m1, b2, m2), row = rows[0], params[0]
    a = coords[0, global_index(pose_stack, 0, b1, m1)]
    b = coords[0, global_index(pose_stack, 0, b2, m2)]
    assert (
        float(metal_oracle.bridge_energies(torch, a, b, torch.tensor(row).to(a))) == 0.0
    )


def test_bridge_movable_blocks_keeps_external_bridge(default_database, torch_device):
    """Moving one metal of a 2-hop donor-bridged pair keeps bridge energy and grad."""
    import tmol

    pose_stack, cu, zn = bridged_sod(torch_device)
    coords = pose_stack.coords.detach().clone()
    cu_at, zn_at = (
        global_index(pose_stack, 0, b, metal_atom(pose_stack, b)) for b in (cu, zn)
    )
    toward = coords[0, cu_at] - coords[0, zn_at]
    coords[0, zn_at] += toward * (1 - 1.5 / float(toward.norm()))
    pose_stack = pose_stack.replace(coords=coords)

    sfxn = tmol.ScoreFunction(default_database, device=torch_device)
    sfxn.set_weight(tmol.ScoreType.metal_coordination, 1.0)
    full = sfxn.render_whole_pose_scoring_module(pose_stack)
    c_full = pose_stack.coords.detach().clone().requires_grad_(True)
    e_full = full(c_full)
    (g_full,) = torch.autograd.grad(e_full.sum(), c_full)
    bp_full = sfxn.render_block_pair_scoring_module(pose_stack)(pose_stack.coords)
    lo, hi = min(cu, zn), max(cu, zn)
    assert float(bp_full[0, lo, hi]) > 1.0

    types = pose_stack.packed_block_types.active_block_types
    for metal_block in (cu, zn):
        mb = torch.zeros(
            (1, pose_stack.max_n_blocks), dtype=torch.bool, device=torch_device
        )
        mb[0, metal_block] = True
        masked = sfxn.render_whole_pose_scoring_module(pose_stack, movable_blocks=mb)
        c_m = pose_stack.coords.detach().clone().requires_grad_(True)
        e_m = masked(c_m)
        (g_m,) = torch.autograd.grad(e_m.sum(), c_m)
        off = int(pose_stack.block_coord_offset[0, metal_block])
        n_atoms = types[int(pose_stack.block_type_ind[0, metal_block])].n_atoms
        torch.testing.assert_close(e_m, e_full, rtol=1e-5, atol=1e-4)
        torch.testing.assert_close(
            g_m[0, off : off + n_atoms],
            g_full[0, off : off + n_atoms],
            rtol=1e-5,
            atol=1e-4,
        )
        bp_m = sfxn.render_block_pair_scoring_module(pose_stack, movable_blocks=mb)(
            pose_stack.coords
        )
        torch.testing.assert_close(
            bp_m[:, metal_block, :], bp_full[:, metal_block, :], rtol=1e-5, atol=1e-4
        )
        torch.testing.assert_close(
            bp_m[:, :, metal_block], bp_full[:, :, metal_block], rtol=1e-5, atol=1e-4
        )
