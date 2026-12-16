"""Torch-specific coordination editing, autograd and sparse rotamer scoring."""

import pytest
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
    pose_stack_from_file,
    PackerPalette,
    PackerTask,
)
from tmol.pack import SetPackerTask, build_rotamers
from tmol.score.metal._metal_coordination_term import MetalCoordinationEnergyTerm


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


def test_oracle_gradcheck():
    torch.manual_seed(0)
    n = 5
    metal = torch.randn(n, 3, dtype=torch.float64, requires_grad=True)
    donor = torch.randn(n, 3, dtype=torch.float64, requires_grad=True)
    virt = torch.randn(n, 3, dtype=torch.float64, requires_grad=True)
    has_virt = torch.tensor([True, True, False, True, False])
    site_params = torch.tensor([[2.1, -1.0, 0.1, 0.25]] * n, dtype=torch.float64)
    fan_params = torch.tensor([[2.1, 0.05]] * n, dtype=torch.float64)
    torch.autograd.gradcheck(
        lambda m, d, v: metal_oracle.site_energies(
            torch, m, d, v, has_virt, site_params
        ),
        (metal, donor, virt),
    )
    torch.autograd.gradcheck(
        lambda a, b: metal_oracle.fan_energies(a, b, fan_params), (metal, donor)
    )


def test_rotamer_scores_match_oracle(default_database, dun_sampler, torch_device):
    """Every metal-rotamer x donor-rotamer pair, and each metal's fan."""
    pose_stack = pose_stack_from_atom_array(
        atom_array_from_file(FIXTURE_DIR / "zn_tetrahedral_3ks3.cif.zst"),
        device=torch_device,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )
    task = PackerTask(pose_stack, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(dun_sampler)
    task = SetPackerTask.from_packer_task(task)
    pose_stack, rotamer_set = build_rotamers(
        pose_stack, task, pose_stack.packed_block_types.chem_db
    )
    term = MetalCoordinationEnergyTerm(default_database, device=torch_device)
    render(term, pose_stack)
    scorer = term.render_rotamer_scoring_module(pose_stack, rotamer_set)
    energies = scorer.forward_split(rotamer_set.coords).coalesce()
    _, pose_ind, rot1, rot2 = energies.indices().cpu()
    got = {
        (int(p), int(a), int(b)): float(v)
        for p, a, b, v in zip(pose_ind, rot1, rot2, energies.values().cpu())
    }

    site_rows, site_params, fan_rows, fan_params = metal_oracle.restraints(
        default_database, pose_stack
    )
    coords = rotamer_set.coords.detach().double().cpu()
    offset = rotamer_set.coord_offset_for_rot.cpu()
    rot_offset = rotamer_set.rot_offset_for_block.cpu()
    n_rots = rotamer_set.n_rots_for_block.cpu()
    bt_for_rot = rotamer_set.block_type_ind_for_rot.cpu()

    def rots(pose, block):
        start = int(rot_offset[pose, block])
        return range(start, start + int(n_rots[pose, block]))

    expected = {}
    donor_rot_counts = []
    for (pose, mblock, matom, vatom, dblock, datom), params in zip(
        site_rows, site_params
    ):
        donor_rots = rots(pose, dblock)
        donor_rot_counts.append(len(donor_rots))
        for rm in rots(pose, mblock):
            for rd in donor_rots:
                assert bt_for_rot[rd] == pose_stack.block_type_ind64[pose, dblock]
                e = metal_oracle.site_energies(
                    torch,
                    coords[offset[rm] + matom],
                    coords[offset[rd] + datom],
                    coords[offset[rm] + max(vatom, 0)],
                    torch.tensor(vatom >= 0),
                    torch.tensor(params, dtype=torch.float64),
                )
                key = (pose, min(rm, rd), max(rm, rd))
                expected[key] = expected.get(key, 0.0) + float(e)
    for (pose, block, a, b), params in zip(fan_rows, fan_params):
        for rm in rots(pose, block):
            e = metal_oracle.fan_energies(
                coords[offset[rm] + a],
                coords[offset[rm] + b],
                torch.tensor(params, dtype=torch.float64),
            )
            key = (pose, rm, rm)
            expected[key] = expected.get(key, 0.0) + float(e)

    assert max(donor_rot_counts) > 1, "no metal donor was given rotamers"
    assert got.keys() == expected.keys()
    for key, value in expected.items():
        assert got[key] == pytest.approx(value, rel=1e-4, abs=1e-3), key


def test_pose_without_metals_is_zero(ubq_pdb, default_database, torch_device):
    pose_stack = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    term = MetalCoordinationEnergyTerm(default_database, device=torch_device)
    render(term, pose_stack)
    assert term.pose_score_term_is_invariant_zero(pose_stack)
