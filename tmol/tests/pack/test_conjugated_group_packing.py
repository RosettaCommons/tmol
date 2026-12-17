"""Packing a residue together with whatever is bonded to its sidechain.

A glycan or a ligand joined to a sidechain has to be sampled with it: the torsion
about a linkage bond has its fourth atom in the neighbouring residue, and moving
one without the other pulls the bond apart. These tests pin the three things that
can go wrong -- the members falling out of step, the energies the packer works
from disagreeing with what the pose actually scores, and the bond not surviving a
pack at all.
"""

import pytest
import torch

from tmol import beta2016_score_function
from tmol.pack import SetPackerTask, build_rotamers
from tmol.pack._impose_rotamers import _impose_top_rotamer_assignments
from tmol.pack._pack_rotamers import _calculate_packer_energies
from tmol.pack._simulated_annealing import _run_simulated_annealing
from tests.scientific.pack.groups import (
    FIXTURES,
    group_pose,
    group_task,
    find_groups,
    linkage_lengths,
    linked_pose,
    assert_geometry,
    masked_task,
)


@pytest.mark.parametrize("fixture", sorted(FIXTURES))
def test_the_packers_energy_matches_what_the_pose_scores(fixture, torch_device):
    """What annealing reports must be what the imposed pose actually scores.

    A group's rotamers are folded onto one representative before the energies
    are assembled; if any pair energy is dropped or double counted there, the
    number the packer works from stops describing the structure it picks.
    """
    pose_stack, ctx = group_pose(FIXTURES[fixture], torch_device)
    _pack_and_check_score(pose_stack, ctx.parameter_database, torch_device)


def _pack_and_check_score(pose_stack, param_db, torch_device, task=None):
    """Return the imposed pose after checking the annealer's complete energy."""
    sfxn = beta2016_score_function(device=torch_device, param_db=param_db)
    default_task = task is None
    if default_task:
        task, _ = group_task(pose_stack, param_db)
    set_task = SetPackerTask.from_packer_task(task)

    pose_stack, rotamer_set = build_rotamers(pose_stack, set_task, param_db.chemical)
    (
        tables,
        rotamer_for_nonmolten_block,
        n_molten_blocks_per_pose,
        bc_rot_offset_for_molten_block,
        bc_rot_to_orig_rot,
        collapse,
        bg_bg_energies,
        _t2,
        _t3,
    ) = _calculate_packer_energies(
        pose_stack, sfxn, rotamer_set, set_task, verbose=False
    )
    if default_task:
        assert collapse is not None, "the group should have been folded together"

    scores, assignments = _run_simulated_annealing(tables)
    # blocks treated as background are left out of the packer's tables
    scores = scores + bg_bg_energies.unsqueeze(1)
    new_pose_stack = _impose_top_rotamer_assignments(
        pose_stack,
        rotamer_set,
        rotamer_for_nonmolten_block,
        n_molten_blocks_per_pose,
        bc_rot_offset_for_molten_block,
        bc_rot_to_orig_rot,
        assignments,
        collapse=collapse,
    )

    wpsm = sfxn.render_whole_pose_scoring_module(new_pose_stack)
    # CUDA atomic reductions need a double-precision reference when large
    # positive/negative terms cancel; CPU reductions are deterministic.
    coords = new_pose_stack.coords
    if torch_device.type == "cuda":
        coords = coords.double()
    torch.testing.assert_close(
        scores[:, 0].double(),
        wpsm(coords).double(),
        atol=1e-3,
        rtol=1e-5,
    )
    return new_pose_stack


@pytest.mark.parametrize("chemistry", ["biotin", "dna", "peptide_inhibitor_7zv5"])
def test_default_relax_samples_general_chemistry(
    monkeypatch, torch_device, chemistry, dna_pdb, default_database
):
    """Default FastRelax samples attached groups and nucleic acids coherently."""
    import tmol.pack._pack_rotamers as packing
    from tmol import run_cart_min
    from tmol import fast_relax

    if chemistry != "dna":
        pose, context = group_pose(FIXTURES.get(chemistry, chemistry), torch_device)
        database = context.parameter_database
    else:
        from tmol import pose_stack_from_file

        pose = pose_stack_from_file(
            dna_pdb,
            device=torch_device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        database = default_database
    score = beta2016_score_function(device=torch_device, param_db=database)
    groups = find_groups(pose)
    initial = linkage_lengths(pose, groups)
    build = packing.build_rotamers
    sampled = []

    def capture(*args, **kwargs):
        current, rotamers = build(*args, **kwargs)
        if groups:
            assert rotamers.correlated_groups
        else:
            assert torch.all(rotamers.n_rots_for_block[pose.block_type_ind >= 0] > 1)
        for group in groups:
            counts = rotamers.n_rots_for_block[group.pose, list(group.blocks)]
            assert torch.all(counts == counts[0])
            assert int(counts[0]) >= (1 if chemistry == "peptide_inhibitor_7zv5" else 2)
        sampled.append(True)
        return current, rotamers

    monkeypatch.setattr(packing, "build_rotamers", capture)

    def minimize(current, sfxn, **kwargs):
        for link, length in linkage_lengths(current, groups).items():
            assert abs(length - initial[link]) < 1e-4
        return run_cart_min(current, sfxn, optimizer_kwargs={"max_iter": 25})

    relaxed = fast_relax(
        pose,
        score,
        minimizer=minimize,
        num_repeats=1,
        schedule=[1.0],
    )
    assert len(sampled) == 1
    assert torch.equal(
        relaxed.inter_residue_connections, pose.inter_residue_connections
    )
    coords = relaxed.coords.detach().requires_grad_(True)
    energy = score.render_whole_pose_scoring_module(relaxed)(coords).sum()
    gradient = torch.autograd.grad(energy, coords)[0]
    assert torch.isfinite(energy) and torch.isfinite(gradient).all()
    for length in linkage_lengths(relaxed, groups).values():
        assert 1.1 < length < 1.8


@pytest.mark.parametrize("topology", ["free", "cycle", "external"])
@pytest.mark.parametrize("fixed_owners", [None, (2,), (0, 2), (0, 1, 2)])
def test_constrained_group_packing_preserves_geometry_and_energy(
    topology, fixed_owners, torch_device
):
    pose, context = linked_pose(topology, torch_device)
    task = None
    if fixed_owners is not None:
        task, _, _ = masked_task(pose, context, "packing", fixed_owners)
    packed = _pack_and_check_score(pose, context.parameter_database, torch_device, task)
    # Ordinary samplers may idealize bonds elsewhere. Include every boundary
    # bond and angle in the comparison to the input.
    assert_geometry(pose, packed.coords, find_groups(pose)[0].blocks)


def test_packing_uses_explicit_connection_parameters(
    ubq_pdb, default_database, torch_device, dun_sampler
):
    from tmol import PackerPalette, PackerTask
    import attr
    from tests.scientific.score.cartbonded import peptide_record
    from tmol_core.database.cartbonded import CartBondedDatabase
    from tmol.tests.score.common import pose_stack_from_pdb_and_resnums

    pose = pose_stack_from_pdb_and_resnums(ubq_pdb, torch_device, [(24, 26)])
    record = peptide_record(pose)
    cart = CartBondedDatabase.from_cartres_dict(
        default_database.scoring.cartbonded.residue_params, (record,)
    )
    database = attr.evolve(
        default_database, scoring=attr.evolve(default_database.scoring, cartbonded=cart)
    )
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.set_chi_sample_budget(128, 64)
    task.add_conformer_sampler(dun_sampler)
    _pack_and_check_score(pose, database, torch_device, task=task)
