import attr
import pytest
import torch

from tests.data import data_path
from tmol import (
    pose_stack_from_file,
    PackerPalette,
    PackerTask,
    PoseStackBuilder,
)
from tmol.pack import SetPackerTask, IncludeCurrentSampler, build_rotamers
from tmol.score import HBondEnergyTerm


def _current_rotamers(pose, default_database):
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    pose, rotamers = build_rotamers(
        pose, SetPackerTask.from_packer_task(task), pose.packed_block_types.chem_db
    )
    term = HBondEnergyTerm(param_db=default_database, device=pose.device)
    for block in pose.packed_block_types.active_block_types:
        term.setup_block_type(block)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    return pose, rotamers, term


@pytest.mark.parametrize(
    "pdb, first, acceptor, connection, oxygen, other_bonds",
    [
        # TRP H-N-CA-C-N-CA-CB-CG-CD-OE1 GLU
        ("bysize_040_res_5uoi.pdb", 2, 3, "N", "OE1", 4),
        # ASP OD1-CG-CB-CA-C-N-H ALA
        ("bysize_055_res_2jwu.pdb", 21, 21, "C", "OD1", 2),
    ],
)
def test_inter_residue_hbond_exclusions(
    pdb,
    first,
    acceptor,
    connection,
    oxygen,
    other_bonds,
    default_database,
    torch_device,
):
    """Both paths span at least five bonds, in opposite donor directions."""
    second = first + 1
    pose = pose_stack_from_file(
        data_path("pdb", pdb), device=torch_device, optimize_hydrogens=False
    )
    pose, rotamers, term = _current_rotamers(pose, default_database)
    score = term.render_block_pair_scoring_module(pose)
    coords = pose.coords.detach().requires_grad_()
    energy = score(coords)[0, 0, first, second]
    assert energy < -0.5
    gradient = torch.autograd.grad(energy, coords)[0]
    assert gradient.abs().max() > 0

    sparse = term.render_rotamer_scoring_module(pose, rotamers)
    rot_coords = rotamers.coords.detach().requires_grad_()
    values, indices = sparse(rot_coords)
    blocks = rotamers.block_ind_for_rot[indices[1:].long()]
    selected = (blocks[0] == first) & (blocks[1] == second)
    sparse_energy = values[0, selected].sum()
    torch.testing.assert_close(sparse_energy, energy)
    sparse_grad = torch.autograd.grad(sparse_energy, rot_coords)[0]
    torch.testing.assert_close(sparse_grad, gradient.reshape_as(sparse_grad))

    # Vary only the acceptor's path to the connection. Its list position
    # stays fixed. Four bonds exclude the pair and five restore its energy.
    types = pose.packed_block_types
    index = int(pose.block_type_ind[0, acceptor])
    atoms = types.active_block_types[index].atom_to_idx
    path = types.bond_separation[index, atoms[connection], atoms[oxygen]]
    original = path.item()
    try:
        for bonds, expected in ((4, energy.new_zeros(())), (5, energy.detach())):
            path.fill_(bonds - other_bonds)
            actual = score(coords.detach())[0, 0, first, second]
            torch.testing.assert_close(actual, expected)
    finally:
        path.fill_(original)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_paged_rotamer_scores_match_full_values_indices_and_gradients(
    ubq_pdb, default_database, torch_device, monkeypatch, dtype
):
    from tmol.score import _standard_terms as _hbond_energy_term

    pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose, rotamers, term = _current_rotamers(pose, default_database)
    scorer = term.render_rotamer_scoring_module(pose, rotamers)
    scorer.n_score_types = 1
    monkeypatch.setattr(_hbond_energy_term, "_PACK_HBOND_ROTAMER_CANDIDATE_WINDOW", 7)

    coords = rotamers.coords.detach().to(dtype)
    with torch.inference_mode():
        scorer(coords)
    full_coords = coords.requires_grad_()
    full_scores, full_indices = scorer(full_coords)
    full_weights = torch.linspace(
        -1, 2, full_scores.numel(), dtype=full_scores.dtype, device=torch_device
    ).reshape_as(full_scores)
    (full_gradient,) = torch.autograd.grad(
        torch.sum(full_scores * full_weights), full_coords
    )

    paged_coords = coords.detach().requires_grad_()
    pages = list(scorer.iter_packing_entries(paged_coords, topology_only=False))
    paged_scores = torch.cat([scores for scores, _ in pages], dim=1)
    paged_indices = torch.cat([indices for _, indices in pages], dim=1)
    (paged_gradient,) = torch.autograd.grad(
        torch.sum(paged_scores * full_weights), paged_coords
    )

    assert len(pages) > 1
    assert torch.equal(paged_indices, full_indices)
    torch.testing.assert_close(paged_scores, full_scores, rtol=0, atol=0)
    torch.testing.assert_close(paged_gradient, full_gradient, rtol=1e-5, atol=1e-5)

    topology_pages = list(
        scorer.iter_packing_entries(paged_coords.detach(), topology_only=True)
    )
    assert all(scores is None for scores, _ in topology_pages)
    assert torch.equal(
        torch.cat([indices for _, indices in topology_pages], dim=1), full_indices
    )

    from tmol.score._score_function import RotamerScoringModule

    weighted_scorer = RotamerScoringModule(
        torch.tensor([2.0], device=torch_device), [scorer]
    )
    weighted_pages = list(
        weighted_scorer._iter_weighted_sparse_entries(
            paged_coords.detach(), retain_shared_dispatch=False
        )
    )
    assert all(page_term is scorer for page_term, _, _ in weighted_pages)
    assert torch.equal(
        torch.cat([indices for _, indices, _ in weighted_pages], dim=1),
        full_indices,
    )
    torch.testing.assert_close(
        torch.cat([values for _, _, values in weighted_pages]),
        2 * full_scores.detach()[0],
        rtol=0,
        atol=0,
    )
    with scorer.register_forward_hook(lambda m, args, out: (out[0] + 1, out[1])):
        hooked = list(
            weighted_scorer._iter_weighted_sparse_entries(
                paged_coords.detach(), retain_shared_dispatch=False
            )
        )
    assert len(hooked) == len(weighted_pages)
    for (_, idx, vals), (_, ref_idx, ref_vals) in zip(hooked, weighted_pages):
        torch.testing.assert_close(idx, ref_idx)
        torch.testing.assert_close(vals, ref_vals + 2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_compact_specialization_preserves_subsets(
    ubq_pdb, default_database, torch_device, dtype
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA compact interaction specialization")
    full = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    short = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_end=10,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose = PoseStackBuilder.from_poses([full, short] * 32, device=torch_device)
    energy = HBondEnergyTerm(param_db=default_database, device=torch_device)
    for bt in pose.packed_block_types.active_block_types:
        energy.setup_block_type(bt)
    energy.setup_packed_block_types(pose.packed_block_types)
    energy.setup_poses(pose)
    term = energy.render_whole_pose_scoring_module(pose)
    coords = pose.coords.to(dtype).detach()
    neighbors = term.build_compact_block_neighbors(coords, term.block_neighbor_cutoff)
    assert pose.block_type_ind.numel() >= 4096
    assert pose._hbond_allow_split_pairs
    assert neighbors.numel() - 1 >= 32768

    # Reversed custom subsets with identical entries and different spare
    # capacity exercise split and combined kernels without rebuilding the list.
    subset = neighbors[1 : int(neighbors[0]) + 1 : 4].flip(0).clone()
    neighbors[0] = subset.numel()
    neighbors[1 : subset.numel() + 1] = subset
    compact = neighbors[: subset.numel() + 1].clone()
    assert compact.numel() - 1 < 32768
    weights = torch.linspace(-1, 2, 64, device=torch_device, dtype=dtype)[None, :]
    tolerance = 1e-10 if dtype == torch.float64 else 1e-5
    for gradient in (False, True):
        coords.requires_grad_(gradient)
        expected = term(coords, compact)
        actual = term(coords, neighbors)
        torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
        if gradient:
            (expected_grad,) = torch.autograd.grad(expected, coords, weights)
            (actual_grad,) = torch.autograd.grad(actual, coords, weights)
            torch.testing.assert_close(
                actual_grad, expected_grad, atol=tolerance, rtol=tolerance
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_rotamer_hbond_nan_coord_matches_grad_path(
    ubq_pdb, default_database, torch_device, dtype
):
    pose = pose_stack_from_file(ubq_pdb, device=torch_device, optimize_hydrogens=False)
    pose, rotamers, term = _current_rotamers(pose, default_database)
    sparse = term.render_rotamer_scoring_module(pose, rotamers)

    base_coords = rotamers.coords.to(dtype).detach()
    with torch.no_grad():
        _, indices = sparse(base_coords)

    poisoned = base_coords.clone()
    poisoned[::13] = float("nan")
    with torch.no_grad():
        no_grad_values, _ = sparse(poisoned, indices)
    grad_values, _ = sparse(poisoned.detach().requires_grad_(True), indices)
    grad_values = grad_values.detach()

    no_grad_nan = torch.isnan(no_grad_values)
    grad_nan = torch.isnan(grad_values)
    assert torch.equal(no_grad_nan, grad_nan)
    assert int(no_grad_nan.sum().item()) > 0
    finite = ~no_grad_nan
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(
        no_grad_values[finite], grad_values[finite], rtol=tol, atol=tol
    )


def test_hbond_poly_subnormal_bounds_and_sp2chi_large_phase(
    ubq_pdb, default_database, torch_device: torch.device
):
    """H-bond polynomial evaluation handles subnormal double coeffs/bounds and large sp2chi phases."""
    # Build an evolved HBondDatabase so we never mutate the cached
    # CompactedHBondDatabase associated with default_database.
    hb_db = default_database.scoring.hbond
    ahdist_names = {p.AHdist for p in hb_db.pair_parameters}
    custom_hb = attr.evolve(
        hb_db,
        global_parameters=attr.evolve(hb_db.global_parameters, hb_sp2_outer_width=1e-4),
        polynomial_parameters=tuple(
            attr.evolve(p, c_0=2.0**-130) if p.name in ahdist_names else p
            for p in hb_db.polynomial_parameters
        ),
    )
    custom_db = attr.evolve(
        default_database,
        scoring=attr.evolve(default_database.scoring, hbond=custom_hb),
    )

    def _build(dev):
        pose = pose_stack_from_file(
            ubq_pdb,
            device=dev,
            residue_end=20,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        term = HBondEnergyTerm(param_db=custom_db, device=dev)
        for bt in pose.packed_block_types.active_block_types:
            term.setup_block_type(bt)
        term.setup_packed_block_types(pose.packed_block_types)
        term.setup_poses(pose)
        return pose, term

    pose_dev, term_dev = _build(torch_device)
    pose_cpu, term_cpu = _build(torch.device("cpu"))

    assert (term_cpu.hb_param_db.pair_poly_table[:, :, 10] == 2.0**-130).all()
    assert float(term_cpu.hb_param_db.global_param_table[0, 2]) == pytest.approx(1e-4)

    scorer_dev = term_dev.render_whole_pose_scoring_module(pose_dev)
    scorer_cpu = term_cpu.render_whole_pose_scoring_module(pose_cpu)

    c_dev = pose_dev.coords.detach().to(torch.float32).requires_grad_(True)
    c_cpu = c_dev.detach().cpu().requires_grad_(True)

    with torch.no_grad():
        e_dev_ng = scorer_dev(c_dev.detach())
        e_cpu_ng = scorer_cpu(c_cpu.detach())
    e_dev = scorer_dev(c_dev)
    (g_dev,) = torch.autograd.grad(e_dev.sum(), c_dev)
    e_cpu = scorer_cpu(c_cpu)
    (g_cpu,) = torch.autograd.grad(e_cpu.sum(), c_cpu)

    assert e_cpu.abs().sum() > 0 and g_cpu.abs().sum() > 0
    torch.testing.assert_close(e_dev_ng.cpu(), e_cpu_ng, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(e_dev.cpu(), e_cpu, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_dev.cpu(), g_cpu, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_hbond_nan_coord_culling_parity(ubq_pdb, default_database, torch_device, dtype):
    """A block containing a NaN atom is not silently culled by bounding-box checks."""

    def _eval(dev):
        pose = pose_stack_from_file(
            ubq_pdb,
            device=dev,
            residue_end=10,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        term = HBondEnergyTerm(param_db=default_database, device=dev)
        for bt in pose.packed_block_types.active_block_types:
            term.setup_block_type(bt)
        term.setup_packed_block_types(pose.packed_block_types)
        term.setup_poses(pose)
        scorer = term.render_whole_pose_scoring_module(pose)
        coords = pose.coords.detach().to(dtype).clone()
        coords[0, 5, 0] = float("nan")
        with torch.no_grad():
            e_ng = scorer(coords)
        c_g = coords.detach().requires_grad_(True)
        e_g = scorer(c_g)
        return e_ng.cpu(), e_g.detach().cpu()

    e_dev_ng, e_dev_g = _eval(torch_device)
    e_cpu_ng, e_cpu_g = _eval(torch.device("cpu"))
    assert torch.equal(torch.isnan(e_dev_ng), torch.isnan(e_cpu_ng))
    assert torch.equal(torch.isnan(e_dev_g), torch.isnan(e_cpu_g))
    assert torch.equal(torch.isnan(e_dev_ng), torch.isnan(e_dev_g))
