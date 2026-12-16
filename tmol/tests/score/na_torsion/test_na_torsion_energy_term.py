import attr
import numpy
import pytest
import torch

from tmol import ParameterDatabase, pose_stack_from_file
from tmol.score import NaTorsionEnergyTerm
from tmol.score.na_torsion._na_torsion_energy_term import (
    _na_torsion_subterms,
    _pose_subterms,
)
from tmol.score.na_torsion._params import CHI, _polymer_index
from tmol.score.na_torsion._potentials import _wrap_degrees
from tmol.score.common._scoring_module import ZeroTermPoseScoringModule


def _term_and_pose(pdb, torch_device):
    ps = pose_stack_from_file(
        pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    term = NaTorsionEnergyTerm(ParameterDatabase.get_default(), device=torch_device)
    for bt in ps.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(ps.packed_block_types)
    term.setup_poses(ps)
    return term, ps


@pytest.mark.parametrize("amplitude", [0.15, 0.35])
def test_pucker_slots_match_parameter_import(amplitude, torch_device):
    from tmol.score.na_torsion import pucker_weights
    from tmol.support.scoring._na_torsion_param_import import (
        PUCKER_TEMPERATURE,
        RING,
        _sugar_pucker,
    )
    from tmol_core.pack.na_sampling import na_sampling_pucker

    # Sweep the pseudorotation cycle, avoiding ties between adjacent apexes.
    theta = 2 * numpy.pi * numpy.arange(5) / 5
    phase = numpy.deg2rad(numpy.arange(1, 360, 4))[:, None]
    z = amplitude * numpy.cos(2 * theta + phase)
    xyz = numpy.stack(numpy.broadcast_arrays(numpy.cos(theta), numpy.sin(theta), z), -1)
    expected = [_sugar_pucker(dict(zip(RING, ring))) for ring in xyz]
    assert set(expected) == set(range(10))

    weights = pucker_weights(torch.tensor(xyz, device=torch_device), PUCKER_TEMPERATURE)
    numpy.testing.assert_array_equal(weights.argmax(-1).cpu().numpy(), expected)
    rings = numpy.arange(xyz.size // 3).reshape(-1, 5)
    sampled = na_sampling_pucker(
        xyz.reshape(-1, 3), rings, rings >= 0, PUCKER_TEMPERATURE
    )
    numpy.testing.assert_array_equal(sampled, expected)

    # Narrow distributions can put numerically zero mass on some rotations.
    cold = pucker_weights(torch.tensor(xyz, device=torch_device), 0.001)
    with numpy.errstate(over="raise", invalid="raise"):
        sampled = na_sampling_pucker(xyz.reshape(-1, 3), rings, rings >= 0, 0.001)
    numpy.testing.assert_array_equal(sampled, cold.argmax(-1).cpu().numpy())


def test_smoke(default_database, torch_device):
    term = NaTorsionEnergyTerm(param_db=default_database, device=torch_device)
    assert term.device == torch_device


def test_interaction_only_omits_diagonal_na_torsions(dna_pdb, torch_device):
    term, pose_stack = _term_and_pose(dna_pdb, torch_device)

    scorer = term.render_block_pair_scoring_module(pose_stack, interaction_only=True)

    assert isinstance(scorer, ZeroTermPoseScoringModule)
    assert scorer(pose_stack.coords).shape == (
        2,
        pose_stack.n_poses,
        pose_stack.max_n_blocks,
        pose_stack.max_n_blocks,
    )


@pytest.mark.parametrize(
    "fixture,names,n_scored",
    [
        ("dna_pdb", ("DA", "DC", "DG", "DT"), 24),  # 1BNA is 2 x 12 nt
        ("rna_pdb", ("RA", "RC", "RG", "RU"), 42),  # 3ZP8 chain A
    ],
)
def test_all_na_block_types_are_scoreable(
    fixture, names, n_scored, request, torch_device
):
    """Every nucleotide type including the terminus variants must score; the 5'
    patch drops P, which removes alpha and beta but must not disable the
    residue."""
    term, ps = _term_and_pose(request.getfixturevalue(fixture), torch_device)
    pbt = ps.packed_block_types
    scoreable = {
        bt.name
        for bt, b in zip(pbt.active_block_types, pbt.na_torsion_base.tolist())
        if b >= 0
    }
    for base in names:
        for suffix in ("", ":na5prime", ":na3prime", ":na5prime:na3prime"):
            assert base + suffix in scoreable

    real = ps.block_type_ind64[0] >= 0
    bases = pbt.na_torsion_base.to(torch.int64)[ps.block_type_ind64[0].clamp_min(0)]
    assert int((bases[real] >= 0).sum()) == n_scored


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_scores_na_and_ignores_protein(fixture, request, ubq_pdb, torch_device):
    term, ps = _term_and_pose(request.getfixturevalue(fixture), torch_device)
    na = term.render_whole_pose_scoring_module(ps)(ps.coords)
    assert na.shape == (2, 1)  # harmonic and well score types
    assert torch.isfinite(na).all()
    assert bool((na > 0).all())

    term, ps = _term_and_pose(ubq_pdb, torch_device)
    protein = term.render_whole_pose_scoring_module(ps)(ps.coords)
    assert float(protein.sum()) == 0.0


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
@pytest.mark.parametrize("n_poses", [1, 3, 7])
def test_stacked_poses_scale_linearly(n_poses, fixture, request, torch_device):
    """Identical poses must give exactly n times the single-pose energy.

    Guards the uaid resolution, whose reshapes have to keep pose and block as
    separate dimensions; collapsing them still broadcasts at a single pose.
    """
    from tmol import PoseStackBuilder

    term, ps1 = _term_and_pose(request.getfixturevalue(fixture), torch_device)
    one = term.render_whole_pose_scoring_module(ps1)(ps1.coords)

    psn = PoseStackBuilder.from_poses([ps1] * n_poses, device=torch_device)
    term.setup_packed_block_types(psn.packed_block_types)
    term.setup_poses(psn)
    scores = term.render_whole_pose_scoring_module(psn)(psn.coords)

    assert scores.shape == (2, n_poses)
    numpy.testing.assert_allclose(
        scores.detach().cpu().numpy(),
        one.detach().cpu().numpy().repeat(n_poses, axis=1),
        rtol=1e-5,
    )


def _subterms(term, ps):
    return _na_torsion_subterms(
        ps.coords.flatten(0, -2), ps.block_type_ind, *term.subterm_attributes(ps)
    )


def _native_pose_scores(term, ps, coords):
    from tmol.score.na_torsion.potentials._compiled import _na_torsion_pose_score

    p = term.params
    return _na_torsion_pose_score(
        coords.flatten(0, -2),
        *ps.na_torsion_pose_params,
        p.backbone_means,
        p.backbone_sdev,
        p.sugar_means,
        p.chi_means,
        p.sdev_sugar,
        p.sdev_chi,
        p.well_pucker,
        p.well_alpha_gamma,
        p.well_bibii_pucker,
        p.well_alphanext_bibii,
        p.well_chi_syn,
        p.is_north,
        p.weight_bb,
        p.weight_chi,
        p.weight_sugar,
        p.pucker_temperature,
        p.bin_blend_sdev,
    )[0]


def _reference_pose_scores(term, ps, coords):
    p = term.params
    bb, chi, sugar, well = _pose_subterms(
        coords.flatten(0, -2),
        *ps.na_torsion_pose_params,
        p.backbone_means,
        p.backbone_sdev,
        p.sugar_means,
        p.chi_means,
        p.sdev_sugar,
        p.sdev_chi,
        p.well_pucker,
        p.well_alpha_gamma,
        p.well_bibii_pucker,
        p.well_alphanext_bibii,
        p.well_chi_syn,
        p.is_north,
        p.pucker_temperature,
        p.bin_blend_sdev,
    )
    poly = _polymer_index(ps.na_torsion_pose_params[0])
    harmonic = p.weight_bb[poly] * bb + p.weight_chi[poly] * chi
    harmonic = harmonic + p.weight_sugar[poly] * sugar
    mask = ps.na_torsion_pose_params[1]
    zero = torch.zeros_like(harmonic)
    return torch.stack(
        [
            torch.where(mask, harmonic, zero).sum(dim=1),
            torch.where(mask, well, zero).sum(dim=1),
        ]
    )


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"])
@pytest.mark.parametrize("n_poses", [1, 3])
def test_native_pose_scores_match_reference(n_poses, fixture, request, torch_device):
    from tmol import PoseStackBuilder

    term, ps1 = _term_and_pose(request.getfixturevalue(fixture), torch_device)
    ps = PoseStackBuilder.from_poses([ps1] * n_poses, device=torch_device)
    term.setup_packed_block_types(ps.packed_block_types)
    term.setup_poses(ps)

    expected = _reference_pose_scores(term, ps, ps.coords)
    actual = _native_pose_scores(term, ps, ps.coords)
    torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-3)


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"])
@pytest.mark.parametrize("n_poses", [1, 3])
def test_native_pose_gradients_match_reference(n_poses, fixture, request, torch_device):
    from tmol import PoseStackBuilder

    term, ps1 = _term_and_pose(request.getfixturevalue(fixture), torch_device)
    ps = PoseStackBuilder.from_poses([ps1] * n_poses, device=torch_device)
    term.setup_packed_block_types(ps.packed_block_types)
    term.setup_poses(ps)
    _assert_native_gradients(term, ps)


@pytest.mark.parametrize(
    "settings", [{"pucker_temperature": 0.001}, {"bin_blend_sdev": 1.0}]
)
def test_narrow_bins_match_reference(dna_pdb, torch_device, settings):
    term, ps = _term_and_pose(dna_pdb, torch_device)
    term.params = attr.evolve(term.params, **settings)
    _assert_native_gradients(term, ps)


def _assert_native_gradients(term, ps):
    n_poses = ps.n_poses
    reference_coords = ps.coords.detach().clone().requires_grad_(True)
    native_coords = ps.coords.detach().clone().requires_grad_(True)
    reference = _reference_pose_scores(term, ps, reference_coords)
    native = _native_pose_scores(term, ps, native_coords)
    output_weights = torch.linspace(
        -1.2,
        0.7,
        2 * n_poses,
        dtype=ps.coords.dtype,
        device=ps.coords.device,
    ).reshape(2, n_poses)
    (reference_grad,) = torch.autograd.grad(
        torch.sum(reference * output_weights), reference_coords
    )
    (native_grad,) = torch.autograd.grad(
        torch.sum(native * output_weights), native_coords
    )

    torch.testing.assert_close(native, reference, rtol=2e-5, atol=2e-3)
    torch.testing.assert_close(native_grad, reference_grad, rtol=5e-4, atol=5e-2)


def test_native_degenerate_dihedral_has_finite_subgradient(dna_pdb, torch_device):
    term, pose = _term_and_pose(dna_pdb, torch_device)
    coords = pose.coords.detach().clone()
    _, _, torsion_indices, torsion_ok, *_ = pose.na_torsion_pose_params
    pose_index, block, torsion = torch.nonzero(torsion_ok, as_tuple=False)[0]
    atoms = torsion_indices[pose_index, block, torsion]
    coords.view(-1, 3)[atoms] = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        device=torch_device,
    )
    coords.requires_grad_(True)

    scores = _native_pose_scores(term, pose, coords)
    (gradient,) = torch.autograd.grad(scores.sum(), coords)

    assert torch.isfinite(scores).all()
    assert torch.isfinite(gradient).all()


def test_chi_gradient_across_zero(dna_pdb, torch_device):
    """Cross 0 degrees with the base atom while holding the sugar ring fixed."""
    term, pose = _term_and_pose(dna_pdb, torch_device)
    scorer = term.render_whole_pose_scoring_module(pose)
    coords = pose.coords.double().clone()
    _, _, indices, valid, *_ = pose.na_torsion_pose_params
    assert valid[0, 0, CHI]
    atoms = indices[0, 0, CHI]
    a, b, c, _ = coords[0, atoms]
    coords[0, atoms[3]] = c + (a - b)
    normal = torch.linalg.cross(c - b, a - b)
    direction = torch.zeros_like(coords)
    direction[0, atoms[3]] = normal / normal.norm()

    def scores(step):
        x = coords + step * direction
        return scorer(x), _reference_pose_scores(term, pose, x)

    zero = coords.new_zeros((), requires_grad=True)
    native, reference = scores(zero)
    torch.testing.assert_close(native, reference, rtol=2e-5, atol=2e-3)
    torch.autograd.gradcheck(scores, (zero,), eps=1e-5, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb", "protein_dna_pdb"])
def test_native_cuda_pose_scoring_is_graph_capture_safe(
    fixture, request, default_database, torch_device
):
    if torch_device.type != "cuda":
        pytest.skip("CUDA graph capture requires CUDA")

    from tmol import PoseStackBuilder
    from tmol import ScoreFunction

    ps1 = pose_stack_from_file(
        request.getfixturevalue(fixture),
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    ps = PoseStackBuilder.from_poses([ps1] * 3, device=torch_device)
    sfxn = ScoreFunction(default_database, device=torch_device)
    for score_type in NaTorsionEnergyTerm.score_types():
        sfxn.set_weight(score_type, 1.0)

    eager = sfxn.render_whole_pose_scoring_module(ps)
    graphed = sfxn.render_whole_pose_scoring_module(ps, cuda_graph="both")
    eager_coords = ps.coords.detach().clone().requires_grad_(True)
    graph_coords = ps.coords.detach().clone().requires_grad_(True)
    eager_score = eager(eager_coords)
    graph_score = graphed(graph_coords)
    (eager_grad,) = torch.autograd.grad(eager_score.sum(), eager_coords)
    (graph_grad,) = torch.autograd.grad(graph_score.sum(), graph_coords)

    torch.testing.assert_close(graph_score, eager_score)
    torch.testing.assert_close(graph_grad, eager_grad)


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_subterms_sum_to_the_totals(fixture, request, torch_device):
    term, ps = _term_and_pose(request.getfixturevalue(fixture), torch_device)
    bb, chi, sugar, well, mask, base = _subterms(term, ps)
    p = term.params
    poly = _polymer_index(base)
    harmonic = (
        p.weight_bb[poly] * bb + p.weight_chi[poly] * chi + p.weight_sugar[poly] * sugar
    )
    total = term.render_whole_pose_scoring_module(ps)(ps.coords)

    for row, combined in enumerate((harmonic, well)):
        numpy.testing.assert_allclose(
            float(torch.where(mask, combined, torch.zeros_like(combined)).sum()),
            float(total[row]),
            rtol=1e-5,
        )
    for sub in (bb, chi, sugar, well):
        assert bool((sub > 0).any())


def test_rotamer_energies_match_the_pose_energies(protein_dna_pdb, torch_device):
    """The include-current rotamer of each DNA block must reproduce that
    block's pose energy, including the backbone torsions that reach into the
    neighboring nucleotide's background coordinates."""
    from tmol import PackerPalette, PackerTask
    from tmol.pack import SetPackerTask
    from tmol.pack import build_rotamers
    from tmol.pack import IncludeCurrentSampler
    from tmol import ScoreFunction
    from tmol import ScoreType

    ps = pose_stack_from_file(
        protein_dna_pdb,
        device=torch_device,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    sfxn = ScoreFunction(ParameterDatabase.get_default(), device=torch_device)
    sfxn.set_weight(ScoreType.na_torsion, 1.0)
    sfxn.set_weight(ScoreType.na_torsion_well, 1.0)

    task = PackerTask(ps, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    ps, rotamer_set = build_rotamers(
        ps, SetPackerTask.from_packer_task(task), ps.packed_block_types.chem_db
    )

    rotamer_scorer = sfxn.render_rotamer_scoring_module(ps, rotamer_set)
    per_rot_sparse = rotamer_scorer(rotamer_set.coords).coalesce()
    if torch_device.type == "cuda":
        # Requiring coordinate gradients selects the eager reference path;
        # ordinary search/packing inference uses the native CUDA row kernel.
        eager = rotamer_scorer(
            rotamer_set.coords.detach().clone().requires_grad_(True)
        ).coalesce()
        torch.testing.assert_close(per_rot_sparse.indices(), eager.indices())
        torch.testing.assert_close(
            per_rot_sparse.values(), eager.values(), rtol=2e-5, atol=2e-3
        )
    per_rot = per_rot_sparse.to_dense()
    per_block = sfxn.render_block_pair_scoring_module(ps)(ps.coords)

    pose = rotamer_set.pose_for_rot.to(torch.int64)
    block = rotamer_set.block_ind_for_rot.to(torch.int64)
    rot = torch.arange(pose.shape[0], device=torch_device)
    dna = per_block[pose, block, block] > 0
    assert int(dna.sum()) > 0

    numpy.testing.assert_allclose(
        per_rot[pose, rot, rot][dna].detach().cpu().numpy(),
        per_block[pose, block, block][dna].detach().cpu().numpy(),
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_gradcheck(fixture, request, torch_device):
    term, ps = _term_and_pose(request.getfixturevalue(fixture), torch_device)
    module = term.render_whole_pose_scoring_module(ps)
    # a handful of nucleotides is enough and keeps the numeric jacobian cheap
    coords = ps.coords.clone().to(torch.float64)
    n = 40
    head = torch.nn.Parameter(coords[:, :n])

    def f(x):
        full = torch.cat([x, coords[:, n:]], dim=1)
        return module(full).sum()

    # eps must be small for this input structure (very large curvature)
    torch.autograd.gradcheck(f, (head,), eps=1e-6, atol=1e-4, rtol=1e-3)


@pytest.mark.parametrize("delta", [-180.0, -179.9, 0.0, 179.9, 180.0, 360.0])
def test_wrap_degrees_range(delta):
    w = float(_wrap_degrees(torch.tensor(delta)))
    assert -180.0 <= w < 180.0


@pytest.mark.parametrize("pose_slots,type_slots", [(0, 0), (0, 1), (1, 0)])
def test_resolve_uaids_without_connection_slots(torch_device, pose_slots, type_slots):
    """Compact isolated types preserve local atoms without dummy connections."""
    from tmol.score.na_torsion._na_torsion_energy_term import _resolve_uaids

    device = torch_device
    uaids = (
        torch.tensor(
            [[0, -1, 0], [2, -1, 0], [-1, 0, 0], [-1, -1, -1]],
            dtype=torch.int32,
            device=device,
        )
        .reshape(1, 1, 1, 4, 3)
        .expand(2, 2, 1, 4, 3)
    )
    types = torch.tensor([[0, 0], [0, -1]], dtype=torch.int32, device=device)
    offsets = torch.tensor([[0, 3], [0, -1]], dtype=torch.int32, device=device)

    def resolve(n_pose_slots, n_type_slots):
        return _resolve_uaids(
            uaids,
            types,
            offsets,
            torch.full((2, 2, n_pose_slots, 2), -1, dtype=torch.int32, device=device),
            torch.full((1, n_type_slots, 3), -1, dtype=torch.int32, device=device),
        )

    pose, atoms, valid = resolve(pose_slots, type_slots)
    expected_pose, expected_atoms, expected_valid = resolve(1, 1)
    torch.testing.assert_close(valid, expected_valid, rtol=0, atol=0)
    torch.testing.assert_close(pose[valid], expected_pose[valid], rtol=0, atol=0)
    torch.testing.assert_close(atoms[valid], expected_atoms[valid], rtol=0, atol=0)
    assert int(valid.sum()) == 6
    assert not bool(valid[..., 2:].any())
    assert not bool(valid[1, 1].any())


@pytest.mark.parametrize("pose_slots,type_slots", [(0, 0), (0, 1), (1, 0)])
def test_pose_and_rotamer_indices_without_connections(
    torch_device, pose_slots, type_slots
):
    from tmol.score.na_torsion._na_torsion_energy_term import (
        _pose_indices,
        _rotamer_indices,
    )

    def ints(value):
        return torch.tensor(value, dtype=torch.int32, device=torch_device)

    base, types, offsets = ints([0]), ints([[0]]), ints([[0]])
    uaids = ints(
        [
            [
                [[0, -1, 0], [1, -1, 0], [2, -1, 0], [0, -1, 0]],
                [[0, -1, 0], [-1, 0, 0], [1, -1, 0], [2, -1, 0]],
            ]
        ]
    )
    ring, down = ints([[0, 1, 2, 0, 1]]), ints([-1])

    def indices(n_pose_slots, n_type_slots):
        connections = torch.full(
            (1, 1, n_pose_slots, 2), -1, dtype=torch.int32, device=torch_device
        )
        downstream = torch.full(
            (1, n_type_slots, 3), -1, dtype=torch.int32, device=torch_device
        )
        pose = _pose_indices(
            types.flatten(),
            base,
            uaids,
            ring,
            down,
            downstream,
            offsets,
            connections,
            3,
        )
        rot = _rotamer_indices(
            types.flatten(),
            ints([0]),
            ints([0]),
            ints([0]),
            ints([[0]]),
            types,
            connections,
            downstream,
            base,
            uaids,
            ring,
            down,
        )
        return pose, rot

    actual = indices(pose_slots, type_slots)
    expected = indices(1, 1)
    for a, e in zip(actual, expected):
        for tensor, reference in zip(a, e):
            torch.testing.assert_close(tensor, reference, rtol=0, atol=0)
        assert bool((a[-1] == -1).all())
    assert actual[0][3].tolist() == [[[True, False]]]
    assert actual[1][4].tolist() == [[True, False]]
