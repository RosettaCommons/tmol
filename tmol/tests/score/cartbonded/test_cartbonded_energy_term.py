import attrs
import pytest
import torch

from tmol import (
    PackerPalette,
    PackerTask,
    PackedBlockTypes,
    extended_pose_stack_from_sequences,
    pose_stack_from_file,
)
from tmol.database.scoring import CartBondedDatabase
from tmol.pack import (
    IncludeCurrentSampler,
    SetPackerTask,
    build_rotamers,
    create_dunbrack_sampler_from_database,
)
from tmol.pose import repeat_pose_stack
from tmol.score import CartBondedEnergyTerm
from tmol_core.database.cartbonded import CartRes
from tmol_core.scoring.cartbonded import CartBondedPreparation


def _preparation(database):
    scoring = database.scoring
    return CartBondedPreparation(scoring.cartbonded, scoring.genbonded.rosetta_typed)


def _setup_pbt(term, pbt):
    for bt in pbt.active_block_types:
        term.setup_block_type(bt)
    return term.setup_packed_block_types(pbt)


def _render_single_res_scorer(default_database, pose, res_name, **cartres_kwargs):
    empty = CartRes((), (), (), (), ())
    selected = dict.fromkeys(default_database.scoring.cartbonded.residue_params, empty)
    selected[res_name] = attrs.evolve(empty, **cartres_kwargs)
    db = attrs.evolve(
        default_database,
        scoring=attrs.evolve(
            default_database.scoring,
            cartbonded=CartBondedDatabase.from_cartres_dict(selected),
        ),
    )
    term = CartBondedEnergyTerm(param_db=db, device=pose.device)
    _setup_pbt(term, pose.packed_block_types)
    term.setup_poses(pose)
    return term.render_whole_pose_scoring_module(pose)


def test_annotate_twice(fresh_default_restype_set, default_database, torch_device):
    pairs = [
        (
            CartBondedEnergyTerm(param_db=default_database, device=dev),
            PackedBlockTypes.from_restype_list(
                fresh_default_restype_set.chem_db,
                fresh_default_restype_set,
                fresh_default_restype_set.residue_types,
                device=dev,
            ),
        )
        for dev in (torch.device("cpu"), torch_device)
    ]
    for term, pbt in pairs:
        _setup_pbt(term, pbt)
    for _, pbt in pairs:
        assert hasattr(pbt, "_cartbonded_annotation")


def test_annotate_restypes(
    fresh_default_packed_block_types, default_database, torch_device
):
    term = CartBondedEnergyTerm(param_db=default_database, device=torch_device)
    pbt = fresh_default_packed_block_types
    tables = _setup_pbt(term, pbt)
    assert hasattr(pbt, "_cartbonded_annotation")
    assert all(t.device == torch_device for t in tables)

    host = _preparation(default_database).prepare_packed(pbt.active_block_types)
    hash_keys = torch.from_numpy(host.cartbonded_params_hash_keys)
    param_keys = hash_keys[hash_keys[:, 0] != -1, :-1]
    assert param_keys.shape[0] == host.cartbonded_params_hash_values.shape[0]
    assert torch.unique(param_keys, dim=0).shape[0] == param_keys.shape[0]
    assert all(a is b for a, b in zip(tables, term.setup_packed_block_types(pbt)))


def test_hack_cartbonded_params(
    fresh_default_packed_block_types, default_database, torch_device
):
    cartb_db = default_database.scoring.cartbonded
    ala = cartb_db.residue_params["ALA"]
    new_lengths = tuple(
        attrs.evolve(p, x0=2.0) if (p.atm1, p.atm2) == ("CA", "CB") else p
        for p in ala.length_parameters
    )
    new_res = dict(cartb_db.residue_params)
    new_res["ALA"] = attrs.evolve(ala, length_parameters=new_lengths)
    new_db = attrs.evolve(
        default_database,
        scoring=attrs.evolve(
            default_database.scoring,
            cartbonded=CartBondedDatabase.from_cartres_dict(new_res),
        ),
    )

    pbt = fresh_default_packed_block_types
    dflt_ann = [
        _preparation(default_database).prepare_block(bt)
        for bt in pbt.active_block_types
    ]
    new_ann = [_preparation(new_db).prepare_block(bt) for bt in pbt.active_block_types]
    CartBondedEnergyTerm(
        param_db=default_database, device=torch_device
    ).setup_packed_block_types(pbt)
    CartBondedEnergyTerm(param_db=new_db, device=torch_device).setup_packed_block_types(
        pbt
    )
    assert len(pbt._cartbonded_annotation) == 2

    ala_idx = next(i for i, bt in enumerate(pbt.active_block_types) if bt.name == "ALA")
    dflt_params = dflt_ann[ala_idx].cartbonded_params
    new_params = new_ann[ala_idx].cartbonded_params
    for key, dflt_val in dflt_params.items():
        new_val = new_params[key]
        if key == ("UNIQUE_ID:ALA:CA", "UNIQUE_ID:ALA:CB"):
            assert len(dflt_val) == len(new_val)
            for i, (a, b) in enumerate(zip(dflt_val, new_val)):
                assert (b == 2.0 and a != b) if i == 1 else (a == b)
        else:
            assert dflt_val == new_val


def test_cuda_rotamer_connection_cache_matches_cpu_and_is_deterministic(
    ubq_pdb, default_database
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")

    def score_on(device):
        pose = pose_stack_from_file(
            ubq_pdb,
            device=device,
            residue_end=15,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
        task = PackerTask(pose, PackerPalette())
        task.restrict_to_repacking()
        task.add_conformer_sampler(IncludeCurrentSampler())
        task.add_conformer_sampler(
            create_dunbrack_sampler_from_database(default_database, device=device)
        )
        pose, rotamers = build_rotamers(
            pose, SetPackerTask.from_packer_task(task), pose.packed_block_types.chem_db
        )
        term = CartBondedEnergyTerm(param_db=default_database, device=device)
        _setup_pbt(term, pose.packed_block_types)
        term.setup_poses(pose)
        scorer = term.render_rotamer_scoring_module(pose, rotamers)
        with torch.no_grad():
            vals1, idx1 = scorer(rotamers.coords)
            vals2, idx2 = scorer(rotamers.coords)
        return vals1.cpu(), idx1.cpu(), vals2.cpu(), idx2.cpu()

    cpu_v1, cpu_i1, _, _ = score_on(torch.device("cpu"))
    cuda_v1, cuda_i1, cuda_v2, cuda_i2 = score_on(torch.device("cuda", 0))
    assert torch.equal(cuda_i1, cpu_i1) and torch.equal(cuda_i2, cuda_i1)
    torch.testing.assert_close(cuda_v2, cuda_v1, rtol=0, atol=0)
    torch.testing.assert_close(cuda_v1, cpu_v1, rtol=1e-4, atol=1e-4)


def test_cartbonded_torsion_near_collinear_taper_boundary_and_large_phase(
    ubq_pdb, default_database, torch_device
):
    def _pose_on(dev):
        return repeat_pose_stack(
            pose_stack_from_file(
                ubq_pdb,
                device=dev,
                residue_start=57,
                residue_end=59,
                optimize_hydrogens=False,
                missing_density_distance_threshold=0.0,
            ),
            2,
        )

    pose = _pose_on(torch_device)
    atoms = ("CB", "CG", "CD1", "HD1")
    (row,) = (
        r
        for r in default_database.scoring.cartbonded.residue_params[
            "TYR"
        ].torsion_parameters
        if (r.atm1, r.atm2, r.atm3, r.atm4) == atoms
    )
    offset = int(pose.block_coord_offset[0, 1])
    bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
    indices = [offset + bt.atom_to_idx[a] for a in atoms]

    scorer = _render_single_res_scorer(
        default_database, pose, "TYR", torsion_parameters=(row,)
    )
    c32 = pose.coords.detach().to(torch.float32).clone()
    c32[0, indices] = torch.tensor(
        [[0.01, 1e-18, 0.0], [0.01, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=torch.float32,
        device=torch_device,
    )
    c32[1, indices] = torch.tensor(
        [
            [0.9974971, 0.070708, 0.0],
            [0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=torch.float32,
        device=torch_device,
    )
    c32.requires_grad_(True)
    e32 = scorer(c32)[row.type]
    (g32,) = torch.autograd.grad(e32.sum(), c32)
    assert torch.isfinite(e32[0]) and torch.isfinite(g32[0]).all()

    c64 = c32.detach().to(torch.float64).requires_grad_(True)
    (g64,) = torch.autograd.grad(scorer(c64)[row.type].sum(), c64)
    torch.testing.assert_close(
        g32[1, indices], g64[1, indices].to(torch.float32), rtol=1e-4, atol=1e-4
    )

    big_phase = attrs.evolve(row, k1=2.5, phi1=1e6)
    scorer_dev = _render_single_res_scorer(
        default_database, pose, "TYR", torsion_parameters=(big_phase,)
    )
    pose_cpu = pose if torch_device.type == "cpu" else _pose_on(torch.device("cpu"))
    scorer_cpu = _render_single_res_scorer(
        default_database, pose_cpu, "TYR", torsion_parameters=(big_phase,)
    )
    x_dev = pose.coords.detach().to(torch.float32).clone().requires_grad_(True)
    x_cpu = x_dev.detach().cpu().requires_grad_(True)
    e_dev = scorer_dev(x_dev)[big_phase.type]
    (g_dev,) = torch.autograd.grad(e_dev.sum(), x_dev)
    e_cpu = scorer_cpu(x_cpu)[big_phase.type]
    (g_cpu,) = torch.autograd.grad(e_cpu.sum(), x_cpu)
    torch.testing.assert_close(e_dev.cpu(), e_cpu, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_dev.cpu(), g_cpu, rtol=1e-4, atol=1e-4)


def test_cartbonded_length_large_k_and_nan_mode_parity(default_database, torch_device):
    pose = extended_pose_stack_from_sequences(["A", "A"], device=torch_device)
    (row,) = (
        r
        for r in default_database.scoring.cartbonded.residue_params[
            "ALA"
        ].length_parameters
        if (r.atm1, r.atm2) == ("CA", "CB")
    )
    large_k = attrs.evolve(row, K=1e25, x0=1.0)
    scorer = _render_single_res_scorer(
        default_database, pose, "ALA", length_parameters=(large_k,)
    )

    bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    offset = int(pose.block_coord_offset[0, 0])
    i_ca, i_cb = offset + bt.atom_to_idx["CA"], offset + bt.atom_to_idx["CB"]

    coords = pose.coords.detach().to(torch.float32).clone()
    coords[0, i_ca] = torch.tensor([0.0, 0.0, 0.0], device=torch_device)
    coords[0, i_cb] = torch.tensor([1e-14, 0.0, 0.0], device=torch_device)
    coords[1, i_ca] = torch.tensor([float("nan"), 0.0, 0.0], device=torch_device)
    coords[1, i_cb] = torch.tensor([1.0, 0.0, 0.0], device=torch_device)

    with torch.no_grad():
        e_nograd = scorer(coords)[large_k.type]
    c_grad = coords.detach().requires_grad_(True)
    e_grad = scorer(c_grad)[large_k.type]
    (g,) = torch.autograd.grad(e_grad.sum(), c_grad)

    expected = torch.tensor(0.5e25, dtype=torch.float32, device=torch_device)
    assert torch.isfinite(e_nograd[0]) and torch.isfinite(e_grad[0])
    assert torch.isfinite(g[0]).all()
    torch.testing.assert_close(e_nograd[0], expected, rtol=1e-5, atol=0.0)
    torch.testing.assert_close(e_grad[0], e_nograd[0], rtol=0.0, atol=0.0)
    assert torch.isnan(e_nograd[1]) and torch.isnan(e_grad[1])
    assert torch.isnan(g[1, i_ca]).any() and torch.isnan(g[1, i_cb]).any()
