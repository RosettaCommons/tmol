import torch
import attrs

from tmol.database.scoring import CartBondedDatabase
from tmol.score import CartBondedEnergyTerm
from tmol import PackedBlockTypes
from tmol_core.scoring.cartbonded import CartBondedPreparation


def _preparation(database):
    scoring = database.scoring
    return CartBondedPreparation(scoring.cartbonded, scoring.genbonded.rosetta_typed)


def test_annotate_twice(fresh_default_restype_set, default_database, torch_device):
    cpu_device = torch.device("cpu")
    cartbonded_energy_cpu = CartBondedEnergyTerm(
        param_db=default_database, device=cpu_device
    )
    cartbonded_energy_device = CartBondedEnergyTerm(
        param_db=default_database, device=torch_device
    )

    pbt_cpu = PackedBlockTypes.from_restype_list(
        fresh_default_restype_set.chem_db,
        fresh_default_restype_set,
        fresh_default_restype_set.residue_types,
        device=cpu_device,
    )
    pbt_device = PackedBlockTypes.from_restype_list(
        fresh_default_restype_set.chem_db,
        fresh_default_restype_set,
        fresh_default_restype_set.residue_types,
        device=torch_device,
    )

    bt_list_cpu = pbt_cpu.active_block_types
    bt_list_device = pbt_device.active_block_types

    for bt in bt_list_cpu:
        cartbonded_energy_cpu.setup_block_type(bt)
    cartbonded_energy_cpu.setup_packed_block_types(pbt_cpu)

    for bt in bt_list_device:
        cartbonded_energy_device.setup_block_type(bt)
    cartbonded_energy_device.setup_packed_block_types(pbt_device)

    assert hasattr(pbt_cpu, "_cartbonded_annotation")
    assert hasattr(pbt_device, "_cartbonded_annotation")


def test_annotate_restypes(
    fresh_default_packed_block_types, default_database, torch_device: torch.device
):
    cartbonded_energy = CartBondedEnergyTerm(
        param_db=default_database, device=torch_device
    )

    pbt = fresh_default_packed_block_types
    bt_list = pbt.active_block_types

    for bt in bt_list:
        cartbonded_energy.setup_block_type(bt)
    tables = cartbonded_energy.setup_packed_block_types(pbt)

    assert hasattr(pbt, "_cartbonded_annotation")
    assert all(t.device == torch_device for t in tables)

    host = _preparation(default_database).prepare_packed(bt_list)
    hash_keys = torch.from_numpy(host.cartbonded_params_hash_keys)
    parameter_keys = hash_keys[hash_keys[:, 0] != -1, :-1]
    n_parameters = host.cartbonded_params_hash_values.shape[0]
    assert parameter_keys.shape[0] == n_parameters
    assert torch.unique(parameter_keys, dim=0).shape[0] == parameter_keys.shape[0]

    repeated = cartbonded_energy.setup_packed_block_types(pbt)
    assert all(a is b for a, b in zip(tables, repeated))


def test_hack_cartbonded_params(
    fresh_default_packed_block_types, default_database, torch_device: torch.device
):
    # let's define a new set of cartbonded parameters where we have changed the
    # ideal CA-CB bond length for alanine
    cartb_db = default_database.scoring.cartbonded
    ala_res_params = cartb_db.residue_params["ALA"]
    ind_of_cacb_length_param = next(
        i
        for i, param in enumerate(ala_res_params.length_parameters)
        if param.atm1 == "CA" and param.atm2 == "CB"
    )
    new_ca_cb_length_params = (
        ala_res_params.length_parameters[:ind_of_cacb_length_param]
        + (
            attrs.evolve(
                ala_res_params.length_parameters[ind_of_cacb_length_param], x0=2.0
            ),
        )
        + ala_res_params.length_parameters[ind_of_cacb_length_param + 1 :]
    )
    new_ala_res_params = attrs.evolve(
        ala_res_params, length_parameters=new_ca_cb_length_params
    )
    new_residue_params = dict(cartb_db.residue_params)
    new_residue_params["ALA"] = new_ala_res_params

    new_cartb_db = CartBondedDatabase.from_cartres_dict(new_residue_params)
    new_scoring_db = attrs.evolve(default_database.scoring, cartbonded=new_cartb_db)
    new_database = attrs.evolve(default_database, scoring=new_scoring_db)

    pbt = fresh_default_packed_block_types

    dflt_cartbonded_energy = CartBondedEnergyTerm(
        param_db=default_database, device=torch_device
    )
    new_cartbonded_energy = CartBondedEnergyTerm(
        param_db=new_database, device=torch_device
    )

    default_block_annotations = [
        _preparation(default_database).prepare_block(bt)
        for bt in pbt.active_block_types
    ]
    new_block_annotations = [
        _preparation(new_database).prepare_block(bt) for bt in pbt.active_block_types
    ]
    dflt_cartbonded_energy.setup_packed_block_types(pbt)
    new_cartbonded_energy.setup_packed_block_types(pbt)

    assert len(pbt._cartbonded_annotation) == 2

    ala_index = next(
        i for i, bt in enumerate(pbt.active_block_types) if bt.name == "ALA"
    )
    dflt_ala_cartb_params = default_block_annotations[ala_index]
    new_ala_cartb_params = new_block_annotations[ala_index]

    dflt_ala_params = dflt_ala_cartb_params.cartbonded_params
    new_ala_params = new_ala_cartb_params.cartbonded_params

    for key in dflt_ala_params:
        dflt_param = dflt_ala_params[key]
        new_param = new_ala_params[key]
        if key == ("UNIQUE_ID:ALA:CA", "UNIQUE_ID:ALA:CB"):
            assert len(dflt_param) == len(new_param)
            for i, (dflt_subparam, new_subparam) in enumerate(
                zip(dflt_param, new_param)
            ):
                if i == 1:
                    assert new_subparam == 2.0
                    assert dflt_subparam != new_subparam
                else:
                    assert dflt_subparam == new_subparam

        else:
            assert dflt_param == new_param


def test_cuda_rotamer_connection_cache_matches_cpu_and_is_deterministic(
    ubq_pdb, default_database
):
    import pytest
    from tmol import pose_stack_from_file, PackerPalette, PackerTask
    from tmol.pack import (
        SetPackerTask,
        IncludeCurrentSampler,
        build_rotamers,
        create_dunbrack_sampler_from_database,
    )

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
        for bt in pose.packed_block_types.active_block_types:
            term.setup_block_type(bt)
        term.setup_packed_block_types(pose.packed_block_types)
        term.setup_poses(pose)
        scorer = term.render_rotamer_scoring_module(pose, rotamers)
        with torch.no_grad():
            vals1, idx1 = scorer(rotamers.coords)
            vals2, idx2 = scorer(rotamers.coords)
        return vals1.cpu(), idx1.cpu(), vals2.cpu(), idx2.cpu()

    cpu_v1, cpu_i1, _, _ = score_on(torch.device("cpu"))
    cuda_v1, cuda_i1, cuda_v2, cuda_i2 = score_on(torch.device("cuda", 0))
    assert torch.equal(cuda_i1, cpu_i1)
    assert torch.equal(cuda_i2, cuda_i1)
    torch.testing.assert_close(cuda_v2, cuda_v1, rtol=0, atol=0)
    torch.testing.assert_close(cuda_v1, cpu_v1, rtol=1e-4, atol=1e-4)


def test_cartbonded_torsion_near_collinear_taper_boundary_and_large_phase(
    ubq_pdb, default_database, torch_device: torch.device
):
    """Indexed torsions preserve finite near-collinear grads, taper-boundary grads, and large-phase trig."""
    from tmol import pose_stack_from_file
    from tmol.pose import repeat_pose_stack
    from tmol_core.database.cartbonded import CartRes

    base_pose = pose_stack_from_file(
        ubq_pdb,
        device=torch_device,
        residue_start=57,
        residue_end=59,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose = repeat_pose_stack(base_pose, 2)
    params = default_database.scoring.cartbonded.residue_params
    atoms = ("CB", "CG", "CD1", "HD1")
    (row,) = (
        r
        for r in params["TYR"].torsion_parameters
        if (r.atm1, r.atm2, r.atm3, r.atm4) == atoms
    )
    offset = int(pose.block_coord_offset[0, 1])
    bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
    indices = [offset + bt.atom_to_idx[a] for a in atoms]

    def _render_single_torsion(custom_row, dev):
        empty = CartRes((), (), (), (), ())
        selected = dict.fromkeys(params, empty)
        selected["TYR"] = attrs.evolve(empty, torsion_parameters=(custom_row,))
        cart_db = CartBondedDatabase.from_cartres_dict(selected)
        db = attrs.evolve(
            default_database,
            scoring=attrs.evolve(default_database.scoring, cartbonded=cart_db),
        )
        p = (
            pose
            if dev == pose.device
            else repeat_pose_stack(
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
        )
        term = CartBondedEnergyTerm(param_db=db, device=dev)
        for b in p.packed_block_types.active_block_types:
            term.setup_block_type(b)
        term.setup_packed_block_types(p.packed_block_types)
        term.setup_poses(p)
        return term.render_whole_pose_scoring_module(p)

    # Near-collinear nonsingular torsion (pose 0) and smoothstep boundary where
    # weight == 1.0f while dweight != 0 (pose 1).
    scorer = _render_single_torsion(row, torch_device)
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

    assert torch.isfinite(e32[0])
    assert torch.isfinite(g32[0]).all()

    c64 = c32.detach().to(torch.float64).requires_grad_(True)
    e64 = scorer(c64)[row.type]
    (g64,) = torch.autograd.grad(e64.sum(), c64)
    torch.testing.assert_close(
        g32[1, indices], g64[1, indices].to(torch.float32), rtol=1e-4, atol=1e-4
    )

    # Large phase offset phi1 = 1e6: must match CPU reference in both energy & grad.
    big_phase_row = attrs.evolve(row, k1=2.5, phi1=1e6)
    scorer_dev = _render_single_torsion(big_phase_row, torch_device)
    scorer_cpu = _render_single_torsion(big_phase_row, torch.device("cpu"))
    x_dev = pose.coords.detach().to(torch.float32).clone().requires_grad_(True)
    x_cpu = x_dev.detach().cpu().requires_grad_(True)
    e_dev = scorer_dev(x_dev)[big_phase_row.type]
    (g_dev,) = torch.autograd.grad(e_dev.sum(), x_dev)
    e_cpu = scorer_cpu(x_cpu)[big_phase_row.type]
    (g_cpu,) = torch.autograd.grad(e_cpu.sum(), x_cpu)
    torch.testing.assert_close(e_dev.cpu(), e_cpu, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(g_dev.cpu(), g_cpu, rtol=1e-4, atol=1e-4)


def test_cartbonded_length_large_k_and_nan_mode_parity(
    default_database, torch_device: torch.device
):
    """Bond length matches 0.5*K*(d-x0)^2 across modes without overflow and propagates NaNs."""
    from tmol import extended_pose_stack_from_sequences
    from tmol_core.database.cartbonded import CartRes

    pose = extended_pose_stack_from_sequences(["A", "A"], device=torch_device)
    params = default_database.scoring.cartbonded.residue_params
    (row,) = (
        r for r in params["ALA"].length_parameters if (r.atm1, r.atm2) == ("CA", "CB")
    )
    large_k_row = attrs.evolve(row, K=1e25, x0=1.0)
    empty = CartRes((), (), (), (), ())
    selected = dict.fromkeys(params, empty)
    selected["ALA"] = attrs.evolve(empty, length_parameters=(large_k_row,))
    cart_db = CartBondedDatabase.from_cartres_dict(selected)
    db = attrs.evolve(
        default_database,
        scoring=attrs.evolve(default_database.scoring, cartbonded=cart_db),
    )
    term = CartBondedEnergyTerm(param_db=db, device=torch_device)
    for bt in pose.packed_block_types.active_block_types:
        term.setup_block_type(bt)
    term.setup_packed_block_types(pose.packed_block_types)
    term.setup_poses(pose)
    scorer = term.render_whole_pose_scoring_module(pose)

    bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 0])]
    offset = int(pose.block_coord_offset[0, 0])
    i_ca = offset + bt.atom_to_idx["CA"]
    i_cb = offset + bt.atom_to_idx["CB"]

    coords = pose.coords.detach().to(torch.float32).clone()
    coords[0, i_ca] = torch.tensor([0.0, 0.0, 0.0], device=torch_device)
    coords[0, i_cb] = torch.tensor([1e-14, 0.0, 0.0], device=torch_device)
    coords[1, i_ca] = torch.tensor([float("nan"), 0.0, 0.0], device=torch_device)
    coords[1, i_cb] = torch.tensor([1.0, 0.0, 0.0], device=torch_device)

    with torch.no_grad():
        e_nograd = scorer(coords)[large_k_row.type]

    c_grad = coords.detach().requires_grad_(True)
    e_grad = scorer(c_grad)[large_k_row.type]
    (g,) = torch.autograd.grad(e_grad.sum(), c_grad)

    expected = torch.tensor(0.5e25, dtype=torch.float32, device=torch_device)
    assert torch.isfinite(e_nograd[0]) and torch.isfinite(e_grad[0])
    assert torch.isfinite(g[0]).all()
    torch.testing.assert_close(e_nograd[0], expected, rtol=1e-5, atol=0.0)
    torch.testing.assert_close(e_grad[0], e_nograd[0], rtol=0.0, atol=0.0)
    assert torch.isnan(e_nograd[1]) and torch.isnan(e_grad[1])
    assert torch.isnan(g[1, i_ca]).any() and torch.isnan(g[1, i_cb]).any()
