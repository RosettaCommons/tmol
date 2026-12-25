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
