from tmol.score import LJLKEnergyTerm
from tmol import PackedBlockTypes


def test_smoke(default_database, torch_device):
    ljlk_energy = LJLKEnergyTerm(param_db=default_database, device=torch_device)

    assert ljlk_energy.type_params.lj_radius.device == torch_device
    assert ljlk_energy.global_params.max_dis.device == torch_device


def test_beta_nov16_water_ljlk_parameters(default_database):
    params = {
        row.name: row for row in default_database.scoring.ljlk.atom_type_parameters
    }
    assert (
        params["Owat"].lj_radius,
        params["Owat"].lj_wdepth,
        params["Owat"].lk_dgfree,
    ) == (1.542743, 0.161947, -4.5480)
    assert (params["Hwat"].lj_radius, params["Hwat"].lj_wdepth) == (
        0.901681,
        0.01,
    )


def test_annotate_heavy_ats_in_tile(
    fresh_default_restype_set, default_database, torch_device
):
    ljlk_energy = LJLKEnergyTerm(param_db=default_database, device=torch_device)

    pbt = PackedBlockTypes.from_restype_list(
        default_database.chemical,
        fresh_default_restype_set,
        fresh_default_restype_set.residue_types,
        device=torch_device,
    )

    for rt in fresh_default_restype_set.residue_types:
        ljlk_energy.setup_block_type(rt)
        assert hasattr(rt, "ljlk_heavy_atoms_in_tile")
        assert hasattr(rt, "ljlk_n_heavy_atoms_in_tile")
    ljlk_energy.setup_packed_block_types(pbt)
    assert hasattr(pbt, "ljlk_heavy_atoms_in_tile")
    assert hasattr(pbt, "ljlk_n_heavy_atoms_in_tile")
