"""Proton sampling must not displace a nucleotide's covalent scaffold."""

import numpy as np
import pytest

from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import to_numpy
from tests.data import data_path


@pytest.mark.parametrize(
    "fixture",
    [
        "na_dna_5mc_1d17",
        "na_dna_8og_183d",
        "na_rna_psu_1bzt",
        "na_rna_2ome_310d",
        "na_dna_ttd_1ttd",
    ],
)
def test_proton_rotamers_and_packing_preserve_heavy_atoms(api, device, fixture):
    pose, context = api.pose_stack_from_file(
        data_path("ncaa_fixtures") / f"{fixture}.cif",
        device=device,
        prepare_ligands=True,
        ligand_seed=20250828,
        optimize_hydrogens=False,
        return_context=True,
    )
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(api.pack.OptHSampler(flip_NHQ=False))
    _, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), context.parameter_database.chemical
    )
    elements = {
        a.name: a.element for a in context.parameter_database.chemical.atom_types
    }
    heavy_indices = []
    coords = to_numpy(pose.coords)[0]
    rot_coords = to_numpy(rotamers.coords)
    for block, bt_index in enumerate(pose.block_type_ind[0].tolist()):
        bt = pose.packed_block_types.active_block_types[bt_index]
        heavy = np.array(
            [i for i, a in enumerate(bt.atoms) if elements[a.atom_type] != "H"]
        )
        indices = heavy + int(pose.block_coord_offset[0, block])
        heavy_indices.append(indices)
        first = int(rotamers.rot_offset_for_block[0, block])
        count = int(rotamers.n_rots_for_block[0, block])
        assert count > 0
        starts = to_numpy(rotamers.coord_offset_for_rot)[first : first + count]
        actual = rot_coords[starts[:, None] + heavy]
        np.testing.assert_allclose(
            actual,
            np.broadcast_to(coords[indices], actual.shape),
            atol=2e-4,
            rtol=0,
            equal_nan=False,
            err_msg=f"{fixture}, {bt.name}, block {block}",
        )
    score = api.beta2016_score_function(
        device=device, param_db=context.parameter_database
    )
    packed = api.pack_rotamers(pose, score, task, verbose=False)
    indices = np.concatenate(heavy_indices)
    np.testing.assert_allclose(
        to_numpy(packed.coords)[0, indices],
        coords[indices],
        atol=2e-4,
        rtol=0,
        equal_nan=False,
    )
