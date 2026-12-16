import numpy

from tests.data import data_path
from tmol_core.io import atom_array_from_file
from tmol_core.runtime import to_numpy
from .opth import checked_ubiquitin_rotamers


def test_optH_rotamer_sampler_flipNHQ(api, device):
    checked_ubiquitin_rotamers(api, device)


def test_optH_rotamer_sampler_no_flipNHQ(api, device):
    checked_ubiquitin_rotamers(api, device, flip_nhq=False)


def test_optH_flips_a_doubly_protonated_histidine_ring_back(api, device):
    # 1YG0 ASN13-HIS14-CYS15; His14 is deposited with HD1 and HE2 (HIS_POS).
    array = atom_array_from_file(
        data_path("atomworks_regressions/his_pos_ring_1yg0.cif.zst")
    )
    his = array.res_id == 14
    ring_names = ["ND1", "CD2", "CE1", "NE2", "HD1", "HD2", "HE1", "HE2"]
    ring = his & numpy.isin(array.atom_name, ring_names)
    cb, cg = (array.coord[his & (array.atom_name == n)][0] for n in ("CB", "CG"))
    axis = (cg - cb) / numpy.linalg.norm(cg - cb)
    arm = array.coord[ring] - cg
    flipped = array.copy()
    flipped.coord[ring] = cg + 2 * numpy.outer(arm @ axis, axis) - arm
    rings = []
    for structure in (array, flipped):
        pose = api.pose_stack_from_atom_array(
            structure, device=device, optimize_hydrogens=True
        )
        bt = pose.packed_block_types.active_block_types[int(pose.block_type_ind[0, 1])]
        assert bt.name == "HIS_POS"
        start = int(pose.block_coord_offset[0, 1])
        rings.append(
            to_numpy(pose.coords)[
                0, [start + bt.atom_to_idx[n] for n in ("ND1", "NE2")]
            ]
        )
    numpy.testing.assert_allclose(
        *rings, atol=0.1, rtol=0, strict=True, equal_nan=False
    )
