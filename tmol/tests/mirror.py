"""Mirrored peptide inputs for Torch scoring, sampling and packing."""

import numpy

from tmol import (
    PackerPalette,
    PackerTask,
    atom_array_from_file,
    pose_stack_from_atom_array,
)
from tmol.pack import (
    SetPackerTask,
    IncludeCurrentSampler,
    FixedAAChiSampler,
    build_rotamers,
    create_dunbrack_sampler_from_database,
)
from tmol.tests.data import data_path

FIXTURE_DIR = data_path("ncaa_fixtures")
MIRROR_PAIR = "6dmz_mod"


def mirror_pose(stem, param_db, torch_device, hydrogen_policy="preserve"):
    array = atom_array_from_file(FIXTURE_DIR / f"{stem}.cif")
    if hydrogen_policy == "rebuild":
        array = array[~numpy.isin(array.element, ["H", "D"])]
    return pose_stack_from_atom_array(
        array,
        device=torch_device,
        param_db=param_db,
        optimize_hydrogens=False,
        ligand_hydrogens="input" if hydrogen_policy == "preserve" else "names",
    )


def build_mirror_rotamers(database, device, side, expanded=False):
    pose = mirror_pose(f"{MIRROR_PAIR}_{side}", database, device)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    for sampler in (
        IncludeCurrentSampler(),
        FixedAAChiSampler(),
        create_dunbrack_sampler_from_database(database, device=device),
    ):
        task.add_conformer_sampler(sampler)
    if expanded:
        task.or_expand_chi(0)
        task.or_expand_chi(1)
    return build_rotamers(pose, SetPackerTask.from_packer_task(task), database.chemical)
