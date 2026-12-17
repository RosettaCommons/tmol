"""Dunbrack library subsets and isolated residue annotations."""

import attr

from tmol_core.backend import get_backend
from tmol_core.chemical import ChiSamples
from tmol_core.pose.builder import PoseStackBuilder
from tmol_core.runtime import backend_for_device
from . import fresh_pose


def fresh_scoring_pose(pose):
    return fresh_pose(pose, ("dunbrack_", "_dunbrack_"))


def ubiquitin(api, pdb, device, end=12):
    return api.pose_stack_from_file(
        pdb,
        device=device,
        residue_start=0,
        residue_end=end,
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


def with_library(database, library):
    scoring = attr.evolve(database.scoring, **{database._dunbrack_attribute: library})
    return attr.evolve(database, scoring=scoring)


def changed_database(database, change):
    dun = getattr(database.scoring, database._dunbrack_attribute)
    leu = next(
        row.dun_table_name for row in dun.dun_lookup if row.residue_name == "LEU"
    )
    lookup = tuple(
        (
            attr.evolve(row, dun_table_name=leu)
            if row.residue_name == "ILE" and change == "remap"
            else row
        )
        for row in dun.dun_lookup
        if change != "remove" or row.residue_name != "ILE"
    )
    return with_library(database, attr.evolve(dun, dun_lookup=lookup))


def select_libraries(database, kind):
    selected_residue = {"rotameric": "LEU", "semirotameric": "PHE", "empty": None}[kind]
    names = {
        row.dun_table_name
        for row in database.dun_lookup
        if row.residue_name == selected_residue
    }
    return attr.evolve(
        database,
        dun_lookup=tuple(
            row for row in database.dun_lookup if row.dun_table_name in names
        ),
        rotameric_libraries=tuple(
            lib for lib in database.rotameric_libraries if lib.table_name in names
        ),
        semi_rotameric_libraries=tuple(
            lib for lib in database.semi_rotameric_libraries if lib.table_name in names
        ),
    )


def fresh_sampler_pose(pose):
    return fresh_pose(pose, ("dun_sampler_", "_dun_sampler_"))


def sampler_ubiquitin(ubq_pdb, device):
    api = get_backend(backend_for_device(device).name)
    return fresh_sampler_pose(ubiquitin(api, ubq_pdb, device))


def own_chi_pose(ubq_pdb, device, expanded=False, n_poses=1, gapped=False):
    pose = sampler_ubiquitin(ubq_pdb, device)
    old = pose.packed_block_types
    samples = (ChiSamples("chi1", (-60.0, 60.0, 180.0), (), False),)
    if expanded:
        samples = (
            attr.evolve(samples[0], expansions=(20.0,)),
            ChiSamples("chi2", (-45.0, 45.0), (10.0,), False),
        )
    if gapped:
        samples = (ChiSamples("chi2", (-45.0, 45.0), (), False),)
    # Preserve valid ILE topology/coordinates, but explicitly supply its chi
    # without a library. Rebuild private types before constructing the task.
    types = [
        (
            attr.evolve(
                bt, base_name="XIL", dunbrack_reference=None, chi_samples=samples
            )
            if bt.base_name == "ILE"
            else bt
        )
        for bt in old.active_block_types
    ]
    pbt = type(old).from_restype_list(
        old.chem_db, old.restype_set, types, device=device
    )
    pose = pose.replace(packed_block_types=pbt)
    if n_poses > 1:
        pose = PoseStackBuilder.from_poses([pose] * n_poses, device=device)
    return pose, samples


def target_types(pose):
    return [
        i
        for i, bt in enumerate(pose.packed_block_types.active_block_types)
        if bt.base_name == "XIL"
    ]
