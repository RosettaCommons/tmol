"""Reusable score-term and PDB range inputs for both frontends."""

import copy

import attr
import biotite.structure as struc
import numpy as np

from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import (
    backend_for_device,
    backend_for_pose,
    get_runtime,
    to_numpy,
)
from tmol_core.scoring.channels import TERM_CHANNELS


def single_term(api, database, device, term):
    score = api.ScoreFunction(database, device=device)
    for channel in TERM_CHANNELS[term]:
        score.set_weight(api.ScoreType[channel], 1.0)
    return score


def sugar_pucker_cycle(amplitude):
    """Sweep all ten pucker slots without sampling a tie between apexes."""
    theta = 2 * np.pi * np.arange(5) / 5
    phase = np.arange(1, 360, 4)
    z = amplitude * np.cos(2 * theta + np.deg2rad(phase)[:, None])
    xyz = np.stack(np.broadcast_arrays(np.cos(theta), np.sin(theta), z), -1)
    # The cycle starts at C1'-exo (slot 5) and advances one slot per 36°.
    return xyz, (5 + (phase + 18) // 36) % 10


def pdb_pose(backend, path, *ranges):
    return pdb_pose_on_device(backend.api(), backend.device, path, *ranges)


def pdb_pose_on_device(api, device, path, *ranges):
    """Build selected residue ranges with chemical gaps at peptide cuts."""
    if not ranges:
        return api.pose_stack_from_file(
            path,
            device=device,
            optimize_hydrogens=False,
            missing_density_distance_threshold=0.0,
        )
    atoms = api.atom_array_from_file(path)
    starts = struc.get_residue_starts(atoms, add_exclusive_stop=True)
    parts = [atoms[starts[i] : starts[j]] for i, j in ranges]
    # A cut in a peptide exposes a gap, not a new chemical terminus.
    gaps = np.zeros((1, sum(j - i for i, j in ranges), 2), dtype=bool)
    offset = 0
    for i, j in ranges:
        gaps[0, offset, 0] = i > 0
        offset += j - i
        gaps[0, offset - 1, 1] = True
    return api.pose_stack_from_atom_array(
        struc.concatenate(parts),
        device=device,
        res_not_connected=backend_for_device(device).from_numpy(gaps, device=device),
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )


INFERENCE_TERMS = ("disulfide", "dunbrack", "elec", "genbonded", "hbond")


def inference_pose(api, device, ubq_pdb, disulfide_pdb):
    """The same uneven two-pose batch for value and allocation checks."""
    options = dict(
        device=device, optimize_hydrogens=False, missing_density_distance_threshold=0.0
    )
    return api.PoseStackBuilder.from_poses(
        [
            api.pose_stack_from_file(disulfide_pdb, **options),
            api.pose_stack_from_file(ubq_pdb, residue_end=15, **options),
        ],
        device=device,
    )


def repack_rotamers(api, pose, default_database, *, budget=(128, 64)):
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    if budget is not None:
        task.set_chi_sample_budget(*budget)
    task.add_conformer_sampler(
        get_runtime().dunbrack_sampler(default_database, device=pose.device)
    )
    return api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), default_database.chemical
    )


def fresh_pose(pose, prefixes):
    """Copy the block types without the requested scoring or sampler annotations."""
    old = pose.packed_block_types
    blocks = [copy.copy(bt) for bt in old.active_block_types]
    for bt in blocks:
        for name in tuple(vars(bt)):
            if name.startswith(prefixes):
                delattr(bt, name)
    packed = type(old).from_restype_list(
        old.chem_db, old.restype_set, blocks, device=pose.device
    )
    return pose.replace(packed_block_types=packed)


def switched_modules(setup, changed_first):
    """Render the first term again after a second database touched the same pose."""
    first, second = (1, 0) if changed_first else (0, 1)
    render = setup(first)
    original = render()
    other = setup(second)()
    again = render()
    return (original, first), (other, second), (again, first)


def perturb_coords(backend, coords, amplitude):
    xp = backend.xp
    indices = xp.arange(
        int(np.prod(coords.shape)), device=backend.device, dtype=xp.float32
    )
    wave = xp.sin(indices).reshape(coords.shape)
    return backend.array(to_numpy(coords), np.float64) + amplitude * wave


def scaled_genbonded(default_database, factor):
    gen = default_database.scoring.genbonded
    changed = attr.evolve(
        gen,
        # Synthetic ownership exercises canonical fixture topology with nonzero
        # generic terms. This does not propose changing production ownership.
        rosetta_typed=frozenset(),
        torsions=tuple(
            attr.evolve(
                p,
                **{
                    field: factor * getattr(p, field)
                    for field in ("k1", "k2", "k3", "k4", "offset")
                },
            )
            for p in gen.torsions
        ),
        impropers=tuple(attr.evolve(p, k=factor * p.k) for p in gen.impropers),
    )
    return attr.evolve(
        default_database,
        scoring=attr.evolve(default_database.scoring, genbonded=changed),
    )


def relax_score(api, database, device):
    """Keep the original FastRelax regression weights and term order."""
    score = api.ScoreFunction(database, device=device)
    for name, weight in {
        "fa_ljatr": 1.0,
        "fa_ljrep": 0.55,
        "fa_lk": 1.0,
        "fa_elec": 1.0,
        "hbond": 1.0,
        "lk_ball_iso": -0.38,
        "lk_ball": 0.92,
        "lk_bridge": -0.33,
        "lk_bridge_uncpl": -0.33,
        "dunbrack_rot": 0.76,
        "dunbrack_rotdev": 0.69,
        "dunbrack_semirot": 0.78,
        "cart_lengths": 0.5,
        "cart_angles": 0.5,
        "cart_torsions": 0.5,
        "cart_impropers": 0.5,
        "cart_hxltorsions": 0.5,
        "omega": 0.48,
        "rama": 1.0,
        "ref": 1.0,
        "disulfide": 1.0,
    }.items():
        score.set_weight(api.ScoreType[name], weight)
    return score


def relax_protein(api, pose, sfxn, **options):
    """Run one FastRelax repeat with current, fixed and Dunbrack rotamers."""
    sampler = backend_for_pose(pose).dunbrack_sampler(sfxn.param_db, device=pose.device)

    def repack(task):
        task.restrict_to_repacking()
        task.or_bump_check(True)
        for item in (sampler, FixedAAChiSampler(), IncludeCurrentSampler()):
            task.add_conformer_sampler(item)

    relaxed = api.fast_relax(
        pose,
        sfxn,
        task_operations=[repack],
        num_repeats=1,
        **options,
    )
    assert isinstance(relaxed, api.PoseStack)
    assert relaxed.n_poses == pose.n_poses
    assert np.isfinite(to_numpy(relaxed.coords)[to_numpy(relaxed.real_atoms)]).all()
    return relaxed
