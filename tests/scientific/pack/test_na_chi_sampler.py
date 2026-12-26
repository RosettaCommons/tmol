"""Nucleotide rotamers and their relation to the scored torsion distributions."""

import copy

import attr

import numpy as np
import pytest

from tmol_core.pack import samplers
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import to_numpy
from tmol_core.scoring import na_torsion_reference
from tmol_core.scoring.na_torsion import BASE_FOR_NAME3, SYN_MEAN, SYN_RANGE


def test_na_sampler_builds_for_nucleotides_only(
    api, backend, default_database, pbt, device
):
    if backend.framework == "torch":
        # An unindexed CUDA device must resolve to the current GPU.
        sampler = api.pack.NaChiRotamerSampler.from_database(
            default_database, device=backend.module.device(device.type)
        )
        assert sampler.device == sampler.params.chi_means.device == device
    else:
        sampler = backend.na_sampler(default_database)
    for bt in pbt.active_block_types:
        assert sampler.defines_rotamers_for_residue_type(bt) == (
            bt.name3 in BASE_FOR_NAME3
        ), bt.name


def test_na_element_assignments_are_part_of_annotation_identity(
    backend, default_database, pbt
):
    sampler = backend.na_sampler(default_database)
    initial = to_numpy(sampler.annotate_packed_block_types(pbt)["ring"]).copy()
    assert np.any(initial >= 0)
    # Changing the ring oxygen's element in place hides the heterocycle.
    elements = sampler.element_for_atom_type
    oxygen = {name: el for name, el in elements.items() if el == "O"}
    elements.update(dict.fromkeys(oxygen, "C"))
    changed = sampler.annotate_packed_block_types(pbt)
    assert np.all(to_numpy(changed["ring"]) == -1)
    elements.update(oxygen)
    restored = sampler.annotate_packed_block_types(pbt)
    np.testing.assert_array_equal(to_numpy(restored["ring"]), initial, strict=True)


def test_repeated_tasks_refresh_changed_fingerprints(
    api, backend, default_database, pbt, device
):
    sampler = backend.na_sampler(default_database)
    chemical = pbt.chem_db
    residue = pbt.active_block_types[0]

    def annotate(current=sampler, database=chemical):
        if backend.framework == "torch":
            from tmol.pack.rotamer._build_rotamers import _annotate_everything

            _annotate_everything(database, (current,), pbt)
        else:
            pbt.chem_db = database
            api.pack.prepare_atom_copy_plan(pbt, (current,))
        return residue.mc_fingerprints

    original = annotate()
    assert annotate() is original
    residue.mc_fingerprints = {}
    replaced = residue.mc_fingerprints
    assert annotate() is not replaced
    previous = residue.mc_fingerprints
    assert annotate(database=attr.evolve(chemical)) is not previous
    previous = annotate()
    sampler.element_for_atom_type["test_type"] = "O"
    assert annotate() is not previous

    class CustomSampler(api.pack.NaChiRotamerSampler):
        pass

    options = {"device": device} if backend.framework == "torch" else {}
    custom = CustomSampler.from_database(default_database, **options)
    assert annotate(custom) is not annotate(custom)


def _set_task(pose, sampler):
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(sampler)
    return SetPackerTask.from_packer_task(task)


@pytest.fixture
def sample(backend, default_database):
    def run(pdb, *, chi_sample_level=0):
        pose = backend.canonical_pdb_pose(pdb)
        sampler = backend.na_sampler(
            default_database, chi_sample_level=chi_sample_level
        )
        counts, owners, _, chi = sampler.sample_chi_for_poses(
            pose, _set_task(pose, sampler)
        )
        return sampler, to_numpy(counts), to_numpy(owners), to_numpy(chi)

    return run


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_na_sampler_chi_sit_at_scored_minima(fixture, request, sample):
    """At level zero each chi equals an anti mean or the fixed syn mean."""
    sampler, counts, owners, chi = sample(request.getfixturevalue(fixture))
    assert chi.shape[0] > 0
    assert counts.sum() == owners.shape[0] == chi.shape[0]
    assert owners.dtype == np.int32
    means = to_numpy(sampler._param_value("chi_means"))
    allowed = np.append(means.ravel(), SYN_MEAN)
    closest = np.abs(np.rad2deg(chi[:, :1]) - allowed).min(axis=1)
    assert closest.max() < 1e-3


def test_na_sampler_syn_is_rna_only(dna_pdb, rna_pdb, sample):
    def has_syn(pdb):
        _, _, _, chi = sample(pdb)
        angles = np.rad2deg(chi[:, 0])
        return np.any((angles >= SYN_RANGE[0]) & (angles <= SYN_RANGE[1]))

    assert not has_syn(dna_pdb)
    assert has_syn(rna_pdb)


@pytest.mark.parametrize("fixture,n_proton_chi", [("dna_pdb", 1), ("rna_pdb", 2)])
def test_na_sampler_expands_proton_chis(fixture, n_proton_chi, request, sample):
    """Column zero is glycosidic. Only varying columns represent sampled protons."""
    _, _, _, chi = sample(request.getfixturevalue(fixture))
    sampled = [np.unique(column) for column in chi[:, 1:].T]
    sampled = [values for values in sampled if values.size > 1]
    assert len(sampled) == n_proton_chi
    expected = sorted(
        (s + e) % 360.0 for s in (60.0, -60.0, 180.0) for e in (0.0, 20.0, -20.0)
    )
    for values in sampled:
        # A block without this chi contributes zero in its column.
        angles = np.rad2deg(values[values != 0])
        assert sorted(float(v) % 360.0 for v in angles) == pytest.approx(
            expected, abs=1e-3
        )


def test_na_sampler_chi_level_widens_the_rotamer_set(rna_pdb, sample):
    _, baseline, _, _ = sample(rna_pdb)
    _, expanded, _, _ = sample(rna_pdb, chi_sample_level=1)
    assert expanded.sum() == 3 * baseline.sum()


def test_single_rna_nucleotide_respects_proton_expansion_budget(
    api, backend, default_database, device
):
    # Both termini and the ribose supply a hydroxyl. Expanding all three
    # would give 9**3 combinations, above the default expansion limit of 100.
    pose = api.extended_pose_stack_from_sequences("a[RA]", device=device)
    sampler = backend.na_sampler(default_database, chi_sample_level=1)
    _, _, _, chi = sampler.sample_chi_for_poses(pose, _set_task(pose, sampler))
    assert len(np.unique(to_numpy(chi)[:, 1:], axis=0)) == 3**3


def test_na_sampler_measures_only_enabled_na_puckers(
    protein_dna_pdb, default_database, backend, monkeypatch
):
    """Protein blocks in a mixed complex must not enter the sugar-pucker kernel."""
    poses = backend.canonical_pdb_pose(protein_dna_pdb)
    sampler = backend.na_sampler(default_database)
    task = _set_task(poses, sampler)
    sampler.annotate_packed_block_types(poses.packed_block_types)
    sampler_index = task.conformer_sampler_index[id(sampler)]
    allowed = task.per_block_conformer_sampler_allowed[
        task.cons_bt_pose, task.cons_bt_block, sampler_index
    ]
    builds = poses.packed_block_types.na_chi_sampler_cache["builds_bt"][
        task.cons_bt_block_type
    ]
    block_type_allowed = task.per_block_is_block_type_allowed[
        task.cons_bt_pose, task.cons_bt_block, task.cons_bt_which_block_type
    ]
    active = allowed & builds & block_type_allowed
    active_pose = task.cons_bt_pose[active]
    active_block = task.cons_bt_block[active]
    expected = np.unique(to_numpy(active_pose * poses.max_n_blocks + active_block)).size
    assert 0 < expected < task.cons_bt_block_type.shape[0]

    calls = []
    original = na_torsion_reference.pucker_weights

    def record_pucker_count(xyz, temperature):
        calls.append(xyz.shape[0])
        return original(xyz, temperature)

    monkeypatch.setattr(na_torsion_reference, "pucker_weights", record_pucker_count)
    sampler.sample_chi_for_poses(poses, task)

    assert calls == [expected]


@pytest.mark.parametrize("fixture", ["dna_pdb", "rna_pdb"])
def test_na_build_rotamers(fixture, request, default_database, backend, api):
    pose = backend.canonical_pdb_pose(request.getfixturevalue(fixture))
    task = _set_task(pose, backend.na_sampler(default_database))
    _, rotamers = api.pack.build_rotamers(pose, task, default_database.chemical)
    assert rotamers is not None
    assert rotamers.coords.shape[0] > 0
    assert np.isfinite(to_numpy(rotamers.coords)).all()


def test_na_mutation_rotamers_preserve_sugar_coordinates(
    dna_pdb, default_database, backend, api
):
    """A base substitution is anchored to the input nucleotide sugar."""
    pose = backend.canonical_pdb_pose(dna_pdb)
    types = pose.packed_block_types.active_block_types
    names = np.array([bt.name3 for bt in types])
    dg = next(i for i, name in enumerate(names) if name == "DG")
    pose_ind, block = np.argwhere(to_numpy(pose.block_type_ind) == dg)[0]
    mask = np.zeros(pose.block_type_ind.shape, dtype=bool)
    mask[pose_ind, block] = True
    mask = backend.array(mask)
    task = PackerTask(pose, PackerPalette())
    task.restrict_to_repacking(~mask)
    task.restrict_absent_name3s({"DA"}, mask)
    task.add_conformer_sampler(backend.na_sampler(default_database))
    _, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), default_database.chemical
    )
    rot_types = to_numpy(rotamers.block_type_ind_for_rot)
    selected = np.flatnonzero(
        (to_numpy(rotamers.pose_for_rot) == pose_ind)
        & (to_numpy(rotamers.block_ind_for_rot) == block)
        & (names[rot_types] == "DA")
    )
    assert selected.size > 0
    sugar_atoms = ("P", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "C1'")

    def sugar_indices(bt, offset):
        return [offset + types[bt].atom_to_idx[name] for name in sugar_atoms]

    start = int(pose.block_coord_offset[pose_ind, block])
    original = to_numpy(pose.coords)[pose_ind, sugar_indices(dg, start)]
    offsets = to_numpy(rotamers.coord_offset_for_rot)
    coords = to_numpy(rotamers.coords)
    for i in selected:
        mutated = coords[sugar_indices(rot_types[i], offsets[i])]
        np.testing.assert_allclose(
            mutated, original, atol=1e-3, rtol=0, strict=True, equal_nan=False
        )


def test_na_sampler_ignores_sampling_work_for_non_nucleotides(
    default_database, backend, pbt, monkeypatch
):
    sampler = backend.na_sampler(default_database)
    # TYR has real proton sampling, but is owned by a different sampler.
    source = next(bt for bt in pbt.active_block_types if bt.name == "TYR")
    rt = copy.copy(source)
    if hasattr(rt, "na_chi_sampler_params"):
        object.__delattr__(rt, "na_chi_sampler_params")
    assert rt.chi_samples

    def unexpected_tree(*args):
        raise AssertionError("NA sampler must not construct a protein chi tree")

    monkeypatch.setattr(samplers, "_annotate_residue_kinematics", unexpected_tree)
    sampler.annotate_residue_type(rt)
    assert rt.na_chi_sampler_params["base"] == -1
    assert rt.na_chi_sampler_params["proton_chi"] == []


@pytest.mark.parametrize("combos", [2**32, 2**31, 2**62, -1])
def test_nucleotide_counts_checked_before_cast_and_row_allocation(
    combos, rna_pdb, default_database, backend, monkeypatch
):
    pose = backend.canonical_pdb_pose(rna_pdb)
    sampler = backend.na_sampler(default_database, chi_sample_level=1)
    task = _set_task(pose, sampler)
    cache = dict(sampler.annotate_packed_block_types(pose.packed_block_types))
    cache["n_combos"] = backend.array(
        np.full(cache["n_combos"].shape, combos, np.int64)
    )
    monkeypatch.setattr(
        type(sampler), "annotate_packed_block_types", lambda self, pbt: cache
    )

    def premature_allocation(*args, **kwargs):
        raise AssertionError("Invalid counts must fail before rotamer row allocation")

    monkeypatch.setattr(type(sampler), "_fill_na_samples", premature_allocation)
    with pytest.raises(ValueError, match="Sampling count"):
        sampler.sample_chi_for_poses(pose, task)


@pytest.mark.parametrize("sample_syn", [True, False])
def test_na_sampler_device_path_matches_host_and_budget_check(
    rna_pdb, default_database, backend, monkeypatch, sample_syn
):
    """Device NA sampling and device budget checking match host results exactly."""
    if backend.framework != "torch":
        pytest.skip("Device NA sampling path is Torch-only; JAX always runs on host")
    pose = backend.canonical_pdb_pose(rna_pdb)
    sampler = attr.evolve(
        backend.na_sampler(default_database, chi_sample_level=1),
        sample_syn=sample_syn,
    )
    task = _set_task(pose, sampler)
    monkeypatch.setattr(samplers, "_sample_on_host", lambda be, arr: True)
    host = sampler.sample_chi_for_poses(pose, task)

    monkeypatch.setattr(samplers, "_sample_on_host", lambda be, arr: False)
    dev = sampler.sample_chi_for_poses(pose, task)
    for h_arr, d_arr in zip(host, dev, strict=True):
        np.testing.assert_allclose(
            to_numpy(d_arr), to_numpy(h_arr), rtol=0, atol=1e-6, strict=True
        )

    # Empty active mask exercises zero-total and zero-active early returns on device.
    empty_allowed = backend.array(
        np.zeros_like(to_numpy(task.is_cons_bt_allowed), dtype=bool)
    )
    empty_task = copy.copy(task)
    empty_task.is_cons_bt_allowed = empty_allowed
    e_counts, e_owners, e_atoms, e_chi = sampler.sample_chi_for_poses(pose, empty_task)
    assert to_numpy(e_counts).sum() == 0 and e_owners.shape == (0,)
    assert e_atoms.shape[0] == 0 and e_chi.shape[0] == 0

    # Device budget check enforces chi_sample_budget identically to host.
    ok_task = copy.copy(task)
    ok_task.chi_sample_budget = (100_000,)
    samplers._check_task_sample_budget(ok_task, [dev])
    tight_task = copy.copy(task)
    tight_task.chi_sample_budget = (1,)
    with pytest.raises(ValueError, match="budget|limit|sample"):
        samplers._check_task_sample_budget(tight_task, [dev])
