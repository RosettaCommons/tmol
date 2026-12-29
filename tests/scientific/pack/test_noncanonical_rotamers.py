"""Noncanonical residues with explicitly sampled chi or a borrowed library."""

from __future__ import annotations

import itertools

import biotite.structure.info as info
import numpy
import pytest

from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.pack.samplers import FixedAAChiSampler, IncludeCurrentSampler
from tmol_core.runtime import get_runtime
from tmol_core.ligand._preparation import _prepare_polymer_residue
from tmol_core.ligand._registry import _rebuild_canonical_ordering
from tests.data import data_path
from tests.scientific.score.dunbrack import (
    own_chi_pose,
    select_libraries,
    target_types,
    with_library,
)

FIXTURE_DIR = data_path("ncaa_fixtures")
_NC = frozenset({"N", "C"})
_BORROWERS = {"HYP": "PRO", "MLE": "LEU", "B3K": "LYS", "BIL": "ILE"}
_SAME_NAMES = ("HYP", "MLE")
_STRUCTURES = {
    "HYP": "collagen_hyp_1bkv",
    "MLE": "nmethyl_peptide_6mvz",
    "B3K": "beta_peptide_3c3g",
    "BIL": "beta_peptide_3c3g",
    "SEP": "phosphopeptide_5ema",
    "PSU": "na_rna_psu_1bzt",
    "RU": "na_rna_psu_1bzt",
}
_NUCLEOTIDES = ("PSU", "RU")
# Below library size due to probability cutoff; HYP multiplies PRO's 2 states
# by 3 hydroxyl means and 3 buried +/-20 deg expansion offsets.
_EXPECTED_ROTAMERS = {"HYP": 2 * 3 * 3, "MLE": 4, "B3K": 26, "BIL": 3}


def _load_fixture(stem: str):
    from tmol_core.io import atom_array_from_file

    return atom_array_from_file(FIXTURE_DIR / f"{stem}.cif")


def _chi(residue_type):
    """(name, (a, b, c, d)) for each chi, in order."""
    return [
        (t.name, (str(t.a.atom), str(t.b.atom), str(t.c.atom), str(t.d.atom)))
        for t in residue_type.torsions
        if t.name.startswith("chi")
    ]


def _leaving_group(atom_array, connection_atom):
    """The OXT/H a free component carries where a chain would continue."""
    bonds, _ = atom_array.bonds.get_all_bonds()
    names = atom_array.atom_name
    index = {n: i for i, n in enumerate(names)}
    if connection_atom not in index:
        return set()
    for neighbour in (names[b] for b in bonds[index[connection_atom]] if b >= 0):
        if neighbour.startswith("O") and neighbour != "O":
            protons = {
                names[b]
                for b in bonds[index[neighbour]]
                if b >= 0 and names[b].startswith("H")
            }
            return {neighbour, *protons}
    return set()


def _prepared_component(code: str, param_db):
    """A CCD component prepared as it would sit mid-chain."""
    atom_array = info.residue(code)
    atom_array.res_name[:] = code
    dropped = set().union(*(_leaving_group(atom_array, c) for c in _NC))
    keep = ~numpy.isin(atom_array.atom_name, sorted(dropped))
    return _prepare_polymer_residue(
        atom_array[keep],
        _rebuild_canonical_ordering(param_db),
        param_db,
        connection_atoms=_NC,
    ).residue_type


def _repack_task(poses, *samplers, mask=None, budget=None):
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    for sampler in samplers:
        if mask is not None:
            task.add_conformer_sampler_by_block_mask(sampler, mask)
        else:
            task.add_conformer_sampler(sampler)
    if budget is not None:
        task.set_chi_sample_budget(*budget)
    return task


@pytest.mark.parametrize("code", sorted(_BORROWERS))
@pytest.mark.usefixtures("conformer_execution")
def test_a_borrowed_library_brings_its_chi_definitions(
    default_database, code: str
) -> None:
    """The reference decides which bonds are chi and how they are measured."""
    reference_name = _BORROWERS[code]
    residue_type = _prepared_component(code, default_database)
    assert residue_type.dunbrack_reference == reference_name

    chi = _chi(residue_type)
    reference_chi = _chi(
        next(r for r in default_database.chemical.residues if r.name == reference_name)
    )
    assert len(chi) >= len(reference_chi)
    borrowed = chi[: len(reference_chi)]
    assert [name for name, _ in chi] == [f"chi{i + 1}" for i in range(len(chi))]
    for (_, before), (_, after) in zip(borrowed, borrowed[1:]):
        assert after[:3] == before[1:], f"{code}: {before} does not lead to {after}"
    bonds = [frozenset(atoms[1:3]) for _, atoms in chi]
    assert len(set(bonds)) == len(bonds), f"{code}: a bond carries two chi"
    if code in _SAME_NAMES:
        assert [a[:3] for _, a in borrowed] == [a[:3] for _, a in reference_chi]


def test_a_modified_nucleotide_borrows_the_base_it_resembles(
    default_database, api
) -> None:
    """Its glycosidic chi is derived from its own chemistry, not from a name."""
    prepared, _ = api.ligand.prepare_ligands(
        _load_fixture("na_rna_psu_1bzt"), param_db=default_database
    )
    residue_type = next(r for r in prepared.chemical.residues if r.name == "PSU")
    assert residue_type.na_base_reference == "U"
    chi = _chi(residue_type)
    assert chi[0][1] == ("O4'", "C1'", "C5", "C4")
    assert len(chi) == 2 and chi[1][1][1:3] == ("C2'", "O2'")


def _load_pose(api, structure, device, **kwargs):
    return api.pose_stack_from_atom_array(
        structure,
        device=device,
        prepare_ligands=True,
        return_context=True,
        optimize_hydrogens=False,
        **kwargs,
    )


def _pose_with(code: str, backend):
    """A pose built from the fixture, and the block index of ``code``."""
    poses, context = _load_pose(
        backend.api(),
        _load_fixture(_STRUCTURES[code]),
        backend.device,
        ligand_seed=20250828,
    )
    block_types = poses.packed_block_types.active_block_types
    indices = backend.numpy(poses.block_type_ind)
    for pose, block in numpy.argwhere(indices >= 0):
        if block_types[indices[pose, block]].base_name == code:
            return poses, context.parameter_database, (int(pose), int(block))
    pytest.fail(f"{code} is not in the built pose")


def _task(poses, db, *, include_current, nucleic):
    runtime = get_runtime()
    samplers = [runtime.dunbrack_sampler(db, device=poses.device), FixedAAChiSampler()]
    if include_current:
        samplers.append(IncludeCurrentSampler())
    if nucleic:
        samplers.append(runtime.na_sampler(db, device=poses.device))
    return _repack_task(poses, *samplers)


def _rotamers(code, backend, *, include_current=False):
    poses, db, location = _pose_with(code, backend)
    task = _task(
        poses, db, include_current=include_current, nucleic=code in _NUCLEOTIDES
    )
    poses, rotamer_set = backend.api().pack.build_rotamers(
        poses, SetPackerTask.from_packer_task(task), db.chemical
    )
    return poses, location, rotamer_set


@pytest.mark.parametrize("code", sorted(_STRUCTURES))
def test_the_packer_builds_rotamers_for_a_noncanonical(code: str, backend) -> None:
    """End to end: a residue no library describes still reaches the packer."""
    _, (pose, block), rotamer_set = _rotamers(code, backend, include_current=True)
    assert rotamer_set is not None
    assert int(rotamer_set.n_rots_for_block[pose, block]) > 0


@pytest.mark.parametrize("code", sorted(_EXPECTED_ROTAMERS))
def test_a_borrowed_library_yields_its_own_number_of_rotamers(
    code: str, backend
) -> None:
    """Borrowing a library means sampling every rotamer that library defines."""
    _, (pose, block), rotamer_set = _rotamers(code, backend)
    assert int(rotamer_set.n_rots_for_block[pose, block]) == _EXPECTED_ROTAMERS[code]


def _signed_volume(coords, stereocenter, amine, forward, tip):
    """Handedness of the sidechain at the atom that carries it."""
    center = coords[stereocenter]
    return float(
        numpy.dot(
            numpy.cross(coords[amine] - center, coords[forward] - center),
            coords[tip] - center,
        )
    )


@pytest.mark.parametrize("code", sorted(_EXPECTED_ROTAMERS))
def test_a_built_rotamer_keeps_its_sidechain_on_the_same_side(
    code: str, backend
) -> None:
    """A rotamer built from a borrowed library must not be the mirror image."""
    poses, (pose, block), rotamer_set = _rotamers(code, backend)
    bt = poses.block_type(pose, block)
    chi1 = next(t for t in bt.torsions if t.name == "chi1")
    mainchain = list(bt.properties.polymer.mainchain_atoms)
    center = str(chi1.b.atom)
    i = mainchain.index(center)
    where = [
        bt.atom_to_idx[n]
        for n in (center, mainchain[i - 1], mainchain[i + 1], str(chi1.c.atom))
    ]
    start = int(poses.block_coord_offset[pose, block])
    expected = _signed_volume(
        backend.numpy(poses.coords[pose]), *(start + i for i in where)
    )
    offsets = rotamer_set.coord_offset_for_rot
    first = int(rotamer_set.rot_offset_for_block[pose, block])
    n_rots = int(rotamer_set.n_rots_for_block[pose, block])
    coords = backend.numpy(rotamer_set.coords)
    for rot in range(first, first + n_rots):
        at = int(offsets[rot])
        built = _signed_volume(coords, *(at + i for i in where))
        assert built * expected > 0, f"{code}: rotamer {rot - first} is mirrored"


def test_hyp_count_contains_two_library_states_and_nine_hydroxyl_angles(backend):
    poses, db, (pose, block) = _pose_with("HYP", backend)
    dun_sampler = get_runtime().dunbrack_sampler(db, device=poses.device)
    task = SetPackerTask.from_packer_task(_repack_task(poses, dun_sampler))
    _, gbt, _, chi = dun_sampler.sample_chi_for_poses(poses, task)
    selected = (task.cons_bt_pose[gbt] == pose) & (task.cons_bt_block[gbt] == block)
    angles = backend.numpy(chi[selected])
    assert angles.shape[0] == 18 and numpy.unique(angles[:, :3], axis=0).shape[0] == 2
    hydroxyl = sorted(float(a) % 360 for a in numpy.rad2deg(numpy.unique(angles[:, 3])))
    expected = sorted(
        (mean + offset) % 360 for mean in (60, 180, 300) for offset in (-20, 0, 20)
    )
    assert hydroxyl == pytest.approx(expected, abs=1e-3)


@pytest.mark.parametrize("stem", ["capped_peptide_ace_nme", "capped_peptide_ace_nh2"])
def test_pack_a_capped_structure(stem, api, backend, default_database):
    """Caps stay fixed as single-rotamer background while the peptide repacks."""
    pose, context = _load_pose(
        api,
        api.atom_array_from_file(FIXTURE_DIR / f"{stem}.cif"),
        backend.device,
        param_db=default_database,
    )
    db = context.parameter_database
    score = api.beta2016_score_function(device=pose.device, param_db=db)
    packed = api.pack_rotamers(
        pose, score, _task(pose, db, include_current=True, nucleic=False), seed=11
    )
    numpy.testing.assert_array_equal(
        backend.numpy(pose.block_type_ind), backend.numpy(packed.block_type_ind)
    )
    assert numpy.isfinite(backend.numpy(packed.coords)).all()


def _explicit_angles(samples):
    """Enumerate the Cartesian product independently of the sampler."""
    axes = []
    for sample in samples:
        offsets = [0, *(d for x in sample.expansions for d in (-x, x))]
        axes.append([a + d for a in sample.samples for d in offsets])
    return numpy.deg2rad(list(itertools.product(*axes))).astype(numpy.float32)


def _measure_chi(coords, block, name):
    atoms = [a[0] for a in block.torsion_to_uaids[name]]
    return get_runtime().coord_dihedrals(
        *(coords[:, i] for i in atoms), output_dtype=coords.dtype
    )


def _explicit_task(pose, db, mask, budget=None):
    sampler = get_runtime().dunbrack_sampler(db, device=pose.device)
    task = _repack_task(pose, sampler, mask=mask, budget=budget)
    return sampler, SetPackerTask.from_packer_task(task)


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_own_heavy_chi_rows_and_pose_masks(
    expanded, masked, ubq_pdb, default_database, backend
):
    pose, samples = own_chi_pose(ubq_pdb, backend.device, expanded, n_poses=2)
    mask = numpy.ones(pose.block_type_ind.shape, dtype=bool)
    mask[1] = not masked
    sampler, task = _explicit_task(pose, default_database, backend.array(mask))
    counts, ids, defining_atoms, chi = sampler.sample_chi_for_poses(pose, task)
    kinds = backend.numpy(task.cons_bt_block_type)
    targets = numpy.flatnonzero(
        numpy.isin(kinds, target_types(pose)) & backend.numpy(task.is_cons_bt_allowed)
    )
    assert len(targets) == 2
    expected = _explicit_angles(samples)
    for gbt in targets:
        active = not masked or int(task.cons_bt_pose[gbt]) == 0
        assert int(counts[gbt]) == (len(expected) if active else 0)
        rows = ids == int(gbt)
        if not active:
            assert not bool(rows.any())
            continue
        numpy.testing.assert_allclose(
            backend.numpy(chi[rows, : len(samples)]), expected, atol=1e-6
        )
        bt = pose.packed_block_types.active_block_types[kinds[gbt]]
        atoms = [bt.torsion_to_uaids[s.chi_dihedral][2][0] for s in samples]
        assert defining_atoms[rows, : len(samples)].tolist() == [atoms] * len(expected)


def test_own_chi_count_obeys_explicit_budget(ubq_pdb, default_database, api, backend):
    pose, samples = own_chi_pose(ubq_pdb, backend.device, expanded=True)
    mask = numpy.isin(backend.numpy(pose.block_type_ind), target_types(pose))
    budget = (len(_explicit_angles(samples)) - 1, 1)
    sampler, task = _explicit_task(pose, default_database, backend.array(mask), budget)
    counts, *_ = sampler.sample_chi_for_poses(pose, task)
    assert int(counts.max()) == 1
    _, rotamers = api.pack.build_rotamers(pose, task, default_database.chemical)
    targets = numpy.isin(
        backend.numpy(rotamers.block_type_ind_for_rot), target_types(pose)
    )
    assert targets.any()
    xp = backend.xp
    for rot in numpy.flatnonzero(targets):
        block = int(rotamers.block_ind_for_rot[rot])
        bt = pose.block_type(0, block)
        first = int(rotamers.coord_offset_for_rot[rot])
        original = int(pose.block_coord_offset[0, block])
        built = rotamers.coords[None, first : first + bt.n_atoms]
        source = pose.coords[:, original : original + bt.n_atoms]
        for sample in samples:
            diff = _measure_chi(built, bt, sample.chi_dihedral) - _measure_chi(
                source, bt, sample.chi_dihedral
            )
            delta = xp.atan2(xp.sin(diff), xp.cos(diff))
            backend.assert_close(delta, xp.zeros_like(delta), atol=2e-5)
    assert (
        sampler.chi_sample_limit if backend.framework == "torch" else sampler.limit
    ) == 1000


@pytest.mark.parametrize("gapped", [False, True])
@pytest.mark.parametrize("empty_libraries", [False, True])
def test_own_chi_builds_requested_coordinates(
    gapped, empty_libraries, ubq_pdb, default_database, backend, api
):
    db = default_database
    if empty_libraries:
        db = with_library(db, select_libraries(db.scoring.dun, "empty"))
    pose, samples = own_chi_pose(ubq_pdb, backend.device, gapped=gapped)
    task = _task(pose, db, include_current=False, nucleic=False)
    _, rotamers = api.pack.build_rotamers(
        pose, SetPackerTask.from_packer_task(task), db.chemical
    )
    ((p, block),) = numpy.argwhere(
        numpy.isin(backend.numpy(pose.block_type_ind), target_types(pose))
    )
    bt = pose.block_type(p, block)
    count = int(rotamers.n_rots_for_block[p, block])
    expected = _explicit_angles(samples)[:, 0]
    assert count == len(expected)
    first = int(rotamers.rot_offset_for_block[p, block])
    starts = rotamers.coord_offset_for_rot[first : first + count]
    coords = rotamers.coords[starts[:, None] + backend.xp.arange(bt.n_atoms)]
    assert bool(backend.xp.isfinite(coords).all())
    measured = backend.numpy(_measure_chi(coords, bt, samples[0].chi_dihedral))
    numpy.testing.assert_allclose(numpy.sin(measured - expected), 0.0, atol=2e-5)
    numpy.testing.assert_allclose(numpy.cos(measured - expected), 1.0, atol=2e-5)
    if gapped:
        start = int(pose.block_coord_offset[p, block])
        original = _measure_chi(pose.coords[p, None, start:], bt, "chi1")
        frozen = _measure_chi(coords, bt, "chi1")
        backend.assert_close(
            frozen, backend.xp.broadcast_to(original, frozen.shape), atol=2e-5
        )
