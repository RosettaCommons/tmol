"""Rotamer geometry, model export and sampler ownership of copied atoms."""

import gc
from types import SimpleNamespace
import weakref

import attr
import numpy as np
import pytest

from tests.data import data_path
from tests.scientific.score.dunbrack import (
    own_chi_pose,
    sampler_ubiquitin,
    target_types,
)
from tmol_core.pack.conformer_layout import prepare_conformer_layout
from tmol_core.pack.fingerprint import (
    AtomFingerprint,
    MCFingerprint,
    annotate_residue_type_with_sampler_fingerprints,
    create_mainchain_fingerprint,
    create_non_sidechain_fingerprint,
    prepare_pbt_atom_copy_plan,
)
from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.pack.sidechain import sidechain_region
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy

FOREST_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")


@pytest.fixture
def samplers(default_database, device):
    return (
        get_runtime().dunbrack_sampler(default_database, device=device),
        FixedAAChiSampler(),
    )


def rotamer_task(poses, samplers, *, repack=True, masks=None, fixed=None):
    task = PackerTask(poses, PackerPalette())
    if repack:
        task.restrict_to_repacking()
    if fixed is not None:
        task.disable_packing_by_block_mask(fixed)
    if masks is None:
        masks = [None] * len(samplers)
    for sampler, mask in zip(samplers, masks, strict=True):
        if mask is None:
            task.add_conformer_sampler(sampler)
        else:
            task.add_conformer_sampler_by_block_mask(sampler, mask)
    return SetPackerTask.from_packer_task(task)


@pytest.fixture
def annotate(backend, default_database, samplers):
    def prepare(rt):
        if backend.framework == "torch":
            from tmol.pack.rotamer._build_rotamers import _annotate_restype

            _annotate_restype(rt, samplers, default_database.chemical)
        else:
            from tmol_jax.pack.samplers import annotate_residue_kinematics

            annotate_residue_kinematics(rt)
            annotate_residue_type_with_sampler_fingerprints(
                rt, samplers, default_database.chemical
            )

    return prepare


@pytest.fixture
def residue_ops(backend):
    """Call the frontend's residue annotation and fingerprint entry points."""
    if backend.framework == "torch":
        from tmol.pack.rotamer import _samplers as ops

        return SimpleNamespace(
            annotate=ops._construct_single_residue_kinforest,
            sidechain=ops._bfs_sidechain_atoms,
            mainchain=ops._create_mainchain_fingerprint,
            non_sidechain=ops._create_non_sidechain_fingerprint,
            merge=ops._find_unique_fingerprints,
        )
    from tmol_jax.pack.samplers import annotate_residue_kinematics

    return SimpleNamespace(
        annotate=annotate_residue_kinematics,
        sidechain=lambda rt, roots: sidechain_region(rt, roots)[1],
        mainchain=create_mainchain_fingerprint,
        non_sidechain=create_non_sidechain_fingerprint,
        merge=prepare_pbt_atom_copy_plan,
    )


def test_annotate_restypes(fresh_default_restype_set, annotate):
    _check_residue_forests(fresh_default_restype_set, annotate)


def test_annotate_residue_kinematics(fresh_default_restype_set, residue_ops):
    _check_residue_forests(fresh_default_restype_set, residue_ops.annotate)


def _check_residue_forests(fresh_default_restype_set, annotate):
    for rt in fresh_default_restype_set.residue_types:
        annotate(rt)
        assert hasattr(rt, "rotamer_kinforest")
        forest = rt.rotamer_kinforest
        for field in ("nodes", "scans", "gens", "n_scans_per_gen", "dofs_ideal"):
            assert isinstance(getattr(forest, field), np.ndarray)
        assert forest.dofs_ideal.shape == (rt.n_atoms, 9)
        for field in ("kinforest_idx", *FOREST_FIELDS):
            column = getattr(forest, field)
            assert isinstance(column, np.ndarray)
            assert column.shape == (rt.n_atoms,)


@pytest.fixture
def packed_types(
    api,
    backend,
    device,
    fresh_default_restype_set,
    default_database,
    annotate,
    samplers,
):
    def build(names, *, fixed_only=False):
        types = fresh_default_restype_set
        residues = [types.restype_map[name][0] for name in names]
        chemical = default_database.chemical
        pbt = api.PackedBlockTypes.from_restype_list(
            chemical, types, residues, device=device
        )
        if not fixed_only:
            for rt in residues:
                annotate(rt)
        if backend.framework == "torch":
            from tmol.pack.rotamer import _build_rotamers as builder

            if fixed_only:
                builder._annotate_everything(chemical, (FixedAAChiSampler(),), pbt)
            else:
                builder._annotate_packed_block_types(pbt)
        else:
            api.pack.prepare_rotamer_kinematics(pbt)
            api.pack.prepare_atom_copy_plan(
                pbt, (FixedAAChiSampler(),) if fixed_only else samplers
            )
        return pbt

    return build


def conformer_geometry(pbt, indices, offsets):
    from tmol_jax.pack.rotamers import ConformerGeometry

    layout = prepare_conformer_layout(
        pbt.rotamer_kinforest, pbt.max_n_atoms, to_numpy(pbt.n_atoms), indices, offsets
    )
    assert layout.forest.flags.c_contiguous
    return ConformerGeometry(layout, pbt.device)


@pytest.mark.parametrize("mixed", [False, True], ids=["leu", "leu-met"])
def test_construct_scans_for_rotamers(mixed, packed_types, backend):
    pbt = packed_types(["LEU", "MET"] if mixed else ["LEU"])
    indices = np.array([0, 1, 1] if mixed else [0, 0, 0], np.int32)
    forest = pbt.rotamer_kinforest
    if backend.framework == "torch":
        from tmol.pack.rotamer._build_rotamers import (
            _construct_scans_for_conformers,
            _exc_cumsum_from_inc_cumsum,
        )

        counts = pbt.n_atoms[backend.array(indices, np.int64)]
        offsets = _exc_cumsum_from_inc_cumsum(to_numpy(counts.cumsum(0)))
        nodes, scans, gens = _construct_scans_for_conformers(
            pbt, indices, counts, offsets
        )
    else:
        geometry = conformer_geometry(pbt, indices, None)
        nodes, scans, gens = map(to_numpy, geometry.plans[0])

    # Concatenate three independent residue scans generation by generation.
    # Only the first node in generation zero is the shared virtual root.
    expected_nodes, expected_scans = [], []
    for generation in range(3):
        atom_start = scan_start = 0
        for i in indices:
            (a, b), (end, stop) = forest.gens[i, generation : generation + 2]
            local = forest.nodes[i, a:end].copy()
            first_atom = 1 if generation == 0 else 0
            local[first_atom:] += atom_start
            expected_nodes.append(local)
            expected_scans.append(forest.scans[i, b:stop] + scan_start)
            atom_start += pbt.active_block_types[i].n_atoms
            scan_start += int(end - a)
    np.testing.assert_array_equal(np.concatenate(expected_nodes), nodes)
    np.testing.assert_array_equal(np.concatenate(expected_scans), scans)
    np.testing.assert_array_equal(forest.gens[0] + 2 * forest.gens[indices[1]], gens)


def check_forest(backend, pbt, indices, offsets, *, host_counts=False):
    indices = np.asarray(indices, dtype=np.int32)
    offsets = np.asarray(offsets, dtype=np.int64)
    residues = [pbt.active_block_types[i] for i in indices]
    if backend.framework == "torch":
        from tmol.pack.rotamer._build_rotamers import (
            _construct_kinforest_for_conformers,
        )

        counts = backend.array([rt.n_atoms for rt in residues], np.int32)
        forest = _construct_kinforest_for_conformers(
            pbt,
            indices,
            int(counts.sum()),
            counts.cpu() if host_counts else counts,
            offsets,
            backend.device,
        )
        fields = [getattr(forest, name) for name in FOREST_FIELDS]
        assert all(field.is_contiguous() for field in fields)
    else:
        fields = conformer_geometry(pbt, indices, offsets).forest.T

    # Coordinate IDs follow the requested spacing. The tree itself is compact
    # and each residue's root points back to the common virtual root.
    for name, result in zip(FOREST_FIELDS, fields, strict=True):
        expected = [np.array([-1 if name == "id" else 0], dtype=np.int32)]
        start = 1
        for rt, offset in zip(residues, offsets):
            values = getattr(rt.rotamer_kinforest, name).copy()
            if name == "id":
                values += offset
            elif name != "doftype":
                values += start
                if name == "parent":
                    values[0] = 0
            expected.append(values)
            start += rt.n_atoms
        assert result.device == backend.device
        np.testing.assert_array_equal(
            np.concatenate(expected), to_numpy(result), strict=True
        )


@pytest.mark.parametrize("padded", [False, True], ids=["compact", "padded"])
def test_construct_kinforest_for_rotamers(backend, packed_types, padded):
    pbt = packed_types(["LEU", "MET"])
    leu = pbt.active_block_types[0]
    check_forest(backend, pbt, [0], [0 if padded else 1])
    stride = pbt.max_n_atoms if padded else leu.n_atoms
    assert leu.n_atoms == pbt.max_n_atoms
    check_forest(backend, pbt, [0, 0], [0, stride], host_counts=True)


@pytest.mark.parametrize("indices", [[], [2, 1, 0, 1, 2]])
@pytest.mark.parametrize("terminal_offset", [False, True])
def test_conformer_kinforest_ragged_layout(
    backend, packed_types, indices, terminal_offset
):
    pbt = packed_types(["TRP", "GLY", "LEU"], fixed_only=True)
    # A trailing end offset in a prefix-sum layout must be ignored.
    offsets = np.arange(len(indices) + int(terminal_offset)) * (pbt.max_n_atoms + 7)
    check_forest(backend, pbt, indices, offsets)


def test_build_rotamers_smoke(
    api, backend, ubiquitin, device, default_database, samplers
):
    poses = api.PoseStackBuilder.from_poses(
        [ubiquitin(11), ubiquitin(10)], device=device
    )
    task = rotamer_task(poses, samplers, repack=False)
    poses, first = api.pack.build_rotamers(poses, task, default_database.chemical)
    _, cached = api.pack.build_rotamers(poses, task, default_database.chemical)
    backend.assert_close(cached.coords, first.coords, atol=1e-5, rtol=1.3e-6)
    backend.assert_close(cached.block_type_ind_for_rot, first.block_type_ind_for_rot)


@pytest.fixture
def repacked_ubiquitin(api, ubiquitin, samplers, default_database):
    poses = ubiquitin(75)
    return api.pack.build_rotamers(
        poses, rotamer_task(poses, samplers), default_database.chemical
    )


def test_write_rotamers_pdb(repacked_ubiquitin):
    poses, rotamers = repacked_ubiquitin
    pbt = poses.packed_block_types
    models = rotamers.to_atom_array(pbt).get_annotation("model")
    assert len(np.unique(models)) == rotamers.n_rotamers_total
    expected = to_numpy(pbt.n_atoms)[to_numpy(rotamers.block_type_ind_for_rot)]
    np.testing.assert_array_equal(np.bincount(models), expected)


def test_build_some_rotamers(repacked_ubiquitin):
    poses, rotamers = repacked_ubiquitin
    atoms = rotamers.to_atom_array(poses.packed_block_types)
    reference = data_path("gold_repack_1ubq_rotamers.pdb").read_text()
    gold_coords = np.array(
        [
            (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            for line in reference.splitlines()
            if line.startswith("ATOM")
        ]
    )
    assert gold_coords.shape == atoms.coord.shape
    np.testing.assert_allclose(atoms.coord, gold_coords, atol=1e-3)


def test_build_lots_of_rotamers(api, ubiquitin, device, default_database, samplers):
    poses = api.PoseStackBuilder.from_poses([ubiquitin(76)] * 2, device=device)
    poses, rotamers = api.pack.build_rotamers(
        poses, rotamer_task(poses, samplers), default_database.chemical
    )
    np.testing.assert_array_less(
        to_numpy(rotamers.block_type_ind_for_rot),
        len(poses.packed_block_types.active_block_types),
    )
    coords = to_numpy(rotamers.coords)
    assert len(coords) > 0 and len(coords) % 2 == 0
    first, second = np.split(coords, 2)
    np.testing.assert_almost_equal(first, second, decimal=4)


@pytest.mark.parametrize("fix_blocks", [False, True], ids=["all", "fixed"])
def test_batched_repacking(
    api, backend, ubiquitin, device, default_database, samplers, fix_blocks
):
    """Fixed blocks contribute their original residue and every input atom."""
    poses = api.PoseStackBuilder.from_poses([ubiquitin(76)] * 6, device=device)
    fixed = np.zeros(poses.block_type_ind.shape, dtype=bool)
    if fix_blocks:
        fixed[0, :4] = fixed[0, 7:13] = fixed[0, 15:19] = fixed[0, 20:28] = True
        fixed[1, [18, 31, 52]] = True
    task = rotamer_task(
        poses, samplers, fixed=backend.array(fixed) if fix_blocks else None
    )
    poses, rotamers = api.pack.build_rotamers(poses, task, default_database.chemical)
    assert rotamers.n_rots_for_pose.shape == (6,)
    assert np.all(to_numpy(rotamers.n_rots_for_pose) > 0)

    if fix_blocks:
        p, block = np.nonzero(fixed)
        np.testing.assert_array_equal(to_numpy(rotamers.n_rots_for_block)[fixed], 1)
        rot = to_numpy(rotamers.rot_offset_for_block)[fixed]
        np.testing.assert_array_equal(to_numpy(rotamers.pose_for_rot)[rot], p)
        np.testing.assert_array_equal(to_numpy(rotamers.block_ind_for_rot)[rot], block)
        kinds = to_numpy(rotamers.block_type_ind_for_rot)[rot]
        np.testing.assert_array_equal(kinds, to_numpy(poses.block_type_ind)[fixed])
        counts = to_numpy(poses.packed_block_types.n_atoms)[kinds]
        starts = to_numpy(poses.block_coord_offset64)[fixed]
        offsets = to_numpy(rotamers.coord_offset_for_rot)[rot]
        for i, start, offset, count in zip(p, starts, offsets, counts, strict=True):
            backend.assert_close(
                poses.coords[i, start : start + count],
                rotamers.coords[offset : offset + count],
                atol=1e-3,
                rtol=1e-5,
            )


def test_hbond_rotamer_scores_match_block_pairs(
    api, backend, device, ubq_pdb, default_database, samplers
):
    """Compare sparse hydrogen bonds with block scores after rotamer substitution."""
    breaks = np.zeros((1, 13, 2), dtype=bool)
    breaks[0, 0, 0] = breaks[0, -1, 1] = True
    part = api.pose_stack_from_file(
        ubq_pdb,
        device=device,
        residue_start=1,
        residue_end=14,
        res_not_connected=backend.array(breaks),
        optimize_hydrogens=False,
        missing_density_distance_threshold=0.0,
    )
    pose = api.PoseStackBuilder.from_poses([part] * 2, device=device)
    pose, rotamers = api.pack.build_rotamers(
        pose, rotamer_task(pose, samplers), default_database.chemical
    )
    types = to_numpy(rotamers.block_type_ind_for_rot)
    np.testing.assert_array_less(types, len(pose.packed_block_types.active_block_types))
    values, (owners, left, right) = backend.single_channel_rotamer_scores(
        "hbond", default_database, pose, rotamers
    )
    score = backend.term_renderer("hbond", default_database, pose, block_pairs=True)()
    coords = to_numpy(pose.coords).copy()
    rot_coords = to_numpy(rotamers.coords)
    poses = to_numpy(rotamers.pose_for_rot)
    blocks = to_numpy(rotamers.block_ind_for_rot)
    starts = to_numpy(pose.block_coord_offset)
    offsets = to_numpy(rotamers.coord_offset_for_rot)
    counts = to_numpy(pose.packed_block_types.n_atoms)[to_numpy(pose.block_type_ind)]

    # Several of the original choices are alternatives at the same position.
    # Check each in turn, then verify both a self energy and a nonzero pair.
    for rot in (16, 35, 56, 63, 67, 84, 41, 88, 434):
        p, b = poses[rot], blocks[rot]
        start, offset, count = starts[p, b], offsets[rot], counts[p, b]
        coords[p, start : start + count] = rot_coords[offset : offset + count]
        x = backend.array(coords)
        if backend.framework == "torch":
            x.requires_grad_()
        scores = to_numpy(score(x))[0]
        diagonal = (left == rot) & (right == rot)
        assert np.all(owners[diagonal] == p)
        np.testing.assert_allclose(values[diagonal].sum(), scores[p, b, b])

    for i, j in ((41, 41), (88, 434)):
        pair = (left == i) & (right == j)
        assert poses[i] == poses[j]
        assert np.all(owners[pair] == poses[i])
        energy = values[pair].sum()
        assert energy != 0
        np.testing.assert_allclose(energy, scores[poses[i], blocks[i], blocks[j]])


@pytest.fixture(params=[False, True])
def ownership(request, backend, api, ubq_pdb, default_database, device):
    """Compare each sampler on fresh chemistry before sharing the same pose."""
    resolver = backend.dunbrack_tables(default_database)
    mapping = resolver.all_table_indices.copy()
    if backend.framework == "torch":
        mapping.loc["XIL"] = mapping.loc["ILE"]
    else:
        mapping["XIL"] = mapping["ILE"]
    pair = (
        api.pack.DunbrackChiSampler(attr.evolve(resolver, all_table_indices=mapping)),
        api.pack.DunbrackChiSampler(resolver),
    )
    if request.param:
        pair = pair[::-1]

    def build(pose, selected, masks=None):
        if masks is not None:
            masks = [*masks, None]  # The fixed sampler applies to both poses.
        task = rotamer_task(pose, (*selected, FixedAAChiSampler()), masks=masks)
        _, rotamers = api.pack.build_rotamers(pose, task, default_database.chemical)
        results = []
        types = to_numpy(pose.block_type_ind)
        for p, block in np.argwhere(np.isin(types, target_types(pose))):
            bt = pose.packed_block_types.active_block_types[types[p, block]]
            first = int(rotamers.rot_offset_for_block[p, block])
            n = int(rotamers.n_rots_for_block[p, block])
            starts = rotamers.coord_offset_for_rot[first : first + n]
            atoms = backend.xp.arange(bt.n_atoms)
            results.append(rotamers.coords[starts[:, None] + atoms])
        return results

    expected = []
    for sampler in pair:
        fresh, _ = own_chi_pose(ubq_pdb, device, gapped=True)
        expected.append(build(fresh, [sampler])[0])
    assert all(len(coords) > 0 for coords in expected)
    return pair, build, expected


def test_sampler_switch_preserves_fresh_copy_geometry(
    ownership, ubq_pdb, device, backend
):
    pair, build, expected = ownership
    shared, _ = own_chi_pose(ubq_pdb, device, gapped=True)
    for index in (0, 1, 0, 1):
        actual = build(shared, [pair[index]])[0]
        backend.assert_close(actual, expected[index], rtol=0, atol=2e-5)


def test_same_sampler_class_can_have_different_ownership_in_one_task(
    ownership, ubq_pdb, device, backend
):
    pair, build, expected = ownership
    shared, _ = own_chi_pose(ubq_pdb, device, gapped=True, n_poses=2)
    first = np.zeros(shared.block_type_ind.shape, dtype=bool)
    first[0] = True
    actual = build(shared, pair, [backend.array(first), backend.array(~first)])
    for got, want in zip(actual, expected, strict=True):
        backend.assert_close(got, want, rtol=0, atol=2e-5)


def test_copy_source_is_union_of_nonnested_regions(device, backend):
    if backend.framework == "torch":
        from tmol.pack.rotamer._mainchain_fingerprint import (
            _find_unique_fingerprints as pack,
        )
    else:
        pack = prepare_pbt_atom_copy_plan

    tokens = [AtomFingerprint(0, i, 0, 6) for i in range(3)]

    def fingerprint(atoms):
        selected = tuple(tokens[i] for i in atoms)
        return MCFingerprint(
            np.array(atoms, dtype=np.int32),
            selected,
            selected,
            {tokens[i]: i for i in atoms},
        )

    rt = SimpleNamespace(
        mc_fingerprints={"left": fingerprint([0, 1]), "right": fingerprint([0, 2])},
        _mc_sampler_labels={"left": ("left", 0), "right": ("right", 1)},
    )
    pbt = SimpleNamespace(active_block_types=[rt], n_types=1, device=device)
    packed = pack(pbt)
    assert packed.source_atom_mapping.tolist() == [[0, 1, 2]]
    assert packed.atom_mapping[packed.sampler_mapping["left"], 0, 0].tolist() == [
        0,
        1,
        -1,
    ]
    assert packed.atom_mapping[packed.sampler_mapping["right"], 0, 0].tolist() == [
        0,
        -1,
        2,
    ]
    assert pack(pbt) is packed


def test_new_equivalent_instances_reuse_tensors_without_retaining_old_samplers(
    ubq_pdb, default_database, device, backend, api
):
    pose, _ = own_chi_pose(ubq_pdb, device, gapped=True)
    pbt = pose.packed_block_types

    def annotate(current):
        if backend.framework == "torch":
            from tmol.pack.rotamer._build_rotamers import _annotate_everything

            _annotate_everything(default_database.chemical, current, pbt)
        else:
            api.pack.prepare_atom_copy_plan(pbt, current)

    def pointer(array):
        return (
            array.data_ptr()
            if backend.framework == "torch"
            else array.unsafe_buffer_pointer()
        )

    references = []
    pointers = None
    for _ in range(12):
        current = (
            get_runtime().dunbrack_sampler(default_database, device=device),
            FixedAAChiSampler(),
        )
        references.extend(weakref.ref(s) for s in current)
        annotate(current)
        packed = pbt.mc_fingerprints
        observed = tuple(
            pointer(getattr(packed, name))
            for name in ("atom_mapping", "source_atom_mapping", "source_fingerprint")
        )
        if pointers is not None:
            assert observed == pointers
        pointers = observed
        for rt in pbt.active_block_types:
            assert len(rt.mc_fingerprints) <= len(current)
        assert all(id(s) in packed.sampler_mapping for s in current)
        annotate(current)
        assert pbt.mc_fingerprints is packed
    del current
    gc.collect()
    assert all(ref() is None for ref in references)


def test_fingerprint_chemical_identity_and_source_expiry(
    ubq_pdb, default_database, device, residue_ops, samplers
):
    pose, _ = own_chi_pose(ubq_pdb, device, gapped=True)
    rt = next(
        bt for bt in pose.packed_block_types.active_block_types if bt.base_name == "XIL"
    )
    residue_ops.annotate(rt)
    sampler = samplers[0]
    chemical = default_database.chemical
    alpha_type = rt.atoms[rt.atom_to_idx["CA"]].atom_type
    changed = attr.evolve(
        chemical,
        atom_types=tuple(
            attr.evolve(at, element="N") if at.name == alpha_type else at
            for at in chemical.atom_types
        ),
    )
    observed = []
    objects = []
    for database in (chemical, changed, chemical):
        annotate_residue_type_with_sampler_fingerprints(rt, (sampler,), database)
        cached = rt.mc_fingerprints[sampler.sampler_name()]
        atoms, fingerprints, _ = residue_ops.mainchain(
            rt, sampler.first_sc_atoms_for_residue_type(rt), database
        )
        np.testing.assert_array_equal(cached.mc_ats, atoms)
        assert cached.fingerprint == tuple(sorted(fingerprints))
        observed.append(cached.fingerprint)
        objects.append(cached)
    assert objects[0] is objects[2]
    assert objects[0] is not objects[1]
    assert observed[0] != observed[1]
    assert observed[0] == observed[2]
    private = attr.evolve(chemical)
    reference = weakref.ref(private)
    annotate_residue_type_with_sampler_fingerprints(rt, (sampler,), private)
    del private
    gc.collect()
    assert reference() is None


def test_sampler_without_any_buildable_types_needs_no_copy_plan(
    ubq_pdb, default_database, backend, api, device
):
    pose = sampler_ubiquitin(ubq_pdb, device)
    resolver = backend.dunbrack_tables(default_database)
    indices = resolver.all_table_indices
    empty = indices.iloc[:0].copy() if backend.framework == "torch" else {}
    sampler = api.pack.DunbrackChiSampler(
        attr.evolve(resolver, all_table_indices=empty)
    )
    assert not any(
        sampler.defines_rotamers_for_residue_type(bt)
        for bt in pose.packed_block_types.active_block_types
    )
    _, rotamers = api.pack.build_rotamers(
        pose, rotamer_task(pose, [sampler]), default_database.chemical
    )
    assert np.isfinite(to_numpy(rotamers.coords)).all()
    assert (to_numpy(rotamers.n_rots_for_block) == 1).all()


CANONICAL = (
    "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN ARG SER THR VAL TRP TYR"
).split()


@pytest.fixture
def leucine(fresh_default_restype_set, residue_ops):
    rt = fresh_default_restype_set.restype_map["LEU"][0]
    residue_ops.annotate(rt)
    return rt


def test_identify_sidechain_atoms_from_roots(leucine, residue_ops):
    def atoms(*roots):
        return residue_ops.sidechain(leucine, [leucine.atom_to_idx[r] for r in roots])

    selected = atoms("CB")
    for roots in (("CB", "CG", "CB"), ("CG", "CB", "CD1")):
        np.testing.assert_array_equal(atoms(*roots), selected)
    names = np.array([at.name for at in leucine.atoms])
    assert set(names[selected != 0]) == set(
        "CB HB2 HB3 CG HG CD1 HD11 HD12 HD13 CD2 HD21 HD22 HD23".split()
    )


def _assert_leucine_fingerprints(leu_rt, non_sc_ats, fingerprints):
    non_sc_ats_gold = np.array(
        sorted([leu_rt.atom_to_idx[at] for at in ("N", "CA", "C", "HA", "H", "O")]),
        dtype=np.int32,
    )

    np.testing.assert_equal(non_sc_ats_gold, non_sc_ats)

    fingerprints_gold = (
        AtomFingerprint(0, 0, 0, 7),  # N
        AtomFingerprint(1, 0, 0, 6),  # CA
        AtomFingerprint(2, 0, 0, 6),  # C
        AtomFingerprint(2, 1, 0, 8),  # O
        AtomFingerprint(0, 1, 0, 1),  # H
        AtomFingerprint(1, 1, 1, 1),  # HA
    )
    assert fingerprints == fingerprints_gold


def test_single_atom_plp_backbone_preserves_chirality(
    monkeypatch, api, default_database, residue_ops, conformer_execution
):
    """A single-atom mainchain's two hydrogens have mirror-image fingerprints.

    5T4J's linked PLP copy, built explicitly as a terminating cap through C4A,
    gives the CH2 mainchain the packer fingerprints.
    """
    from tests.core.io.atomworks import hydrogens_on
    from tmol_core.ligand._preparation import _prepare_polymer_residue
    from tmol_core.ligand._polymer_profile import _cap_polymer_profile
    from tmol_core.ligand._registry import (
        _inject_ligand_preparations,
        _rebuild_canonical_ordering,
    )

    array = api.atom_array_from_file(
        data_path("atomworks_regressions", "plp_cap_5t4j.cif.zst")
    )
    source = array[array.res_name == "PLP"]
    assert "O4A" not in set(source.atom_name)
    database = default_database
    prep = _prepare_polymer_residue(
        source,
        _rebuild_canonical_ordering(database),
        database,
        connection_atoms={"C4A"},
        profile=_cap_polymer_profile(source, "C4A", database.chemical),
        conformer_execution=conformer_execution,
        seed=20260909,
    )
    chemical = _inject_ligand_preparations(database, [prep]).chemical
    plp = next(
        rt
        for rt in api.chemical.ResidueTypeSet.from_database(chemical).residue_types
        if rt.name == "PLP"
    )
    assert plp.properties.polymer.mainchain_atoms == ("C4A",)
    residue_ops.annotate(plp)
    original = residue_ops.mainchain(plp, (), chemical)[1]
    assert len(set(original)) == plp.n_atoms
    mainchain_hydrogens = hydrogens_on(plp, "C4A")
    assert len(mainchain_hydrogens) == 2
    assert {
        original[plp.atom_to_idx[name]].chirality for name in mainchain_hydrogens
    } == {1, 2}
    with monkeypatch.context() as patch:
        patch.setattr(plp, "ideal_coords", plp.ideal_coords * [-1, 1, 1])
        mirrored = residue_ops.mainchain(plp, (), chemical)[1]
    for first, reflected in zip(original, mirrored):
        expected = 3 - first.chirality if first.chirality in (1, 2) else first.chirality
        assert reflected.chirality == expected


def test_create_non_sidechain_fingerprint(leucine, residue_ops, default_database):
    sc_atoms = residue_ops.sidechain(leucine, [leucine.atom_to_idx["CB"]])
    ids = leucine.rotamer_kinforest.id
    parents = leucine.rotamer_kinforest.parent.copy()
    parents[parents < 0] = 0
    parents[ids] = ids[parents]
    atoms, fingerprints, _ = residue_ops.non_sidechain(
        leucine, parents, sc_atoms, default_database.chemical
    )
    _assert_leucine_fingerprints(leucine, atoms, fingerprints)


def test_create_non_sc_fingerprint_smoke(
    fresh_default_restype_set, residue_ops, default_database
):
    for aa in CANONICAL:
        rt = fresh_default_restype_set.restype_map[aa][0]
        residue_ops.annotate(rt)
        root = "HA3" if rt.name == "GLY" else "CB"
        residue_ops.mainchain(rt, (root,), default_database.chemical)


def test_annotate_rt_w_mainchain_fingerprint(leucine, samplers, default_database):
    dun_sampler = samplers[0]
    annotate_residue_type_with_sampler_fingerprints(
        leucine, [dun_sampler], default_database.chemical
    )
    assert hasattr(leucine, "mc_fingerprints")
    assert dun_sampler.sampler_name() in leucine.mc_fingerprints
    mc_fingerprint = leucine.mc_fingerprints[dun_sampler.sampler_name()]
    _assert_leucine_fingerprints(
        leucine, mc_fingerprint.mc_ats, mc_fingerprint.mc_at_fingerprints
    )
    fingerprint_gold = (
        AtomFingerprint(0, 0, 0, 7),  # N
        AtomFingerprint(0, 1, 0, 1),  # H
        AtomFingerprint(1, 0, 0, 6),  # CA
        AtomFingerprint(1, 1, 1, 1),  # HA
        AtomFingerprint(2, 0, 0, 6),  # C
        AtomFingerprint(2, 1, 0, 8),  # O
    )

    assert mc_fingerprint.fingerprint == fingerprint_gold


def test_merge_fingerprints(
    api, device, default_database, fresh_default_restype_set, samplers, residue_ops
):
    rts = fresh_default_restype_set
    names = CANONICAL.copy()
    names.insert(names.index("HIS") + 1, "HIS_D")
    residues = [next(rt for rt in rts.residue_types if rt.name == aa) for aa in names]
    for rt in residues:
        residue_ops.annotate(rt)
        annotate_residue_type_with_sampler_fingerprints(
            rt, samplers, default_database.chemical
        )
    pbt = api.PackedBlockTypes.from_restype_list(
        default_database.chemical, rts, residues, device=device
    )
    residue_ops.merge(pbt)
    assert hasattr(pbt, "mc_fingerprints")
    packed = pbt.mc_fingerprints
    residue_ops.merge(pbt)
    assert pbt.mc_fingerprints is packed
    dun, fixed = samplers
    assert all(s.sampler_name() in packed.sampler_mapping for s in samplers)
    assert packed.atom_mapping.shape == (2, 3, 21, 6)
    mapping = to_numpy(packed.atom_mapping)
    source = to_numpy(packed.source_atom_mapping)
    fingerprints = to_numpy(packed.source_fingerprint)
    # Glycine rebuilds both alpha hydrogens. Proline has no backbone H.
    atoms = {
        "PRO": ["N", "CA", "HA", "C", "O"],
        "GLY": ["N", "H", "CA", "C", "O"],
    }
    for i, original in enumerate(residues):
        expected = atoms.get(original.name, ["N", "H", "CA", "HA", "C", "O"])
        for j, target in enumerate(residues):
            sampler = fixed if fixed.defines_rotamers_for_residue_type(target) else dun
            index = packed.sampler_mapping[sampler.sampler_name()]
            dest = mapping[index, fingerprints[i], j]
            for k, (a, b) in enumerate(zip(source[i], dest, strict=True)):
                if a < 0:
                    assert a == b == -1
                elif b < 0:
                    assert b == -1 and expected[k] not in target.atom_to_idx
                else:
                    assert original.atoms[a].name == target.atoms[b].name == expected[k]


@pytest.mark.parametrize(
    "fixture",
    [
        "two_atom_residue_1gj2",  # O (O, HO) on a DNA phosphate: no grandchild
        "glycine_ca_conjugate_5wrh",  # GLY:conj_CA has HA2 but no HA3
        "unresolved_frozen_chi_6sm6",  # 4HH frozen chi beyond CM are unresolved
    ],
)
def test_sweep_entry_builds_with_opth(fixture, api, device):
    """A trimmed sweep entry builds and runs opt-H to finite coordinates."""
    structure = api.atom_array_from_file(
        data_path("sweep_regressions", f"{fixture}.cif.zst")
    )
    pose_stack = api.pose_stack_from_atom_array(
        structure, device=device, prepare_ligands=True, optimize_hydrogens=True
    )
    assert np.isfinite(to_numpy(pose_stack.coords)).all()
