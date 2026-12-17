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
    prepare_pbt_atom_copy_plan,
)
from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy

FOREST_FIELDS = ("id", "doftype", "parent", "frame_x", "frame_y", "frame_z")


@pytest.fixture
def samplers(default_database, device):
    return (
        get_runtime().dunbrack_sampler(default_database, device=device),
        FixedAAChiSampler(),
    )


def rotamer_task(poses, samplers, *, repack=True, masks=None):
    task = PackerTask(poses, PackerPalette())
    if repack:
        task.restrict_to_repacking()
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


def test_annotate_restypes(fresh_default_restype_set, annotate):
    for rt in fresh_default_restype_set.residue_types:
        annotate(rt)
        for field in FOREST_FIELDS:
            column = getattr(rt.rotamer_kinforest, field)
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
    ubq_pdb, default_database, device, backend, samplers
):
    pose, _ = own_chi_pose(ubq_pdb, device, gapped=True)
    rt = next(
        bt for bt in pose.packed_block_types.active_block_types if bt.base_name == "XIL"
    )
    if backend.framework == "torch":
        from tmol.pack.rotamer._single_residue_kinforest import (
            _construct_single_residue_kinforest,
        )
        from tmol.pack.rotamer._mainchain_fingerprint import (
            _create_mainchain_fingerprint as create,
        )

        _construct_single_residue_kinforest(rt)
    else:
        from tmol_jax.pack.samplers import annotate_residue_kinematics

        annotate_residue_kinematics(rt)
        create = create_mainchain_fingerprint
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
        atoms, fingerprints, _ = create(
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
