import ctypes
from types import SimpleNamespace

import numpy as np
import pytest

from tests.scientific.pose import pdb_fragment
from tests.scientific.score import pdb_pose, single_term
from tests.scientific.score.constraints import constrained_pose
from tmol_core.pack.streaming import (
    PACKER_TASK_POSE_TENSORS,
    interaction_graph_chunk_size,
    packing_chunks,
    packing_pose_chunk_size,
)
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.runtime import get_runtime, to_numpy
from . import (
    check_bump_filtered_pack,
    get_packer_sfxn,
    residue_types,
    setup_pose_stack_and_task,
)

# An AIB position offers all 21 canonical choices plus AIB itself.
PADDED = 22


@pytest.fixture
def poses(api, ubiquitin, device):
    return api.PoseStackBuilder.from_poses([ubiquitin(5), ubiquitin(7)], device=device)


def _mask(task, pose, block):
    mask = np.zeros(task.is_real_block.shape, dtype=bool)
    mask[pose, block] = True
    return get_runtime().from_numpy(mask, device=task.device)


@pytest.mark.jax_only
def test_host_topology_edit_requires_new_task_and_rotamers(api, device):
    from tmol_core.pack.samplers import IncludeCurrentSampler

    pose = api.extended_pose_stack_from_sequences("LAA", device=device)
    types = np.array(pose.block_type_ind)
    source = pose.replace(block_type_ind=types)
    task = PackerTask(source)
    task.restrict_to_repacking()
    task.add_conformer_sampler(IncludeCurrentSampler())
    fixed = SetPackerTask.from_packer_task(task)
    _, rotamers = api.pack.build_rotamers(source, fixed)
    other = api.extended_pose_stack_from_sequences("IAA", device=device)
    types[...] = other.block_type_ind

    for candidate in (fixed, task):
        with pytest.raises(ValueError, match="different pose layout"):
            api.pack.build_rotamers(source, candidate)
        candidate._validate_pose(pose)
    score = api.ScoreFunction(device=device)
    score.set_weight(api.ScoreType.fa_elec, 1.0)
    with pytest.raises(ValueError, match="different pose topology"):
        score.render_rotamer_scoring_module(source, rotamers)
    score.render_rotamer_scoring_module(pose, rotamers)


def test_terminal_palette_keeps_glycine_and_proline_design_choices(pbt, backend):
    """Terminal chemistry agrees despite Gly/Pro's different backbone H counts."""
    names = [bt.name for bt in pbt.active_block_types]
    palette = PackerPalette()
    for suffix in ("", ":nterm", ":cterm"):
        expected = {f"{base}{suffix}" for base in ("ALA", "GLY", "PRO")}
        for original in expected:
            counts, choices, _ = palette.block_types_from_original(
                pbt,
                backend.array([[names.index(original)]]),
            )
            offered = {names[i] for i in choices[0, 0, : counts[0, 0]].tolist()}
            assert expected <= offered


@pytest.mark.parametrize("noncanonical_design", [False, True])
def test_noncanonical_palette_offers_aib_and_d_amino_acids(
    pbt, backend, noncanonical_design
):
    """Only noncanonical design offers AIB and crosses L <-> D, in both directions."""
    names = [bt.name for bt in pbt.active_block_types]
    palette = PackerPalette(noncanonical_design=noncanonical_design)
    for original, others in (("ALA", {"AIB", "DALA"}), ("DALA", {"AIB", "ALA"})):
        counts, choices, _ = palette.block_types_from_original(
            pbt, backend.array([[names.index(original)]])
        )
        offered = {names[i] for i in choices[0, 0, : counts[0, 0]].tolist()}
        assert (others <= offered) == noncanonical_design


@pytest.mark.parametrize("name", ["ARG", "GLY"])
def test_packer_palette_design_to_canonical_aas(pbt, backend, name):
    index = next(i for i, rt in enumerate(pbt.active_block_types) if rt.name == name)
    n_allowed, allowed_bts, allowed_is_orig = PackerPalette().block_types_from_original(
        pbt, backend.array([[index]])
    )
    assert n_allowed[0, 0] == 21
    assert allowed_bts.shape == (1, 1, PADDED)
    assert allowed_is_orig.shape == (1, 1, PADDED)


def test_packer_task_smoke(poses):
    assert PackerTask(poses, PackerPalette())


def test_residue_level_task_his_restrict_to_repacking_backward_compat(
    ubiquitin, backend
):
    palette = PackerPalette()
    pose_stack = ubiquitin()
    pbt = pose_stack.packed_block_types
    i, his_res = next(
        (i, res)
        for (i, res) in enumerate(pbt.active_block_types)
        if res.name in ["HIS", "HIS_D"]
    )
    assert his_res
    his = tuple(np.argwhere(to_numpy(pose_stack.block_type_ind) == i)[0])
    task = PackerTask(pose_stack, palette)
    considered = to_numpy(task.per_block_considered_block_types)[his] != -1
    assert considered.sum() == 21
    assert (
        to_numpy(task.per_block_is_block_type_allowed)[his] & considered
    ).sum() == 21
    task.restrict_to_repacking()
    assert to_numpy(task.per_block_is_block_type_allowed)[his].sum() == 2

    original = backend.array([[i]])
    n_allowed, _, _ = palette.block_types_from_original(pbt, original)
    masks = palette.create_restrict_to_repacking_mask(pbt, original)
    assert n_allowed[0, 0] == 21
    assert to_numpy(masks)[0, 0].sum() == 2


def test_packer_task_masked_restrictions(api, ubiquitin, device):
    poses = api.PoseStackBuilder.from_poses([ubiquitin(5), ubiquitin(5)], device=device)
    task = PackerTask(poses, PackerPalette())
    initial = to_numpy(task.per_block_is_block_type_allowed).copy()
    task.restrict_to_repacking(_mask(task, 0, 0))

    repack = to_numpy(task.per_block_is_block_type_allowed).copy()
    np.testing.assert_array_equal(
        repack[0, 0], initial[0, 0] & to_numpy(task.restrict_to_repacking_masks)[0, 0]
    )
    np.testing.assert_array_equal(repack[1], initial[1])
    task.restrict_absent_name3s({"ALA"}, _mask(task, 1, 1))
    allowed = to_numpy(task.per_block_is_block_type_allowed)
    np.testing.assert_array_equal(allowed[0], repack[0])
    choices = to_numpy(task.per_block_considered_block_types)[1, 1, allowed[1, 1]]
    assert {task.pbt.active_block_types[i].name3 for i in choices} == {"ALA"}
    assert np.all(allowed <= repack)


def _assert_task_layout(task, palette, device):
    samplers = task.conformer_samplers
    assert len(samplers) == len(palette.default_conformer_samplers())
    for sampler in samplers:
        assert samplers[task.conformer_sampler_index[id(sampler)]] is sampler
    for field, shape in (
        (task.per_block_n_considered_block_types, (2, 7)),
        (task.per_block_considered_block_types, (2, 7, PADDED)),
        (task.per_block_is_block_type_allowed, (2, 7, PADDED)),
        (task.per_block_orig_block_type, (2, 7)),
        (task.restrict_to_repacking_masks, (2, 7, PADDED)),
        (task.per_block_conformer_sampler_allowed, (2, 7, len(samplers))),
        (task.per_block_chi_expansion, (2, 7, PADDED, 4)),
    ):
        assert field.shape == shape
        assert field.device == device


def test_packer_task_ctor(poses, device):
    palette = PackerPalette()
    _assert_task_layout(PackerTask(poses, palette), palette, device)


def test_set_packer_task_ctor(poses, device):
    palette = PackerPalette()
    task = PackerTask(poses, palette)
    task.restrict_to_repacking()
    set_task = SetPackerTask.from_packer_task(task)
    _assert_task_layout(set_task, palette, device)

    assert set_task.cons_bt_pose.shape == (12 * 21,)
    assert set_task.cons_bt_block.shape == (12 * 21,)
    assert set_task.cons_bt_which_block_type.shape == (12 * 21,)
    assert set_task.cons_bt_block_type.shape == (12 * 21,)
    assert set_task.global_block_ind_for_considered_block_types.shape == (12 * 21,)

    n_allowed = 12
    assert set_task.allowed_bt_pose.shape == (n_allowed,)
    assert set_task.allowed_bt_block.shape == (n_allowed,)
    assert set_task.allowed_bt_which_block_type.shape == (n_allowed,)
    assert set_task.allowed_bt_block_type.shape == (n_allowed,)
    assert set_task.is_cons_bt_allowed.shape == (12 * 21,)
    assert set_task.allowed_cons_bt.shape == (n_allowed,)

    for (pose, chunk), size in zip(
        packing_chunks(poses, set_task, 1), (5, 7), strict=True
    ):
        chunk._validate_pose(pose)
        assert isinstance(chunk, SetPackerTask)
        assert chunk.allowed_bt_pose.shape == (size,)
        assert not to_numpy(chunk.allowed_bt_pose).any()
        np.testing.assert_array_equal(to_numpy(chunk.real_block_block), np.arange(size))

    # Freezing after a mask edit must rebuild concrete choices without changing
    # the previous snapshot. Padding in the ragged first pose is not a choice.
    task.disable_packing_by_block_mask(_mask(task, 0, 2))
    updated = SetPackerTask.from_packer_task(task)
    allowed = np.stack(
        [to_numpy(set_task.allowed_bt_pose), to_numpy(set_task.allowed_bt_block)]
    )
    expected = allowed[:, ~np.all(allowed == [[0], [2]], axis=0)]
    np.testing.assert_array_equal(
        np.stack(
            [to_numpy(updated.allowed_bt_pose), to_numpy(updated.allowed_bt_block)]
        ),
        expected,
    )
    assert expected.shape[1] == n_allowed - 1


def test_types_only_metal_detection_selects_keep_their_own_palette(pbt, backend):
    # metals are never packed, and a deprotonated form belongs to the residue
    # detection assigned it to; neither trades places with anything else
    pp = PackerPalette()
    names = [bt.name for bt in pbt.active_block_types]
    for name in ("ZN_tetrahedral", "CYS_DEP", "TYR_DEP"):
        i = names.index(name)
        n_allowed, allowed_bts, _ = pp.block_types_from_original(
            pbt, backend.array([[i]])
        )
        assert n_allowed[0, 0] == 1
        assert allowed_bts[0, 0, 0] == i

    # and no other type's palette offers them
    hoh = names.index("HOH")
    n_allowed, allowed_bts, _ = pp.block_types_from_original(
        pbt, backend.array([[hoh]])
    )
    offered = {names[j] for j in allowed_bts[0, 0, : n_allowed[0, 0]].tolist()}
    assert not any(pbt.active_block_types[names.index(n)].metal_sites for n in offered)


def test_masked_name3_restriction_that_empties_a_block_raises(ubiquitin):
    """A failed restriction leaves all choices intact."""
    task = PackerTask(ubiquitin(5), PackerPalette())
    mask = _mask(task, 0, 2)
    before = to_numpy(task.per_block_is_block_type_allowed).copy()
    # A single string must match a whole name, even if it contains valid names.
    for absent in ({"DA"}, "ALAGLY"):
        with pytest.raises(ValueError, match="pose 0 block 2"):
            task.restrict_absent_name3s(absent, mask)
        np.testing.assert_array_equal(
            to_numpy(task.per_block_is_block_type_allowed), before
        )

    task.restrict_absent_name3s("ALA", mask)
    allowed = to_numpy(task.per_block_is_block_type_allowed)
    fixed = ~to_numpy(mask)
    np.testing.assert_array_equal(allowed[fixed], before[fixed])
    choices = to_numpy(task.per_block_considered_block_types)[0, 2, allowed[0, 2]]
    assert len(choices) > 0
    assert {task.pbt.active_block_types[i].name3 for i in choices.tolist()} == {"ALA"}


def test_masked_name3_restriction_of_a_fixed_block_does_not_raise(ubiquitin):
    """A block that already had no allowed block type is not reported."""
    task = PackerTask(ubiquitin(5), PackerPalette())
    mask = _mask(task, 0, 2)
    task.disable_packing_by_block_mask(block_type_mask=mask)
    task.restrict_absent_name3s({"DA"}, mask)
    assert not bool(task.per_block_is_block_type_allowed[0, 2].any())


def test_invalid_block_masks_leave_the_task_unchanged(backend, ubiquitin):
    task = PackerTask(ubiquitin(5), PackerPalette())
    allowed = task.per_block_is_block_type_allowed
    for mask in (np.ones((1, 5), dtype=np.int32), np.ones(5, dtype=bool)):
        for value in (mask, backend.array(mask)):
            with pytest.raises(ValueError, match=r"block_type_mask.*boolean.*\(1, 5\)"):
                task.disable_packing_by_block_mask(block_type_mask=value)
            assert task.per_block_is_block_type_allowed is allowed


@pytest.fixture
def ragged_poses(api, device, ubiquitin):
    return api.PoseStackBuilder.from_poses([ubiquitin(3), ubiquitin(5)], device=device)


@pytest.mark.parametrize("sampler_class", ["IncludeCurrentSampler", "FallbackSampler"])
def test_current_conformers_reconstruct_ragged_pose_coordinates(
    ragged_poses, api, backend, monkeypatch, sampler_class
):
    poses = ragged_poses
    monkeypatch.setattr(PackerPalette, "default_conformer_samplers", lambda self: [])
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(getattr(api.pack, sampler_class)())
    _, rotamers = api.pack.build_rotamers(
        poses, SetPackerTask.from_packer_task(task), poses.packed_block_types.chem_db
    )
    runtime = get_runtime()
    backend.assert_close(
        rotamers.n_rots_for_block, runtime.cast(task.is_real_block, runtime.idx_dtype)
    )
    for p, b, offset in zip(
        rotamers.pose_for_rot.tolist(),
        rotamers.block_ind_for_rot.tolist(),
        rotamers.coord_offset_for_rot.tolist(),
        strict=True,
    ):
        n = poses.block_type(p, b).n_atoms
        start = int(poses.block_coord_offset[p, b])
        backend.assert_close(
            rotamers.coords[offset : offset + n], poses.coords[p, start : start + n]
        )


@pytest.mark.parametrize(
    "registration", ["split", "repeat", "all", "defaults", "distinct"]
)
def test_registration_samples_each_enabled_residue_once(
    ragged_poses, api, backend, monkeypatch, registration
):
    poses = ragged_poses
    sampler = api.pack.IncludeCurrentSampler()
    defaults = [sampler, sampler] if registration == "defaults" else []
    monkeypatch.setattr(
        PackerPalette, "default_conformer_samplers", lambda self: defaults
    )
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    first = _mask(task, 0, slice(2))
    second = _mask(task, 1, slice(1, 4))
    if registration != "defaults":
        task.add_conformer_sampler_by_block_mask(sampler, block_type_mask=first)
        if registration == "all":
            task.add_conformer_sampler(sampler)
        elif registration == "distinct":
            other = api.pack.IncludeCurrentSampler()
            assert other == sampler and other is not sampler
            task.add_conformer_sampler_by_block_mask(other, second)
        else:
            task.add_conformer_sampler_by_block_mask(sampler, second)
            if registration == "repeat":
                task.add_conformer_sampler_by_block_mask(sampler, second)

    finalized = SetPackerTask.from_packer_task(task)
    runtime = get_runtime()
    counts = runtime.zeros(first.shape, dtype=runtime.idx_dtype, device=poses.device)
    for current in finalized.conformer_samplers:
        _, rows, _ = current.create_samples_for_poses(poses, finalized)
        positions = (finalized.cons_bt_pose[rows], finalized.cons_bt_block[rows])
        counts = runtime.scatter_add(
            counts, positions, backend.xp.ones_like(rows, dtype=counts.dtype)
        )
    expected = (
        task.is_real_block if registration in ("defaults", "all") else first | second
    )
    backend.assert_close(counts, runtime.cast(expected, runtime.idx_dtype))
    assert len(task.conformer_samplers) == (2 if registration == "distinct" else 1)
    # A task must not mutate the palette's default sampler list.
    assert defaults == ([sampler, sampler] if registration == "defaults" else [])

    if registration != "distinct":
        if backend.framework == "torch":
            storage = task.per_block_conformer_sampler_allowed.data_ptr()
        task.disable_sampler_by_block_mask(sampler, first)
        task.add_conformer_sampler_by_block_mask(sampler, first)
        task.add_conformer_sampler(sampler)
        if backend.framework == "torch":
            assert task.per_block_conformer_sampler_allowed.data_ptr() == storage
        assert len(task.conformer_samplers) == 1
        assert to_numpy(task.per_block_conformer_sampler_allowed).all()


@pytest.mark.parametrize("kind", ["opth", "na", "dunbrack"])
@pytest.mark.parametrize("before_adding_sampler", [False, True])
def test_task_limits_apply_when_a_sampler_is_reused(
    kind,
    before_adding_sampler,
    ubiquitin,
    rna_pdb,
    default_database,
    api,
    backend,
    device,
):
    pose = backend.canonical_pdb_pose(rna_pdb) if kind == "na" else ubiquitin(12)
    if kind == "opth":
        sampler = api.pack.OptHSampler(flip_NHQ=False)
    elif kind == "na":
        sampler = backend.na_sampler(default_database)
    else:
        sampler = get_runtime().dunbrack_sampler(default_database, device=device)
    for bt in pose.packed_block_types.active_block_types:
        sampler.annotate_residue_type(bt)
    sampler.annotate_packed_block_types(pose.packed_block_types)

    def sample(limit):
        task = PackerTask(pose, PackerPalette())
        task.restrict_to_repacking()
        if before_adding_sampler:
            task.set_chi_sample_budget(limit, limit)
        task.add_conformer_sampler(sampler)
        if not before_adding_sampler:
            task.set_chi_sample_budget(limit, limit)
        concrete = SetPackerTask.from_packer_task(task)
        task.set_chi_sample_budget(3000, 3000)
        assert concrete.chi_sample_budget == (limit, limit)
        assert (
            task.conformer_samplers[task.conformer_sampler_index[id(sampler)]]
            is sampler
        )
        if kind == "opth":
            return sampler.create_samples_for_poses(pose, concrete)[0]
        return sampler.sample_chi_for_poses(pose, concrete)[0]

    before = sample(3000)
    if kind == "dunbrack":
        # A budget cannot discard library states silently. The native count
        # check runs before rotamer mappings and chi tensors are allocated.
        with pytest.raises(backend.native_error, match="Sampling budget"):
            sample(1)
    else:
        limit = 2 if kind == "na" else 1
        bounded = sample(limit)
        assert int(bounded.max()) <= limit
        assert bool((before > bounded).any())
        assert sampler.chi_sample_limit == 1000
    after = sample(3000)
    backend.assert_close(after, before)


def test_budget_setter_rejects_noninteger_limits_without_partial_update(ubiquitin):
    task = PackerTask(ubiquitin(2), PackerPalette())
    task.set_chi_sample_budget(10, 20)
    for bad in (True, 2.5, 0, -1, "10"):
        with pytest.raises(ValueError, match="positive integers"):
            task.set_chi_sample_budget(bad, 20)
        assert task.chi_sample_budget == (10, 20)


@pytest.mark.parametrize("kind", ["samplers", "design"])
def test_combined_task_limit_is_checked_before_merging(
    kind, ubiquitin, default_database, backend, api, monkeypatch
):
    from tmol_core.pack.samplers import IncludeCurrentSampler, FixedAAChiSampler

    pose = ubiquitin(2)
    task = PackerTask(pose, PackerPalette())
    if kind == "samplers":
        task.restrict_to_repacking()
        task.add_conformer_sampler(IncludeCurrentSampler())
        task.add_conformer_sampler(IncludeCurrentSampler())
    else:
        task.restrict_absent_name3s(["ALA", "GLY"])
        task.add_conformer_sampler(FixedAAChiSampler())
    task.set_chi_sample_budget(1, 1)

    def build():
        return api.pack.build_rotamers(
            pose, SetPackerTask.from_packer_task(task), default_database.chemical
        )

    with monkeypatch.context() as scoped:
        backend.forbid_conformer_merge(scoped)
        with pytest.raises(ValueError, match="combined rotamers at pose 0 block 0"):
            build()
    task.set_chi_sample_budget(1, 6)
    _, rotamers = build()
    assert np.isfinite(to_numpy(rotamers.coords)).all()
    assert 1 < int(rotamers.n_rots_for_block.max()) <= 6


@pytest.fixture
def repack(api, default_database, device):
    sampler = get_runtime().dunbrack_sampler(default_database, device=device)
    score = get_packer_sfxn(default_database, device)

    def prepare(poses):
        stack, task = setup_pose_stack_and_task(poses, device, sampler)
        return stack, score, task

    return prepare


def test_interaction_graph_chunk_size_is_backend_specific(backend, device):
    kind = get_runtime().device_kind(device)
    assert interaction_graph_chunk_size(kind) == (
        32 if backend.requested_device == "cuda" else 16
    )


@pytest.mark.parametrize("n_blocks,expected", [(256, 25), (257, 10), (1025, 10)])
def test_default_packing_chunk_size_tiers(
    n_blocks, expected, device, backend, monkeypatch
):
    monkeypatch.delenv("TMOL_PACK_MAX_POSES_PER_CHUNK", raising=False)
    pose = SimpleNamespace(n_poses=100, max_n_blocks=n_blocks, device=device)
    if backend.requested_device == "cuda":
        monkeypatch.setattr(
            get_runtime(), "available_cuda_memory", lambda dev: 256 * 1024**3
        )
        if n_blocks == 256:
            expected = 64
    assert packing_pose_chunk_size(pose) == expected


@pytest.mark.parametrize("configured", ["0", "-1", "not-an-int"])
def test_packing_chunk_size_rejects_invalid_override(configured, monkeypatch, device):
    monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", configured)
    pose = SimpleNamespace(n_poses=1, max_n_blocks=20, device=device)
    with pytest.raises(ValueError, match="must be a positive integer"):
        packing_pose_chunk_size(pose)


@pytest.mark.parametrize("chunk_size", [8, 16])
def test_pack_rotamers(backend, ubiquitin, repack, chunk_size):
    check_bump_filtered_pack(
        backend, *repack([ubiquitin(76)] * 4), chunk_size=chunk_size
    )


@pytest.fixture
def disulfide_pack(api, disulfide_pdb, device, repack):
    return repack([pdb_fragment(api, disulfide_pdb, device)] * 4)


def test_pack_rotamers_w_empty_interaction_graph(
    backend, api, default_database, device, disulfide_pack
):
    pose, _, task = disulfide_pack
    score = single_term(api, default_database, device, "constraint")
    check_bump_filtered_pack(backend, pose, score, task)


def test_pack_rotamers_w_dslf(backend, disulfide_pack):
    check_bump_filtered_pack(backend, *disulfide_pack)


def test_pack_rotamers_w_cst(
    backend, api, ubiquitin, repack, default_database, device, monkeypatch
):
    pose, _, task = repack([ubiquitin(76)] * 4)
    task = SetPackerTask.from_packer_task(task)
    pose, _ = api.pack.build_rotamers(pose, task, pose.packed_block_types.chem_db)
    score = single_term(api, default_database, device, "constraint")
    pose = constrained_pose(backend, pose, score, packing=True)
    # Each chunk must remap constraint pose indices independently.
    monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", "2")
    packed = api.pack_rotamers(pose, score, task)
    assert packed.n_poses == 4
    expected, actual = pose.constraint_set, packed.constraint_set
    assert actual is not None
    assert actual.constraint_functions == expected.constraint_functions
    for name in (
        "constraint_function_inds",
        "constraint_atoms",
        "constraint_params",
        "constraint_num_unique_blocks",
        "constraint_unique_blocks",
    ):
        backend.assert_close(getattr(actual, name), getattr(expected, name))
    assert np.isfinite(to_numpy(packed.coords)).all()


def test_pack_rotamers_pose_chunks_preserve_pose_order_and_task(
    backend, api, ubiquitin, repack, monkeypatch
):
    # Distinct translations make a swapped pair of otherwise identical poses visible.
    pose = ubiquitin(20)
    stack, score, task = repack(
        [pose.replace(coords=pose.coords + i) for i in range(4)]
    )
    task.disable_packing_by_block_mask(_mask(task, 2, 1))
    first, (second, sliced) = packing_chunks(stack, task, 2)
    assert first[0].n_poses == second.n_poses == 2
    sliced._validate_pose(second)
    np.testing.assert_array_equal(to_numpy(second.coords), to_numpy(stack.coords)[2:])
    if backend.framework == "torch":
        assert (
            second.coords.untyped_storage().data_ptr()
            == stack.coords.untyped_storage().data_ptr()
        )
    for name in PACKER_TASK_POSE_TENSORS:
        backend.assert_close(getattr(sliced, name), getattr(task, name)[2:])

    def pack(limit):
        monkeypatch.setenv("TMOL_PACK_MAX_POSES_PER_CHUNK", str(limit))
        return api.pack_rotamers(stack, score, task, seed=11723)

    whole, chunked = pack(100), pack(2)
    # Different chunk shapes consume different random streams. Compare the
    # fixed backbone positions and residue identities, not the sampled chis.
    backend.assert_close(whole.block_type_ind, chunked.block_type_ind)
    assert whole.coords.shape == chunked.coords.shape
    ca = pose.block_type(0, 0).atom_to_idx["CA"]
    np.testing.assert_allclose(
        to_numpy(chunked.coords[:, ca]), to_numpy(stack.coords[:, ca]), atol=1e-4
    )
    assert np.isfinite(to_numpy(chunked.coords)).all()


def test_seeded_packing_is_reproducible(backend, api, ubiquitin, repack, biotite_1ubq):
    args = repack([ubiquitin(40)])
    packed = []
    for c_seed in (1, 2):
        ctypes.CDLL(None).srand(c_seed)
        packed.append(to_numpy(api.pack_rotamers(*args, seed=11).coords))
        api.pack_rotamers(*args)
    np.testing.assert_allclose(*packed, rtol=1.3e-6, atol=1e-5, equal_nan=True)

    if backend.framework == "torch":
        rng = backend.module.random
        state = rng.get_rng_state()
        api.pose_stack_from_atom_array(
            biotite_1ubq[~biotite_1ubq.hetero],
            device=backend.device,
            optimize_hydrogens=True,
            packer_seed=0,
        )
        assert backend.module.equal(rng.get_rng_state(), state)


def _check_expanded_pack(api, repack, poses):
    stack, score, task = repack(poses)
    task.or_expand_chi(1)
    packed = api.pack_rotamers(stack, score, task, seed=11)
    np.testing.assert_array_equal(
        to_numpy(packed.block_type_ind), to_numpy(stack.block_type_ind)
    )
    assert np.isfinite(to_numpy(packed.coords)[to_numpy(packed.real_atoms)]).all()


def test_pack_rotamers2(api, ubiquitin, repack):
    _check_expanded_pack(api, repack, [ubiquitin(76)] * 10)


def test_pack_rotamers_irregular_sized_poses(api, ubiquitin, repack):
    _check_expanded_pack(api, repack, [ubiquitin(i) for i in range(20, 40)])


@pytest.fixture(params=["FixedAAChiSampler", "IncludeCurrentSampler"])
def sampler(api, request):
    return getattr(api.pack, request.param)()


def test_annotate_residue_type_smoke(sampler, api, default_database):
    (ala,) = residue_types(api, default_database.chemical, {"ALA"})
    sampler.annotate_residue_type(ala)


def test_annotate_packed_block_types_smoke(sampler, api, default_database, device):
    chemical = default_database.chemical
    types = residue_types(api, chemical, {"ALA", "GLY", "TYR"})
    restype_set = api.chemical.ResidueTypeSet.from_restype_list(chemical, types)
    for rt in types:
        sampler.annotate_residue_type(rt)
    pbt = api.PackedBlockTypes.from_restype_list(
        chemical, restype_set, types, device=device
    )
    sampler.annotate_packed_block_types(pbt)


def test_fixed_aa_residue_types(api, default_database):
    """Residues with no heavy chi get one conformer, built from CA's branches."""
    types = residue_types(
        api, default_database.chemical, {"ALA", "DALA", "GLY", "AIB", "SER"}
    )
    restypes = {rt.name: rt for rt in types}
    sampler = api.pack.FixedAAChiSampler()
    assert not sampler.defines_rotamers_for_residue_type(restypes["SER"])
    expected_sc_atoms = {
        "ALA": ("CB",),
        "DALA": ("CB",),
        "GLY": ("HA2", "HA3"),
        "AIB": ("CB1", "CB2"),
    }
    for name, sc_atoms in expected_sc_atoms.items():
        assert sampler.defines_rotamers_for_residue_type(restypes[name])
        assert sampler.first_sc_atoms_for_residue_type(restypes[name]) == sc_atoms


@pytest.fixture
def internal_fragments(api, backend, ubq_pdb, device):
    fragments = [pdb_pose(backend, ubq_pdb, span) for span in ((5, 11), (1, 8))]
    return api.PoseStackBuilder.from_poses(fragments, device=device)


def _repacking_task(poses, sampler):
    task = PackerTask(poses, PackerPalette())
    task.restrict_to_repacking()
    task.add_conformer_sampler(sampler)
    return task


def _annotate_sampler(poses, sampler):
    for rt in poses.packed_block_types.active_block_types:
        sampler.annotate_residue_type(rt)
    sampler.annotate_packed_block_types(poses.packed_block_types)


def _assert_rotamer_owners(counts, owners, expected, device):
    assert counts.device == owners.device == device
    assert counts.shape == (21 * 13,)
    assert owners.shape == (len(expected),)
    gold = np.zeros(21 * 13, dtype=np.int32)
    gold[expected] = 1
    np.testing.assert_equal(gold, to_numpy(counts))
    np.testing.assert_equal(np.array(expected, dtype=np.int32), to_numpy(owners))


def test_chi_sampler_smoke(api, internal_fragments, device):
    poses = internal_fragments
    sampler = api.pack.FixedAAChiSampler()
    task = _repacking_task(poses, sampler)
    _annotate_sampler(poses, sampler)
    counts, owners, atoms, angles = sampler.sample_chi_for_poses(
        poses, SetPackerTask.from_packer_task(task)
    )
    assert atoms.shape == angles.shape == (1, 1)
    assert atoms.device == angles.device == device
    names = [bt.name for bt in poses.packed_block_types.active_block_types]
    considered = task.per_block_considered_block_types[0, 4].tolist()
    gly_index = considered.index(names.index("GLY"))
    _assert_rotamer_owners(counts, owners, [4 * 21 + gly_index], device)


def test_include_current_sampler_smoke(api, internal_fragments, device):
    poses = internal_fragments
    sampler = api.pack.IncludeCurrentSampler()
    task = _repacking_task(poses, sampler)
    disabled = [(0, 0), (0, 2), (0, 4), (1, 1), (1, 3), (1, 5)]
    task.disable_packing_by_block_mask(_mask(task, *zip(*disabled)))
    concrete = SetPackerTask.from_packer_task(task)
    _annotate_sampler(poses, sampler)
    counts, owners, options = sampler.create_samples_for_poses(poses, concrete)
    assert options == {"copy_input_coordinates": True}
    considered = to_numpy(concrete.per_block_considered_block_types)
    current = to_numpy(poses.block_type_ind64)
    expected = []
    for pose, length in enumerate((6, 7)):
        for res in range(length):
            if (pose, res) not in disabled:
                slot = considered[pose, res].tolist().index(current[pose, res])
                expected.append((pose * 6 + res) * 21 + slot)
    _assert_rotamer_owners(counts, owners, expected, device)
