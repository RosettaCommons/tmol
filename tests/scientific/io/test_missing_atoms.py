"""Leaf construction from observed coordinates and terminal chi siblings."""

from types import SimpleNamespace

import numpy as np
import pytest

from tmol_core.pack.samplers import FixedAAChiSampler
from tmol_core.runtime import get_runtime, to_numpy

from .hydrogens import (
    build_small_component,
    leaf_rebuild_mask,
    small_component,
    torch_leaf_inputs,
)


@pytest.mark.parametrize("smiles", ["[H]N=O", "[H]C#N", "O"])
def test_declared_small_component_hydrogens(backend, api, device, smiles):
    pose = small_component(smiles, device)
    missing = pose.packed_block_types.atom_is_hydrogen[None] != 0
    block = backend.xp.where(missing[..., None], float("nan"), pose.coords[:, None])
    original = backend.array(to_numpy(block).copy())
    completed = build_small_component(pose, block, missing)
    assert bool(backend.xp.isfinite(completed).all())
    observed = ~missing[:, 0]
    backend.assert_close(completed[observed], original[:, 0][observed])
    np.testing.assert_array_equal(to_numpy(block), to_numpy(original), strict=True)

    displacement = backend.array([8.5, -3.25, 2.0], np.float32)
    shifted = backend.xp.where(missing[..., None], block, block + displacement)
    pose = pose.replace(coords=backend.xp.full_like(pose.coords, 1234.0))
    moved = build_small_component(pose, shifted, missing)
    backend.assert_close(moved, completed + displacement, rtol=1e-5, atol=2e-5)
    if backend.requested_device != "mps":
        rebuilt = api.score.render_leaf_atom_module(pose)(shifted[:, 0][observed])
        backend.assert_close(rebuilt, moved, rtol=1e-5, atol=2e-5)


def test_observed_water_hydrogen_is_preserved(backend, device):
    pose = small_component("O", device)
    missing = backend.array([[[False, False, True]]])
    block = backend.xp.where(missing[..., None], float("nan"), pose.coords[:, None])
    completed = build_small_component(pose, block, missing)
    assert bool(backend.xp.isfinite(completed).all())
    backend.assert_close(completed[0, :2], block[0, 0, :2])


def test_terminal_chi_siblings_annotation(canonical_defaults, device, backend):
    ordering, packed_types = canonical_defaults
    pbt = packed_types(device)
    if backend.framework == "torch":
        from tmol.io.details._missing_atoms import (
            _annotate_packed_block_types_atom_is_leaf_atom,
        )

        _annotate_packed_block_types_atom_is_leaf_atom(pbt)
    else:
        from tmol_jax.io.pose_stack_construction import _canonical_metadata

        _canonical_metadata(pbt, ordering())
    expected = {
        "GLN": ("OE1", "NE2"),
        "GLU": ("OE1", "OE2"),
        "ASP": ("OD1", "OD2"),
        "ASN": ("OD1", "ND2"),
    }
    found = {}
    for bt in pbt.active_block_types:
        sibling = bt.leaf_atom_ann.terminal_chi_sibling
        for x in np.nonzero(sibling != -1)[0]:
            found.setdefault(bt.base_name, set()).add(
                (bt.atoms[x].name, bt.atoms[sibling[x]].name)
            )
            assert not bt.leaf_atom_ann.is_leaf[x]
    for base_name, pair in expected.items():
        assert pair in found[base_name]
    assert set(found) == set(expected) | {"D" + name for name in expected}


def _ubq_leaves(backend, pdb, *, first=False):
    if first and backend.framework == "jax":
        pdb = "".join(
            line for line in pdb.splitlines(True) if line[22:26].strip() == "1"
        )
    fields, context = backend.canonical_pdb_input(pdb)
    pbt = context.packed_block_types
    if backend.framework == "torch":
        from tmol.io.details._missing_atoms import _build_missing_leaf_atoms

        gaps = None
        if first:
            from tmol.io._canonical import _canonical_form_from_pdb

            fields = _canonical_form_from_pdb(
                context.canonical_ordering, pdb, backend.device, residue_end=1
            ).as_dict()
            gaps = backend.array([[[False, True]]])
        _, types, real, block, missing, connections = torch_leaf_inputs(
            context, fields, gaps=gaps
        )
        flags = pbt

        def build(coords, targets, *, allow_unresolved=False):
            return _build_missing_leaf_atoms(
                pbt,
                types,
                real,
                coords,
                missing | backend.array(targets),
                connections,
                fail_on_missing_nonleaf_atoms=not allow_unresolved,
            )

    else:
        from tmol_jax.io._completion import leaf_execution_metadata
        from tmol_jax.io._native import generate_leaf_atoms
        from tmol_jax.io.pose_stack_construction import (
            _canonical_metadata,
            _input_missing_nonleaf,
        )

        if first:
            fields["res_gap"] = np.array([[[False, True]]])
        pose = backend.canonical_pose(fields, context)
        types = pose.block_type_ind
        block, real = pose.expand_coords()
        _, flags = _canonical_metadata(pbt, context.canonical_ordering)
        rows, mask = np.asarray(types), np.asarray(real)

        def build(coords, targets, *, allow_unresolved=False):
            available = [[~m[r] for m, r in zip(targets[0], mask[0], strict=True)]]
            unresolved = _input_missing_nonleaf(pose, rows, available, pbt, None, True)
            if allow_unresolved:
                targets = targets & ~unresolved[..., None]
            metadata = leaf_execution_metadata(pose, targets, targets[mask][None])
            rebuilt = generate_leaf_atoms(
                coords[mask][None], backend.module.device_put(metadata, pose.device)
            )
            return rebuilt, pose.block_coord_offset, real, pose.real_atoms, unresolved

    ids = to_numpy(types)
    return SimpleNamespace(
        block=block,
        types=ids,
        pbt=pbt,
        real=to_numpy(real),
        build=build,
        leaf=to_numpy(flags.is_leaf_atom)[ids] & to_numpy(real),
        targets=leaf_rebuild_mask(pbt, ids, flags),
        sibling=to_numpy(flags.terminal_chi_sibling)[ids],
    )


def test_build_missing_leaf_atoms(backend, ubq_pdb):
    case = _ubq_leaves(backend, ubq_pdb)
    coords, _, real, pose_real, _ = case.build(case.block, case.targets)
    assert real.shape == (1, case.types.shape[1], case.pbt.max_n_atoms)
    assert pose_real.shape == (1, coords.shape[1])
    counts = to_numpy(case.pbt.n_atoms)[case.types]
    expanded = np.zeros_like(to_numpy(case.block))
    expanded[np.arange(case.pbt.max_n_atoms) < counts[..., None]] = to_numpy(coords)[0]
    np.testing.assert_allclose(
        expanded[case.leaf], to_numpy(case.block)[case.leaf], atol=1e-1, rtol=1e-3
    )


def test_build_missing_terminal_chi_atoms_from_sibling(backend, ubq_pdb):
    case = _ubq_leaves(backend, ubq_pdb)
    sib_targets = (case.sibling >= 0) & case.real & (case.types >= 0)[..., None]
    assert sib_targets.any()
    corrupted = to_numpy(case.block).copy()
    corrupted[sib_targets] = np.nan
    s_coords, offsets, _, s_real, unresolved = case.build(
        backend.array(corrupted), sib_targets
    )
    assert not unresolved.any()
    built = to_numpy(s_coords)[to_numpy(s_real)]
    assert not np.isnan(built).any()
    indices = to_numpy(offsets)[..., None] + np.arange(case.pbt.max_n_atoms)
    error = np.linalg.norm(
        built[indices[sib_targets]] - to_numpy(case.block)[sib_targets], axis=-1
    )
    assert error.mean() < 0.15 and error.max() < 0.5


def test_terminal_chi_atom_gradients_flow_to_sibling_and_parents(backend, ubq_pdb):
    case = _ubq_leaves(backend, ubq_pdb)
    p, b, a = np.argwhere(
        (case.sibling >= 0) & case.real & (case.types >= 0)[..., None]
    )[0]
    single = np.zeros_like(case.real)
    single[p, b, a] = True
    single_coords = to_numpy(case.block).copy()
    single_coords[single] = np.nan

    def score(block):
        rebuilt, off, *_ = case.build(block, single)
        return rebuilt[p, off[p, b] + int(a)].sum()

    _, grad = backend.scorer_value_and_grad(score, backend.array(single_coords))
    bt = case.pbt.active_block_types[case.types[p, b]]
    frame = bt.icoors[bt.icoors_index[bt.atoms[a].name]]
    anchors = [
        bt.atom_to_idx[frame.parent],
        bt.atom_to_idx[frame.grand_parent],
        case.sibling[p, b, a],
    ]
    assert (np.linalg.norm(grad[p, b, anchors], axis=-1) > 0).all()
    other = np.ones(case.pbt.max_n_atoms, bool)
    other[anchors] = False
    assert (grad[p, b, other] == 0).all()


def test_terminal_chi_atom_not_built_when_sibling_missing(backend, ubq_pdb):
    case = _ubq_leaves(backend, ubq_pdb)
    p, b, a = np.argwhere(
        (case.sibling >= 0) & case.real & (case.types >= 0)[..., None]
    )[0]
    both_missing = np.zeros_like(case.real)
    both_missing[p, b, [a, case.sibling[p, b, a]]] = True
    *_, unresolved_both = case.build(case.block, both_missing, allow_unresolved=True)
    assert unresolved_both[p, b]


@pytest.mark.parametrize(
    "trimmed, weights, grad_kw",
    [
        (False, None, dict(eps=1e-3, atol=5e-2, rtol=5e-2)),
        (True, [1, 2, 3], dict(nondet_tol=1e-2, eps=1e-2, atol=1e-2, rtol=1e-2)),
    ],
    ids=["coord_sum", "hydrogens_and_oxygens"],
)
def test_leaf_rebuild_gradcheck(backend, ubq_pdb, trimmed, weights, grad_kw):
    case = _ubq_leaves(backend, ubq_pdb[:810] if trimmed else ubq_pdb, first=True)
    w = None if weights is None else backend.array(weights, np.float32)

    def fn(block):
        out = case.build(block, case.targets)[0]
        return out.sum() if w is None else (w * out).sum()

    backend.gradcheck(fn, case.block, dtype=np.float32, **grad_kw)


@pytest.fixture
def restore_input(backend, ubq_pdb, default_database, device):
    """Replay known input coordinates onto an artificially perturbed packed pose."""
    fields, context = backend.canonical_pdb_input(ubq_pdb)
    pose, maps = backend.canonical_pose(fields, context, return_atom_mapping=True)
    canonical = fields["coords"]
    dunbrack = get_runtime().dunbrack_sampler(default_database, device=device)
    if backend.framework == "torch":
        from tmol.io._pose_stack_from_biotite import _restore_canonical_input_coords
        from tmol.pack._pack_rotamers import _atoms_placed_by_samplers

        samplers = (dunbrack, FixedAAChiSampler())

        def placed_atoms(block):
            return _atoms_placed_by_samplers(block, samplers)

        def restore(coords, missing):
            return _restore_canonical_input_coords(
                pose.replace(coords=coords),
                canonical,
                maps["can_atom_mapping"],
                maps["ps_atom_mapping"],
                missing,
                samplers,
            ).coords

    else:
        from tmol_jax.io.atom37 import (
            _CoordinateReplay,
            _PackedReplay,
            input_packer_atoms,
        )

        context._dunbrack_sampler = dunbrack
        context._na_sampler = None
        placed_atoms = input_packer_atoms(context)
        types = fields["res_types"]
        canonical = backend.array(canonical)
        original = _CoordinateReplay(pose, canonical, context.canonical_ordering, types)

        def restore(coords, missing):
            replay = _PackedReplay(
                original,
                pose.replace(coords=coords),
                np.zeros(types.shape, bool),
                context,
                types,
                missing,
            )
            fn, state = replay.execution()
            return fn(canonical, state)

    return pose, maps, placed_atoms, restore


def test_restore_canonical_input_coords_skips_rebuilt_sidechains(
    backend, restore_input
):
    """Restore the observed backbone but keep the entire selected sidechain."""
    pose, maps, placed_atoms, restore = restore_input
    res = next(
        i for i in range(pose.max_n_blocks) if pose.block_type(0, i).base_name == "GLN"
    )
    bt = pose.block_type(0, res)
    placed = placed_atoms(bt)
    assert placed[bt.atom_to_idx["CB"]] and placed[bt.atom_to_idx["OE1"]]
    assert not placed[bt.atom_to_idx["CA"]] and not placed[bt.atom_to_idx["C"]]

    offset = int(pose.block_coord_offset[0, res])
    block = slice(offset, offset + bt.n_atoms)
    packed = to_numpy(pose.coords).copy()
    packed[0, block] += np.where(placed[:, None], 0.75, 1e-3).astype(np.float32)
    packed = backend.array(packed)
    missing = np.zeros(pose.block_type_ind.shape, bool)
    missing[0, res] = True
    restored = restore(packed, backend.array(missing))
    observed = to_numpy(maps["ps_atom_mapping"])[
        to_numpy(maps["can_atom_mapping"])[:, 1] == res, 1
    ]
    for a, atom in enumerate(bt.atoms):
        if atom.name.startswith("H") and offset + a not in observed:
            continue
        expected = packed if placed[a] else pose.coords
        backend.assert_close(restored[0, offset + a], expected[0, offset + a])

    other = to_numpy(pose.real_atoms).copy()
    other[0, block] = False
    other = backend.array(other)
    backend.assert_close(restored[other], pose.coords[other])


def test_restore_canonical_input_coords_unchanged_without_repacked_blocks(
    backend, restore_input
):
    pose, maps, _, restore = restore_input
    atoms = maps["ps_atom_mapping"][:, 1]
    for empty_missing in (
        None,
        backend.array(np.zeros(pose.block_type_ind.shape, bool)),
    ):
        unchanged = restore(pose.coords + 0.5, empty_missing)
        backend.assert_close(unchanged[0, atoms], pose.coords[0, atoms])
