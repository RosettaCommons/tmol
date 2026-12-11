"""Construction and replay must use the same live methyl-label permutation."""

import numpy as np
import pytest
import torch

from tmol import atom_array_from_pose_stack, pose_stack_from_atom_array
from tmol.io import (
    build_context_from_atom_array,
    canonical_form_from_biotite,
    pose_stack_from_atom37,
    pose_stack_from_atom37_and_topology,
    prepare_atom37_pose_builder,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form
from tmol.tests.io.test_pose_stack_from_atom37_and_topology import _atomized_atom37


@pytest.fixture(params=["VAL", "LEU"])
def methyl_array(biotite_1ubq, request):
    source = biotite_1ubq
    first = np.flatnonzero(source.res_name == request.param)[0]
    return source[
        (source.res_id == source.res_id[first])
        & (source.chain_id == source.chain_id[first])
        & (source.element != "H")
    ].copy()


def _swap(array):
    names = list(array.atom_name)
    left, right = ("CG1", "CG2") if array.res_name[0] == "VAL" else ("CD1", "CD2")
    permutation = np.arange(len(array))
    pairs = [(left, right)]
    prefix = "HG" if array.res_name[0] == "VAL" else "HD"
    pairs += [(f"{prefix}1{i}", f"{prefix}2{i}") for i in (1, 2, 3)]
    for a, b in pairs:
        if a in names and b in names:
            i, j = names.index(a), names.index(b)
            permutation[i], permutation[j] = j, i
    return permutation


@pytest.mark.parametrize("adapter", ["direct", "prepared", "tensor"])
@pytest.mark.parametrize(
    "optimize, backprop", [(False, True), (True, True), (True, False)]
)
def test_methyl_construction_and_replay(
    methyl_array, torch_device, adapter, optimize, backprop
):
    array, reference = _atomized_atom37(methyl_array, torch_device, n_poses=2)
    permutation = torch.as_tensor(_swap(array), device=torch_device)
    context = build_context_from_atom_array(array, device=torch_device)
    if adapter == "prepared":
        builder = prepare_atom37_pose_builder(array, context)
    elif adapter == "direct":

        def builder(x, **kwargs):
            return pose_stack_from_atom37_and_topology(x, array, context, **kwargs)

    else:
        co = context.canonical_ordering
        rt = co.restype_io_equiv_classes.index(array.res_name[0])
        # A deliberately nonstandard slot order tests the tensor-only path.
        slots = torch.full(
            (len(co.restype_io_equiv_classes), 37),
            -1,
            dtype=torch.long,
            device=torch_device,
        )
        for slot, name in enumerate(array.atom_name):
            slots[rt, slot] = co.restypes_atom_index_mapping[array.res_name[0]][name]

        def builder(x, **kwargs):
            packed = x.new_full((len(x), 1, 37, 3), torch.nan)
            packed[:, 0, : len(array)] = x[:, :, 1]
            return pose_stack_from_atom37(
                packed,
                torch.full((len(x), 1), rt, dtype=torch.int32, device=torch_device),
                torch.zeros((len(x), 1), dtype=torch.int32, device=torch_device),
                context,
                slot_map=slots,
                **kwargs,
            )

    outputs, gradients = [], []
    for swapped in (True, False, True):
        x = (
            reference[
                :,
                (
                    permutation
                    if swapped
                    else torch.arange(len(array), device=torch_device)
                ),
            ]
            .clone()
            .requires_grad_()
        )
        original = x.detach().clone()
        pose = builder(
            x, optimize_hydrogens=optimize, backprop_compatible_rebuild=backprop
        )
        weights = torch.arange(pose.coords.numel(), device=torch_device).reshape_as(
            pose.coords
        )
        gradient = torch.autograd.grad((pose.coords * weights).sum(), x)[0]
        assert torch.isfinite(gradient).all()
        torch.testing.assert_close(x, original, equal_nan=True)
        outputs.append(pose.coords.detach())
        gradients.append(gradient[:, permutation] if swapped else gradient)
    for result in outputs[1:]:
        torch.testing.assert_close(result, outputs[0], rtol=0, atol=1e-5)
    for result in gradients[1:]:
        torch.testing.assert_close(result, gradients[0], rtol=1e-5, atol=1e-5)


def test_supplied_hydrogens_metadata_and_atom_mapping(methyl_array, torch_device):
    pose = pose_stack_from_atom_array(
        methyl_array, device=torch_device, optimize_hydrogens=False
    )
    array = atom_array_from_pose_stack(pose)
    array.set_annotation("occupancy", np.arange(len(array), dtype=np.float32))
    array.set_annotation("b_factor", np.arange(len(array), dtype=np.float32) + 10)
    context = build_context_from_atom_array(array, device=torch_device)
    permutation = _swap(array)
    results = []
    for swap in (False, True):
        candidate = array.copy()
        if swap:
            candidate.coord = candidate.coord[permutation]
            candidate.occupancy = candidate.occupancy[permutation]
            candidate.b_factor = candidate.b_factor[permutation]
        cf = canonical_form_from_biotite(
            candidate,
            device=torch_device,
            canonical_ordering=context.canonical_ordering,
        )
        original = cf.coords.clone()
        built, details = _pose_stack_from_canonical_form(
            context.canonical_ordering,
            context.packed_block_types,
            *cf,
            return_atom_mapping=True,
        )
        src, dst = details["can_atom_mapping"], details["ps_atom_mapping"]
        source = cf.coords[src[:, 0], src[:, 1], src[:, 2]]
        finite = torch.isfinite(source).all(-1)
        torch.testing.assert_close(
            built.coords[dst[finite, 0], dst[finite, 1]], source[finite]
        )
        torch.testing.assert_close(cf.coords, original, equal_nan=True)
        results.append(built)
    torch.testing.assert_close(results[0].coords, results[1].coords, rtol=0, atol=1e-6)
    np.testing.assert_array_equal(
        results[0].pdb_info.atom_occupancy, results[1].pdb_info.atom_occupancy
    )
    np.testing.assert_array_equal(
        results[0].pdb_info.atom_b_factor, results[1].pdb_info.atom_b_factor
    )


@pytest.mark.parametrize(
    "annotation", ["isotope", "isotope_number", "mass_number", "formal_charge"]
)
def test_source_distinctions_exclude_automatic_naming(
    methyl_array, torch_device, annotation
):
    array = methyl_array.copy()
    left = "CG1" if array.res_name[0] == "VAL" else "CD1"
    values = np.zeros(len(array), dtype=int)
    values[np.flatnonzero(array.atom_name == left)[0]] = 1
    array.set_annotation(annotation, values)
    context = build_context_from_atom_array(array, device=torch_device)
    array, x = _atomized_atom37(array, torch_device)
    # Both orientations preserve authored labels for distinguished branches.
    for permutation in (np.arange(len(array)), _swap(array)):
        coords = x[:, permutation].clone()
        pose = pose_stack_from_atom37_and_topology(
            coords, array, context, optimize_hydrogens=False
        )
        native = atom_array_from_pose_stack(pose)
        for i, name in enumerate(array.atom_name):
            np.testing.assert_allclose(
                native.coord[native.atom_name == name][0],
                coords[0, i, 1].cpu(),
                atol=1e-6,
            )


@pytest.mark.parametrize("volume", [0.0, 1e-10, -1e-10])
def test_construction_orientation_uses_roundoff_not_quality_cutoff(
    methyl_array, torch_device, volume
):
    array, x = _atomized_atom37(methyl_array, torch_device)
    context = build_context_from_atom_array(array, device=torch_device)
    names = (
        ("CB", "CA", "CG1", "CG2")
        if array.res_name[0] == "VAL"
        else ("CG", "CB", "CD1", "CD2")
    )
    rows = [list(array.atom_name).index(n) for n in names]
    x[0, rows, 1] = x.new_tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 0, volume]])
    builder = prepare_atom37_pose_builder(array, context)
    if volume == 0:
        with pytest.raises(ValueError, match="planar or numerically unresolved"):
            builder(x, optimize_hydrogens=False)
    else:
        pose = builder(x.requires_grad_(), optimize_hydrogens=False)
        assert torch.isfinite(pose.coords).all()
        assert torch.isfinite(torch.autograd.grad(pose.coords.sum(), x)[0]).all()


def test_modified_native_atom_types_are_not_equivalent(
    fresh_default_packed_block_types,
):
    import attr
    from tmol.io.details._methyl_branch_construction import _methyl_type_tables

    pbt = fresh_default_packed_block_types
    original = _methyl_type_tables(pbt)[1].clone()
    changed = []
    for i, bt in enumerate(pbt.active_block_types):
        if original[i] != 0:
            name = "CG1" if bt.base_name == "VAL" else "CD1"
            atoms = tuple(
                attr.evolve(a, atom_type="CH2") if a.name == name else a
                for a in bt.atoms
            )
            pbt.active_block_types[i] = attr.evolve(bt, atoms=atoms)
            changed.append(i)
    assert changed
    del pbt._methyl_type_tables
    assert not bool(_methyl_type_tables(pbt)[1][changed].any())


def test_prepared_metadata_tracks_each_frames_source_atoms(methyl_array, torch_device):
    methyl_array.set_annotation(
        "occupancy", np.arange(len(methyl_array), dtype=np.float32)
    )
    methyl_array.set_annotation(
        "b_factor", np.arange(len(methyl_array), dtype=np.float32) + 10
    )
    array, reference = _atomized_atom37(methyl_array, torch_device)
    context = build_context_from_atom_array(array, device=torch_device)
    builder = prepare_atom37_pose_builder(array, context)
    for permutation in (_swap(array), np.arange(len(array)), _swap(array)):
        coords = reference[:, permutation].clone()
        cached = builder(coords, optimize_hydrogens=False)
        direct = pose_stack_from_atom37_and_topology(
            coords, array, context, optimize_hydrogens=False
        )
        np.testing.assert_array_equal(
            cached.pdb_info.atom_occupancy, direct.pdb_info.atom_occupancy
        )
        np.testing.assert_array_equal(
            cached.pdb_info.atom_b_factor, direct.pdb_info.atom_b_factor
        )


def test_methyl_exchange_preserves_native_score_and_gradient(
    methyl_array, torch_device
):
    from tmol import beta2016_score_function

    array, reference = _atomized_atom37(methyl_array, torch_device)
    context = build_context_from_atom_array(array, device=torch_device)
    builder = prepare_atom37_pose_builder(array, context)
    permutation = torch.as_tensor(_swap(array), device=torch_device)
    scores, gradients = [], []
    scorer = None
    for swap in (False, True):
        coords = reference[:, permutation].clone() if swap else reference.clone()
        coords.requires_grad_()
        pose = builder(coords, optimize_hydrogens=False)
        if scorer is None:
            scorer = beta2016_score_function(
                device=torch_device
            ).render_whole_pose_scoring_module(pose)
        score = scorer(pose.coords)
        gradient = torch.autograd.grad(score.sum(), coords)[0]
        assert torch.isfinite(score).all()
        assert torch.isfinite(gradient).all()
        scores.append(score)
        gradients.append(gradient[:, permutation] if swap else gradient)
    torch.testing.assert_close(*scores, rtol=0, atol=1e-5)
    torch.testing.assert_close(*gradients, rtol=1e-5, atol=1e-5)
