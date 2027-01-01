"""Metal coordination on the continuous docking backend."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.testing import assert_close

from tmol.dock import ExactBackend, GridBackend
from tmol.dock.ligand_dofs import (
    LigandVariantDOFs,
    build_ligand_docking_dofs,
    merge_ligand_variant_dofs,
)
from tmol.dock.scoring_backend import (
    MinimizationResult,
    NodeType,
    ScoringBackend,
    _LightweightGridObjective,
)
from tmol.pose import repeat_pose_stack
from tmol.score._score_types import ScoreType
from tmol.score.gridscore._movable import movable_pose_stack
from tmol.tests.ligand.complexes import find_ligand_block


class _BareBackend(ScoringBackend):
    """A backend implementing only the two abstract methods."""

    ligand_block = 0

    def score(self, pose_stack):
        return torch.zeros(pose_stack.n_poses)

    def minimize(self, pose_stack, docking_dofs, **kwargs):
        return MinimizationResult(pose_stack=pose_stack, genes=None)


def _single_variants(pose_stack, block_idx: int, dofs=None):
    dofs = build_ligand_docking_dofs(pose_stack, block_idx) if dofs is None else dofs
    bt_idx = int(pose_stack.block_type_ind64[0, block_idx])
    bt = pose_stack.packed_block_types.active_block_types[bt_idx]
    return LigandVariantDOFs.single(dofs, bt_idx, bt, pose_stack.device)


def test_variant_hooks_are_optional_for_a_backend():
    backend = _BareBackend()
    assert backend.set_ligand_variants(None, None) is None
    assert backend.apply_pose_variants(None) is None
    assert backend.set_metal_term(None, 1.0) is None


def test_continuous_scoring_already_carries_the_metal_term(cdk2_pose_and_db):
    _, param_db = cdk2_pose_and_db
    sfxn = ExactBackend(ligand_block=0, param_db=param_db)._score_function(
        torch.device("cpu")
    )
    assert sfxn.score_type_covered_by_contained_term(ScoreType.metal_coordination)
    assert float(sfxn.get_weight(ScoreType.metal_coordination)) != 0.0


def test_one_ligand_form_minimizes_on_the_dofs_it_was_handed(cdk2_pose_and_db):
    pose, param_db = cdk2_pose_and_db
    lig = find_ligand_block(pose)
    backend = ExactBackend(ligand_block=lig, param_db=param_db)
    dofs = build_ligand_docking_dofs(pose, lig)
    assert backend._minimized_variants(pose, dofs) is None
    variants = _single_variants(pose, lig, dofs)
    backend.set_ligand_variants(variants, pose)
    assert backend.ligand_variant_dofs is variants
    assert backend._minimized_variants(pose, dofs) is None


def test_merge_ligand_variant_dofs_and_grid_backend_metal_variants(cdk2_pose_and_db):
    pose, param_db = cdk2_pose_and_db
    lig = find_ligand_block(pose)
    dofs = build_ligand_docking_dofs(pose, lig)
    bt_idx = int(pose.block_type_ind64[0, lig])
    widest = pose.packed_block_types.active_block_types[bt_idx]

    n_small = max(1, widest.n_atoms - 1)
    small_bt = SimpleNamespace(atoms=widest.atoms[:n_small], n_atoms=n_small)
    small_dofs = SimpleNamespace(
        torsions=dofs.torsions[: max(0, len(dofs.torsions) - 1)]
    )
    merged = merge_ligand_variant_dofs(
        {bt_idx: dofs, 999: small_dofs}, {bt_idx: widest, 999: small_bt}, pose.device
    )
    assert len(merged.atom_names) == widest.n_atoms
    assert merged.atom_map_host(999)[-1] == -1

    bad_bt = SimpleNamespace(atoms=(SimpleNamespace(name="BOGUS_X"),), n_atoms=1)
    with pytest.raises(ValueError, match="widest one lacks"):
        merge_ligand_variant_dofs(
            {bt_idx: dofs, 998: small_dofs}, {bt_idx: widest, 998: bad_bt}, pose.device
        )

    gb = GridBackend.from_pose_stack(
        pose, lig, param_db, voxel_spacing=0.5
    ).for_ligand_block(0)
    pop = repeat_pose_stack(movable_pose_stack(pose, lig), 2)
    gb.set_ligand_variants(_single_variants(pop, 0), pop)
    gb.apply_pose_variants(pop)
    assert gb._pose_atom_state is not None
    s0 = gb.score(pop)
    assert torch.isfinite(s0).all()
    gb.apply_pose_variants(pop)
    assert_close(gb.score(pop), s0)

    gb.set_metal_term(pop, 0.0)
    assert gb._metal_module is None

    idx, present = gb._packed_from_union(pop)
    assert idx.shape[0] == pop.n_poses and present.all()

    def _quad(coords):
        return (coords * 0.5).square().sum(dim=(1, 2))

    gb._metal_n_poses, gb._metal_max_atoms = pop.n_poses, pop.max_n_pose_atoms
    gb._metal_index, gb._metal_present, gb._metal_module = idx, present, _quad
    gen = torch.Generator().manual_seed(0)
    chunk_a, chunk_b = (
        torch.randn((pop.n_poses, idx.shape[1], 3), dtype=torch.float32, generator=gen)
        for _ in range(2)
    )
    for batch in (chunk_a, torch.cat([chunk_a, chunk_b], dim=0)):
        e, g = gb._metal_energy_and_gradient(batch)
        assert e.shape == (batch.shape[0],) and g.shape == batch.shape
        assert_close(e, _quad(batch))
        assert_close(g, 0.5 * batch)
    with pytest.raises(ValueError, match="cannot score"):
        gb._metal_energy_and_gradient(chunk_a[:1])
    external = torch.ones((1, pop.n_poses), requires_grad=True)
    gb._metal_module = lambda coords: external * 2.0
    ec, gc = gb._metal_energy_and_gradient(chunk_a)
    assert ec.shape == (pop.n_poses,) and float(gc.abs().sum()) == 0.0


def test_scoring_backend_uniform_scan_template_and_ragged_freed_dofs():
    extract = _LightweightGridObjective._extract_uniform_scan_template

    def i32(v):
        return torch.tensor(v, dtype=torch.int32)

    nodes_f, scans_f = i32([1, 2, 3, 4]), i32([0, 2])
    gens = i32([[0, 0], [0, 0], [4, 2]])
    fwd = extract(
        nodes_f, scans_f, gens, n_poses=2, atoms_per_pose=2, is_backward=False
    )
    assert fwd is not None and fwd[0].tolist() == [1, 2] and fwd[1].tolist() == [0]
    bwd = extract(
        i32([3, 4, 1, 2]), scans_f, gens, n_poses=2, atoms_per_pose=2, is_backward=True
    )
    assert bwd is not None and bwd[0].tolist() == [1, 2]

    for bad in (
        (nodes_f, i32([1, 3]), gens),
        (i32([1, 2, 1, 2]), scans_f, gens),
        (nodes_f, scans_f, i32([[0, 0]])),
    ):
        assert extract(*bad, 2, 2, is_backward=False) is None

    j, b = int(NodeType.jump), int(NodeType.bond)
    graph_stub = SimpleNamespace(
        dof_mask=torch.tensor(
            [[True, False, False], [True, True, False], [False, False, False]]
        ),
        forest=SimpleNamespace(id=i32([0, 4, 5]), doftype=i32([j, b, b])),
    )
    pose_stub = SimpleNamespace(n_poses=2, max_n_pose_atoms=4)
    flat, width = _LightweightGridObjective._freed_dofs(graph_stub, pose_stub)
    assert flat.numel() == 4 and width == 2 and int(flat[1]) == 5

    graph_stub.forest.doftype = torch.full((3,), j, dtype=torch.int32)
    with pytest.raises(ValueError, match="no bond node"):
        _LightweightGridObjective._freed_dofs(graph_stub, pose_stub)
