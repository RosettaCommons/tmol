"""Metal coordination on the continuous docking backend."""

from __future__ import annotations

import torch

from tmol.dock import ExactBackend
from tmol.dock.ligand_dofs import LigandVariantDOFs, build_ligand_docking_dofs
from tmol.dock.scoring_backend import MinimizationResult, ScoringBackend
from tmol.score._score_types import ScoreType
from tmol.tests.ligand.complexes import find_ligand_block


class _BareBackend(ScoringBackend):
    """A backend implementing only the two abstract methods."""

    ligand_block = 0

    def score(self, pose_stack):
        return torch.zeros(pose_stack.n_poses)

    def minimize(self, pose_stack, docking_dofs, **kwargs):
        return MinimizationResult(pose_stack=pose_stack, genes=None)


def test_variant_hooks_are_optional_for_a_backend():
    """The GA calls these every generation; a backend need not implement them."""
    backend = _BareBackend()
    assert backend.set_ligand_variants(None, None) is None
    assert backend.apply_pose_variants(None) is None
    assert backend.set_metal_term(None, 1.0) is None


def test_continuous_scoring_already_carries_the_metal_term(cdk2_pose_and_db):
    """A bond the search declares is scored without the backend rendering a term."""
    _, param_db = cdk2_pose_and_db
    backend = ExactBackend(ligand_block=0, param_db=param_db)

    sfxn = backend._score_function(torch.device("cpu"))

    assert sfxn.score_type_covered_by_contained_term(ScoreType.metal_coordination)
    assert float(sfxn.get_weight(ScoreType.metal_coordination)) != 0.0


def test_one_ligand_form_minimizes_on_the_dofs_it_was_handed(cdk2_pose_and_db):
    """Recorded variants do not disturb a population that agrees on its form."""
    pose_stack, param_db = cdk2_pose_and_db
    ligand_block = find_ligand_block(pose_stack)
    backend = ExactBackend(ligand_block=ligand_block, param_db=param_db)
    docking_dofs = build_ligand_docking_dofs(pose_stack, ligand_block)

    assert backend._minimized_variants(pose_stack, docking_dofs) is None

    block_type_index = int(pose_stack.block_type_ind64[0, ligand_block])
    variants = LigandVariantDOFs.single(
        docking_dofs,
        block_type_index,
        pose_stack.packed_block_types.active_block_types[block_type_index],
        pose_stack.device,
    )
    backend.set_ligand_variants(variants, pose_stack)

    assert backend.ligand_variant_dofs is variants
    assert backend._minimized_variants(pose_stack, docking_dofs) is None


def test_merge_ligand_variant_dofs_and_grid_backend_metal_variants(cdk2_pose_and_db):
    """Variant merging, GridBackend variant application, and metal scoring/chunking work on CPU."""
    from types import SimpleNamespace

    import pytest

    from tmol.dock import GridBackend
    from tmol.dock.ligand_dofs import merge_ligand_variant_dofs
    from tmol.pose import repeat_pose_stack

    pose_stack, param_db = cdk2_pose_and_db
    ligand_block = find_ligand_block(pose_stack)
    docking_dofs = build_ligand_docking_dofs(pose_stack, ligand_block)
    bt_idx = int(pose_stack.block_type_ind64[0, ligand_block])
    active_bts = list(pose_stack.packed_block_types.active_block_types)

    # Synthesize a smaller variant sharing a subset of atoms and torsions.
    widest_bt = active_bts[bt_idx]
    smaller_bt = SimpleNamespace(
        atoms=widest_bt.atoms[: max(1, widest_bt.n_atoms - 1)],
        n_atoms=max(1, widest_bt.n_atoms - 1),
    )
    smaller_dofs = SimpleNamespace(
        torsions=docking_dofs.torsions[: max(0, len(docking_dofs.torsions) - 1)],
    )
    bt_table = {bt_idx: widest_bt, 999: smaller_bt}
    merged = merge_ligand_variant_dofs(
        {bt_idx: docking_dofs, 999: smaller_dofs}, bt_table, pose_stack.device
    )
    assert len(merged.atom_names) == widest_bt.n_atoms
    assert merged.atom_map_host(999)[-1] == -1

    # Extra atom not in widest variant is rejected loudly.
    bad_bt = SimpleNamespace(
        atoms=(SimpleNamespace(name="BOGUS_X"),),
        n_atoms=1,
    )
    with pytest.raises(ValueError, match="widest one lacks"):
        merge_ligand_variant_dofs(
            {bt_idx: docking_dofs, 998: smaller_dofs},
            {bt_idx: widest_bt, 998: bad_bt},
            pose_stack.device,
        )

    # GridBackend variant registration, apply_pose_variants, and set_metal_term.
    from tmol.score.gridscore._movable import movable_pose_stack

    grid_backend = GridBackend.from_pose_stack(
        pose_stack, ligand_block, param_db, voxel_spacing=0.5
    ).for_ligand_block(0)
    pop = repeat_pose_stack(movable_pose_stack(pose_stack, ligand_block), 2)
    pop_bt_idx = int(pop.block_type_ind64[0, 0])
    single_variants = LigandVariantDOFs.single(
        build_ligand_docking_dofs(pop, 0),
        pop_bt_idx,
        pop.packed_block_types.active_block_types[pop_bt_idx],
        pop.device,
    )
    grid_backend.set_ligand_variants(single_variants, pop)
    grid_backend.apply_pose_variants(pop)
    assert grid_backend._pose_atom_state is not None
    # Score once so a scorer instance is created, then re-apply variants to update it.
    s0 = grid_backend.score(pop)
    assert torch.isfinite(s0).all()
    grid_backend.apply_pose_variants(pop)
    torch.testing.assert_close(grid_backend.score(pop), s0)

    # set_metal_term with weight=0 or no metal sites clears state cleanly.
    grid_backend.set_metal_term(pop, 0.0)
    assert grid_backend._metal_module is None

    # Exercise _packed_from_union, _metal_energy_and_gradient, and _metal_chunk on CPU.
    idx, present = grid_backend._packed_from_union(pop)
    assert idx.shape[0] == pop.n_poses and present.all()
    grid_backend._metal_n_poses = pop.n_poses
    grid_backend._metal_max_atoms = pop.max_n_pose_atoms
    grid_backend._metal_index = idx
    grid_backend._metal_present = present
    grid_backend._metal_module = lambda coords: (coords * 0.5).square().sum(dim=(1, 2))
    gen = torch.Generator().manual_seed(0)
    chunk_a = torch.randn(
        (pop.n_poses, idx.shape[1], 3), dtype=torch.float32, generator=gen
    )
    chunk_b = torch.randn(
        (pop.n_poses, idx.shape[1], 3), dtype=torch.float32, generator=gen
    )
    e1, g1 = grid_backend._metal_energy_and_gradient(chunk_a)
    assert e1.shape == (pop.n_poses,) and g1.shape == chunk_a.shape
    torch.testing.assert_close(e1, (chunk_a * 0.5).square().sum(dim=(1, 2)))
    torch.testing.assert_close(g1, 0.5 * chunk_a)
    # Multi-chunk evaluation splits stacked line-search batches cleanly.
    stacked = torch.cat([chunk_a, chunk_b], dim=0)
    e2, g2 = grid_backend._metal_energy_and_gradient(stacked)
    torch.testing.assert_close(e2, (stacked * 0.5).square().sum(dim=(1, 2)))
    torch.testing.assert_close(g2, 0.5 * stacked)
    # Non-divisible batch size raises ValueError.
    with pytest.raises(ValueError, match="cannot score"):
        grid_backend._metal_energy_and_gradient(chunk_a[:1])
    # Metal module independent of movable coords triggers allow_unused -> zero grad.
    external = torch.ones((1, pop.n_poses), requires_grad=True)
    grid_backend._metal_module = lambda coords: external * 2.0
    ec, gc = grid_backend._metal_energy_and_gradient(chunk_a)
    assert ec.shape == (pop.n_poses,) and float(gc.abs().sum()) == 0.0


def test_scoring_backend_uniform_scan_template_and_ragged_freed_dofs():
    """Uniform scan extraction validates structure and _freed_dofs pads ragged poses."""
    from types import SimpleNamespace

    import pytest

    from tmol.dock.scoring_backend import NodeType, _LightweightGridObjective

    # Valid uniform 2-pose forward and backward scan templates.
    nodes_f = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    scans_f = torch.tensor([0, 2], dtype=torch.int32)
    gens = torch.tensor([[0, 0], [0, 0], [4, 2]], dtype=torch.int32)
    fwd = _LightweightGridObjective._extract_uniform_scan_template(
        nodes_f, scans_f, gens, n_poses=2, atoms_per_pose=2, is_backward=False
    )
    assert fwd is not None and fwd[0].tolist() == [1, 2] and fwd[1].tolist() == [0]

    nodes_b = torch.tensor([3, 4, 1, 2], dtype=torch.int32)
    bwd = _LightweightGridObjective._extract_uniform_scan_template(
        nodes_b, scans_f, gens, n_poses=2, atoms_per_pose=2, is_backward=True
    )
    assert bwd is not None and bwd[0].tolist() == [1, 2]

    # Malformed templates return None.
    assert (
        _LightweightGridObjective._extract_uniform_scan_template(
            nodes_f,
            torch.tensor([1, 3], dtype=torch.int32),
            gens,
            2,
            2,
            is_backward=False,
        )
        is None
    )
    assert (
        _LightweightGridObjective._extract_uniform_scan_template(
            torch.tensor([1, 2, 1, 2], dtype=torch.int32),
            scans_f,
            gens,
            2,
            2,
            is_backward=False,
        )
        is None
    )
    assert (
        _LightweightGridObjective._extract_uniform_scan_template(
            nodes_f,
            scans_f,
            torch.tensor([[0, 0]], dtype=torch.int32),
            2,
            2,
            is_backward=False,
        )
        is None
    )

    # _freed_dofs pads short poses onto an unused bond DOF slot.
    dof_mask = torch.tensor(
        [[True, False, False], [True, True, False], [False, False, False]],
        dtype=torch.bool,
    )
    graph_stub = SimpleNamespace(
        dof_mask=dof_mask,
        forest=SimpleNamespace(
            id=torch.tensor([0, 4, 5], dtype=torch.int32),
            doftype=torch.tensor(
                [int(NodeType.jump), int(NodeType.bond), int(NodeType.bond)],
                dtype=torch.int32,
            ),
        ),
    )
    pose_stub = SimpleNamespace(n_poses=2, max_n_pose_atoms=4)
    flat, width = _LightweightGridObjective._freed_dofs(graph_stub, pose_stub)
    assert flat.numel() == 4 and width == 2 and int(flat[1]) == 5

    # Missing bond node raises ValueError when padding is required.
    graph_stub.forest.doftype = torch.full((3,), int(NodeType.jump), dtype=torch.int32)
    with pytest.raises(ValueError, match="no bond node"):
        _LightweightGridObjective._freed_dofs(graph_stub, pose_stub)
