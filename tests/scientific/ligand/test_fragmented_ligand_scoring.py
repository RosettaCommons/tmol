"""Validate user-defined ligand fragments through each public frontend."""

import biotite.structure as struc
import numpy as np
import pytest

from tests.scientific.ligand.fragments import (
    annotate_at_bridge,
    build_complex,
    build_fragmented,
    load_fixture,
)
from tests.scientific.ligand.interface import LIGAND_RES_NAME
from tmol_core.ligand import FRAGMENT_ID_ANNOTATION, LigandPreparationError
from tmol_core.runtime import to_numpy


def test_fragment_definition_connections_icoors_and_mapping(device):
    pose, _, mapping = build_fragmented(device)

    blocks = sorted(e.block_ind for e in mapping.entries if e.pose_ind == 0)
    a, b = blocks
    types = pose.packed_block_types.active_block_types
    fragments = [types[int(pose.block_type_ind[0, i])] for i in blocks]
    assert sorted(bt.name for bt in fragments) == ["LG1.1", "LG1.2"]
    connections = to_numpy(pose.inter_residue_connections[0])
    for block, partner, block_type in zip(blocks, (b, a), fragments):
        assert np.flatnonzero(connections[block, :, 0] == partner).tolist() == [0]
        assert tuple(connections[block, 0]) == (partner, 0)
        assert block_type.connections[0].name.startswith("conn_")
        connection_names = {connection.name for connection in block_type.connections}
        icoor_names = {icoor.name for icoor in block_type.icoors}
        assert block_type.is_ligand_fragment
        assert not block_type.hydrogens_regenerated
        assert connection_names <= icoor_names


def test_fragmentation_uses_ligand_already_in_parameter_database(api, device):
    structure, params_path, preparation = load_fixture()
    _, whole_context, _ = build_complex(structure, params_path, device)
    annotated = annotate_at_bridge(structure, preparation)

    pose = api.pose_stack_from_atom_array(
        annotated,
        device=device,
        param_db=whole_context.parameter_database,
        prepare_ligands=True,
        optimize_hydrogens=False,
    )

    pbt = pose.packed_block_types
    frag_names = sorted(
        pbt.active_block_types[int(pose.block_type_ind[e.pose_ind, e.block_ind])].name
        for e in pose.split_block_mapping.entries
        if e.pose_ind == 0
    )
    assert frag_names == ["LG1.1", "LG1.2"]


def test_fragment_interactions_validate_inputs(api, backend, device):
    pose, _, mapping = build_fragmented(device)

    with pytest.raises(TypeError, match="boolean"):
        api.calculate_fragment_interactions(
            pose,
            backend.xp.zeros_like(pose.block_type_ind),
            sfxn=None,
        )

    partner_mask = to_numpy(pose.block_type_ind) >= 0
    for entry in mapping.entries:
        partner_mask[entry.pose_ind, entry.block_ind] = False
    with pytest.raises(ValueError, match="sfxn is required"):
        api.calculate_fragment_interactions(
            pose,
            backend.array(partner_mask),
            sfxn=None,
        )


def test_duplicate_ligand_names_require_same_fragment_layout(api):
    structure, params_path, preparation = load_fixture()
    annotated = annotate_at_bridge(structure, preparation)
    ligand = annotated[annotated.res_name == LIGAND_RES_NAME]
    duplicate = ligand.copy()
    duplicate.res_id[:] = ligand.res_id[0] + 1
    duplicate.tmol_fragment_id[:] = 3 - duplicate.tmol_fragment_id

    with pytest.raises(LigandPreparationError, match="same name"):
        api.ligand.prepare_ligands(
            ligand + duplicate,
            params_files=[str(params_path)],
            return_fragment_definitions=True,
        )


def test_prepare_ligands_rejects_too_small_fragment(api):
    structure, params_path, _ = load_fixture("egfr")
    annotated = structure.copy()
    ligand_mask = annotated.res_name == LIGAND_RES_NAME
    fragment_ids = np.zeros(annotated.array_length(), dtype=np.int32)
    fragment_ids[ligand_mask] = 2
    fragment_ids[ligand_mask & np.isin(annotated.atom_name, ["C1", "C2", "H1"])] = 1
    annotated.set_annotation(FRAGMENT_ID_ANNOTATION, fragment_ids)

    with pytest.raises(
        LigandPreparationError,
        match=f"invalid {FRAGMENT_ID_ANNOTATION} annotation.*at least 3 heavy atoms",
    ):
        api.ligand.prepare_ligands(
            annotated,
            params_files=[str(params_path)],
            return_fragment_definitions=True,
        )


def test_prepare_ligands_rejects_unassigned_fragment_atoms_public_path(api):
    structure, params_path, _ = load_fixture("egfr")
    annotated = structure.copy()
    ligand_mask = annotated.res_name == LIGAND_RES_NAME
    fragment_ids = np.zeros(annotated.array_length(), dtype=np.int32)
    fragment_ids[ligand_mask] = 1
    fragment_ids[ligand_mask & np.isin(annotated.atom_name, ["C1", "C2", "C3"])] = 2
    fragment_ids[ligand_mask & (annotated.atom_name == "H1")] = 0
    annotated.set_annotation(FRAGMENT_ID_ANNOTATION, fragment_ids)

    with pytest.raises(
        LigandPreparationError,
        match=f"invalid {FRAGMENT_ID_ANNOTATION} annotation.*positive",
    ):
        api.ligand.prepare_ligands(
            annotated,
            params_files=[str(params_path)],
            return_fragment_definitions=True,
        )


def test_fragment_mapping_is_stable_for_atom_array_stack(api, device):
    structure, params_path, preparation = load_fixture()
    annotated = annotate_at_bridge(structure, preparation)
    _, context, _ = build_complex(annotated, params_path, device)
    stack = struc.stack([annotated, annotated])
    pose = api.pose_stack_from_atom_array(
        stack,
        device=device,
        context=context,
        optimize_hydrogens=False,
    )
    mapping = pose.split_block_mapping
    assert pose.n_poses == 2
    assert len(mapping.entries) == 4  # 2 poses × 2 fragments
    # Each distinct fragment block index appears in both poses
    pose0_block_inds = {e.block_ind for e in mapping.entries if e.pose_ind == 0}
    assert len(pose0_block_inds) == 2
    for block_ind in pose0_block_inds:
        assert {e.pose_ind for e in mapping.entries if e.block_ind == block_ind} == {
            0,
            1,
        }
    assert pose.clone().split_block_mapping is mapping
    split_mapping = pose.split(1).split_block_mapping
    assert len(split_mapping.entries) == 2
    assert {e.pose_ind for e in split_mapping.entries} == {0}
    assert len({e.block_ind for e in split_mapping.entries}) == 2
