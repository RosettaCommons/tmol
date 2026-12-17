import pytest
import torch

import tmol
from tests.scientific.pose import ragged_ubiquitin
from tmol import PackedBlockTypes, PoseStackBuilder
from tmol.io._canonical_ordering import (
    _default_canonical_ordering,
    _default_packed_block_types,
    _canonical_form_from_pdb,
)
from tmol.io._pose_stack_construction import _pose_stack_from_canonical_form


@pytest.fixture
def ubq_40_60_pose_stack(ubq_pdb, torch_device):
    return ragged_ubiquitin(tmol, ubq_pdb, torch_device)


@pytest.fixture
def fresh_default_packed_block_types(fresh_default_restype_set, torch_device):
    return PackedBlockTypes.from_restype_list(
        fresh_default_restype_set.chem_db,
        fresh_default_restype_set,
        fresh_default_restype_set.residue_types,
        device=torch_device,
    )


@pytest.fixture
def stack_of_two_six_res_ubqs(ubq_pdb, torch_device):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(
        co, ubq_pdb, torch_device, residue_start=0, residue_end=6
    )

    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)
    return PoseStackBuilder.from_poses([pose_stack, pose_stack], device=torch_device)


@pytest.fixture
def stack_of_two_six_res_ubqs_no_term(ubq_pdb, torch_device):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)
    canonical_form = _canonical_form_from_pdb(
        co, ubq_pdb, torch_device, residue_start=1, residue_end=7
    )

    canonical_form.res_not_connected = torch.zeros(
        (1, 6, 2), dtype=torch.bool, device=torch_device
    )
    canonical_form.res_not_connected[0, 0, 0] = True  # simplest test case: not N-term
    canonical_form.res_not_connected[0, 5, 1] = True  # simplest test case: not C-term
    pose_stack = _pose_stack_from_canonical_form(co, pbt, *canonical_form)
    return PoseStackBuilder.from_poses([pose_stack, pose_stack], device=torch_device)


@pytest.fixture
def distinct_pose_stacks(systems_bysize, torch_device):
    import tmol
    from tests.scientific.pose import distinct_proteins

    return distinct_proteins(tmol, systems_bysize, torch_device)


@pytest.fixture
def stack_of_distinct_poses(distinct_pose_stacks, torch_device):
    """Jagged PoseStack of the three unrelated proteins in distinct_pose_stacks."""
    return PoseStackBuilder.from_poses(distinct_pose_stacks, device=torch_device)


@pytest.fixture
def jagged_stack_of_465_res_ubqs(ubq_pdb, torch_device):
    co = _default_canonical_ordering()
    pbt = _default_packed_block_types(torch_device)

    def pose_stack_of_nres(nres):
        canonical_form = _canonical_form_from_pdb(
            co, ubq_pdb, torch_device, residue_start=0, residue_end=nres
        )
        return _pose_stack_from_canonical_form(co, pbt, *canonical_form)

    return PoseStackBuilder.from_poses(
        [pose_stack_of_nres(x) for x in [4, 6, 5]], device=torch_device
    )
