"""Structure I/O fixtures for both frontends."""

from functools import partial

import pytest


@pytest.fixture
def build_pose(api, device):
    """Build from an AtomArray without optimizing the supplied hydrogens."""
    return partial(
        api.pose_stack_from_atom_array, device=device, optimize_hydrogens=False
    )
