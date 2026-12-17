"""Structure I/O fixtures for both frontends."""

from functools import partial

import pytest


@pytest.fixture
def build_pose(api, device):
    """Build from an AtomArray without optimizing the supplied hydrogens."""
    return partial(
        api.pose_stack_from_atom_array, device=device, optimize_hydrogens=False
    )


@pytest.fixture
def build_context(api, device):
    """Prepare a reusable context on the same device as build_pose."""
    return partial(api.io.build_context_from_atom_array, device=device)


@pytest.fixture
def canonical_defaults(backend):
    if backend.framework == "torch":
        from tmol.io._canonical import (
            _default_canonical_ordering,
            _default_packed_block_types,
        )

        return _default_canonical_ordering, _default_packed_block_types
    from tmol_jax.io.structure import (
        default_canonical_ordering,
        default_packed_block_types,
    )

    return default_canonical_ordering, default_packed_block_types
