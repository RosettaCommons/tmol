"""Structure I/O fixtures for both frontends."""

from functools import partial
from types import SimpleNamespace

import pytest

from tmol_core.runtime import get_runtime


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


@pytest.fixture
def complete_sidechains(backend, monkeypatch):
    """Run each frontend's input packing entry point with the same samplers."""
    if backend.framework == "torch":
        from tmol.pack import _pack_rotamers as packing
    else:
        from tmol_jax import pack as packing
        from tmol_jax.io.pose_stack_construction import complete_input

    def build(pose, score, dunbrack, missing, *, optimize=True, na=None, pack=None):
        if pack is not None:
            monkeypatch.setattr(packing, "pack_rotamers", pack)
        options = dict(optimize_hydrogens=optimize, flip_NHQ=False, seed=0)
        if backend.framework == "torch":
            return packing._build_missing_sidechains(
                pose, score, dunbrack, missing, na_sampler=na, **options
            )
        context = SimpleNamespace(
            _packing_score_function=score,
            _opth_score_function=score,
            _dunbrack_sampler=dunbrack,
            _na_sampler=na,
        )
        return complete_input(pose, missing, context, **options)

    return build


@pytest.fixture
def completion_inputs(api, device, default_database):
    return (
        api.beta2016_score_function(device=device),
        get_runtime().dunbrack_sampler(default_database, device=device),
    )
