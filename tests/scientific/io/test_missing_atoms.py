"""Leaf construction from observed coordinates and terminal chi siblings."""

import numpy as np
import pytest

from tmol_core.runtime import to_numpy
from .hydrogens import build_small_component, small_component


@pytest.mark.parametrize("smiles", ["[H]N=O", "[H]C#N", "O"])
def test_declared_small_component_hydrogens(backend, device, smiles):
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
            # still not a leaf: only buildable when the sibling is present
            assert not bt.leaf_atom_ann.is_leaf[x]
    for base_name, pair in expected.items():
        assert pair in found[base_name]
    # atoms that are true parents (PHE CD1, ARG's chi4 atom CZ) or have no
    # sibling (MET CE) are never given one; ARG NH1/NH2 are ordinary leaves
    # (D-amino acids share the chemistry and so get the annotation as well)
    assert set(found) == set(expected) | {"D" + name for name in expected}
