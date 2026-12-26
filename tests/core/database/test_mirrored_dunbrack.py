"""Regression tests for mirrored Dunbrack rotamer table reflection."""

from __future__ import annotations

import attr
import numpy as np

from tmol_core.database.mirrored_dunbrack import _mirror_rotameric_data, _reflect


@attr.s(auto_attribs=True)
class _ZeroBackboneRotamerData:
    backbone_dihedral_start: np.ndarray
    backbone_dihedral_step: np.ndarray
    rotamers: np.ndarray
    rotamer_probabilities: np.ndarray
    rotamer_means: np.ndarray
    rotamer_stdvs: np.ndarray
    prob_sorted_rot_inds: np.ndarray
    rotamer_alias: np.ndarray
    backbone_is_mirrored: bool = False
    backbone_source_start: np.ndarray | None = None


def test_mirror_rotameric_data_zero_backbone_axes_preserves_readonly_source():
    """Mirroring tables with no backbone axes never mutates or fails on read-only inputs."""
    means = np.array([[10.0, -20.0]], dtype=np.float32)
    probs = np.array([[0.5]], dtype=np.float32)
    stdvs = np.array([[1.0, 2.0]], dtype=np.float32)
    rots = np.array([[1, 2]], dtype=np.int32)
    psri = np.array([0], dtype=np.int32)
    alias = np.empty((0, 4), dtype=np.int32)
    for arr in (means, probs, stdvs, rots, psri, alias):
        arr.setflags(write=False)

    assert _reflect(means, (), np.empty((0,)), np.empty((0,))) is not means

    src = _ZeroBackboneRotamerData(
        backbone_dihedral_start=np.empty((0,), dtype=np.float32),
        backbone_dihedral_step=np.empty((0,), dtype=np.float32),
        rotamers=rots,
        rotamer_probabilities=probs,
        rotamer_means=means,
        rotamer_stdvs=stdvs,
        prob_sorted_rot_inds=psri,
        rotamer_alias=alias,
    )
    mirrored = _mirror_rotameric_data(src)
    np.testing.assert_array_equal(
        src.rotamer_means, np.array([[10.0, -20.0]], dtype=np.float32)
    )
    np.testing.assert_array_equal(
        mirrored.rotamer_means, np.array([[-10.0, 20.0]], dtype=np.float32)
    )
    assert mirrored.rotamer_means is not src.rotamer_means
    assert mirrored.rotamer_probabilities is not src.rotamer_probabilities
    assert mirrored.rotamer_stdvs is not src.rotamer_stdvs
    assert mirrored.rotamer_alias is not src.rotamer_alias
