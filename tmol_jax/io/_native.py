"""Framework execution of common canonical selection and missing-atom kernels."""

from functools import partial

import jax
import numpy as np

from tmol_jax._compilation import jit_without_autotuning
from tmol_jax._ffi import stage

_S = jax.ShapeDtypeStruct


@partial(jit_without_autotuning, static_argnames=("backward",))
def _leaf_stage(coords, metadata, dihedrals, weights=None, *, backward=False):
    return stage(
        (coords, *metadata, dihedrals, *((weights,) if backward else ())),
        "tmol_leaf_atoms",
        _S(coords.shape, coords.dtype),
        backward,
    )


@jax.custom_vjp
def _generate_leaf_atoms(coords, metadata, dihedrals):
    return _leaf_stage(coords, metadata, dihedrals)


_generate_leaf_atoms.defvjp(
    lambda c, m, d: (_generate_leaf_atoms(c, m, d), (c, m, d)),
    lambda s, w: (_leaf_stage(*s, w, backward=True), None, None),
)


def generate_leaf_atoms(coords, metadata, dihedrals=None):
    if dihedrals is None:
        dihedrals = jax.numpy.empty((0, 0), dtype=coords.dtype)
    return _generate_leaf_atoms(coords, metadata, dihedrals)


@jit_without_autotuning
def histidine_state(*args):
    p, r, n, _ = args[0].shape
    return stage(
        args,
        "tmol_histidine",
        (_S((p, r), np.int32), _S((p, r, n, 8), np.uint8), _S((p, r, 8), np.uint8)),
        0,
    )


@jit_without_autotuning
def histidine_coordinates(coords, types, variants, poses, residues, present, atoms):
    variants, mapping, _ = histidine_state(
        coords, types, variants, poses, residues, present, atoms
    )
    idx = jax.lax.bitcast_convert_type(mapping[..., :4], np.int32)
    return (
        variants,
        jax.numpy.take_along_axis(coords, idx[..., None], axis=2),
        jax.numpy.take_along_axis(present, idx, axis=2),
    )
