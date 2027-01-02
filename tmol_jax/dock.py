"""Ligand placement using JAX arrays and the shared search policy."""

from functools import partial

import jax
import jax.numpy as jnp

from tmol_core.dock import (
    ExactLigandScorer,
    LigandAligner as _LigandAligner,
    LigandAlignment,
    LigandTorsions as _LigandTorsions,
    diverse_indices,
)


@partial(jax.jit, static_argnames=("count",))
def _select(heavy, count, threshold):
    return diverse_indices(jnp, jax.lax.while_loop, heavy, count, threshold)


class LigandTorsions(_LigandTorsions):
    """Apply ligand bond rotations without TF32 truncation on CUDA."""

    __call__ = jax.default_matmul_precision("highest")(_LigandTorsions.__call__)


class LigandAligner(_LigandAligner):
    """Sample rigid ligand poses and select diverse low-energy placements on device."""

    _xp = jnp
    # TF32 truncation of the rotation matrix can change the selected poses.
    _place = jax.default_matmul_precision("highest")(_LigandAligner._place)

    def _select(self, energies, heavy, count):
        return _select(heavy, count, self.cluster_rmsd)


__all__ = ["ExactLigandScorer", "LigandAligner", "LigandAlignment", "LigandTorsions"]
