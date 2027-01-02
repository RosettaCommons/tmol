"""Shared conformer placement and exact scoring of ligand shortlists."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from tmol_core.runtime import Array, backend_for_array, to_numpy

if TYPE_CHECKING:
    from tmol_core._native import Host
    from tmol_core.database import ParameterDatabase
    from tmol_core.io._host import HostPose
    from tmol_core.pose.pose_stack import PoseStack


def unit_quaternions(xp, uniforms, *, w_first=True):
    """Shoemake uniform random unit quaternions on SO(3)."""
    u1, u2, u3 = uniforms
    u2, u3 = 2 * math.pi * u2, 2 * math.pi * u3
    r, s = xp.sqrt(1 - u1), xp.sqrt(u1)
    q = (r * xp.sin(u2), r * xp.cos(u2), s * xp.sin(u3), s * xp.cos(u3))
    return xp.stack((q[3], *q[:3]) if w_first else q, 1)


def rotation_matrices(xp, components):
    """Build Rosetta's column-vector rotation matrix from (w, x, y, z)."""
    w, x, y, z = components
    r0 = (1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w))
    r1 = (2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w))
    r2 = (2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y))
    return xp.stack((*r0, *r1, *r2), -1).reshape((*w.shape, 3, 3))


def eager_loop(test, step, state):
    while test(state):
        state = step(state)
    return state


def diverse_indices(xp, while_loop, coords, count, threshold, distance_to=None):
    """Greedily retain RMS niches in energy order, then fill with rejected poses."""
    rank = xp.arange(coords.shape[0], device=getattr(coords, "device", None))
    empty = xp.zeros_like(rank, dtype=xp.bool)

    def test(state):
        _, blocked, n = state
        return (n < count) & (~blocked).any()

    def step(state):
        kept, blocked, n = state
        i = xp.argmin(xp.where(blocked, coords.shape[0], rank))
        if distance_to is None:
            delta = coords - coords[i]
            distance = xp.sqrt((delta * delta).sum(axis=(1, 2)))
        else:
            distance = distance_to(i)
        rms = distance / math.sqrt(coords.shape[1])
        chosen = rank == i
        return kept | chosen, blocked | chosen | ~(rms >= threshold), n + 1

    kept, _, _ = while_loop(test, step, (empty, empty, 0))
    return xp.argsort(~kept, stable=True)[:count]


def _check_array(runtime, reference, array):
    if runtime is np:
        if not isinstance(array, np.ndarray):
            raise TypeError("expected a NumPy array")
    elif not runtime.is_array(array) or (
        not runtime.is_tracer(array) and array.device != reference.device
    ):
        raise ValueError("docking arrays must share a frontend and device")


@dataclass(frozen=True)
class LigandAlignment:
    """Ranked ligand placements with their source conformers and transforms."""

    coordinates: Array
    energies: Array
    candidate_indices: Array
    rotations: Array
    centroids: Array
    _n_conformers: int = field(default=1, kw_only=True, repr=False)

    @property
    def conformer_indices(self) -> Array:
        """Row in the input library that supplied each rigid placement."""
        return self.candidate_indices % self._n_conformers

    def rescore(self, scorer: Callable[[Array], Array]) -> LigandAlignment:
        """Stably rerank placements and their transforms with a batched scorer."""
        energy = scorer(self.coordinates)
        if energy.shape != self.energies.shape:
            raise ValueError("scorer must return one energy per placement")
        runtime = (
            np
            if isinstance(self.coordinates, np.ndarray)
            else backend_for_array(self.coordinates)
        )
        _check_array(runtime, self.coordinates, energy)
        if not runtime.isfinite(energy).all():
            raise ValueError("nonfinite rigid placement energy")
        order = runtime.argsort(energy, stable=True)
        return replace(
            self,
            coordinates=self.coordinates[order],
            energies=energy[order],
            candidate_indices=self.candidate_indices[order],
            rotations=self.rotations[order],
            centroids=self.centroids[order],
        )


class ExactLigandScorer:
    """Score fixed-topology ligand placements with the full beta2016 complex.

    Prepare once for a fixed number of placements. Receptor coordinates and
    connectivity are held fixed. Only the ligand's Cartesian gradient is returned.
    NumPy poses run on the host. Tensor poses stay on their original device.
    """

    def __init__(
        self,
        pose_stack: PoseStack | HostPose,
        param_db: ParameterDatabase,
        *,
        n_placements: int = 1,
        ligand_name3: str = "LG1",
        host: Host | None = None,
        offload: bool | None = None,
    ) -> None:
        from tmol_core.pose.pose_stack import _CORE_ARRAYS
        from tmol_core.scoring.grid import ligand_block_slice
        from tmol_core.scoring.plan import use_native_metal

        if (
            isinstance(n_placements, bool)
            or not isinstance(n_placements, (int, np.integer))
            or n_placements < 1
        ):
            raise ValueError("n_placements must be a positive integer")
        block, _, self._atoms = ligand_block_slice(pose_stack, ligand_name3)
        if offload is None:
            # Only one block moves per pose, independent of receptor size.
            offload = use_native_metal(None, (n_placements, 1))
        movable = np.zeros((n_placements, pose_stack.block_type_ind.shape[1]), np.int32)
        movable[:, block] = 1
        if isinstance(pose_stack.coords, np.ndarray):
            from tmol_core._native import CpuPlan, Host
            from tmol_core.scoring._host import prepare_score

            host = Host() if host is None else host
            batch = replace(
                pose_stack,
                **{
                    key: np.repeat(getattr(pose_stack, key), n_placements, axis=0)
                    for key in _CORE_ARRAYS
                },
            )
            prepared = prepare_score(
                batch, param_db, host, offload=offload, movable_blocks=movable
            )
            self._runtime = np
            self._score = CpuPlan(host, prepared)
            self._score_grad = self._score.value_and_grad
        else:
            from tmol_core.backend import get_backend
            from tmol_core.pose.block_selection import repeat_pose_stack

            if host is not None:
                raise ValueError("host is only used for NumPy poses")
            self._runtime = backend_for_array(pose_stack.coords)
            api = get_backend(self._runtime.name)
            batch = repeat_pose_stack(pose_stack, n_placements)
            # The fixed receptor contribution has no coordinate gradient.
            batch.coords = self._runtime.detach(batch.coords)
            sf = api.beta2016_score_function(
                param_db=param_db, device=batch.device, offload=offload
            )
            self._score = sf.render_whole_pose_scoring_module(
                batch, movable_blocks=movable
            )
            self._score_grad = partial(api.score_and_grad, self._score)
        self._reference = batch.coords
        self._shape = (n_placements, self._atoms.stop - self._atoms.start, 3)

    def _complex(self, coords):
        ref, b = self._reference, self._runtime
        _check_array(b, ref, coords)
        if coords.shape != self._shape or coords.dtype != ref.dtype:
            raise ValueError(
                f"expected {ref.dtype} ligand coordinates of shape {self._shape}"
            )
        if b is np:
            out = ref.copy()
            out[:, self._atoms] = coords
            return out
        return b.scatter_set(ref, (slice(None), self._atoms), coords)

    def __call__(self, coords: Array) -> Array:
        """Return full complex energies, one per placement."""
        return self._score(self._complex(coords))

    def value_and_grad(self, coords: Array) -> tuple[Array, Array]:
        """Return complex energies and derivatives with respect to ligand coordinates."""
        energies, gradients = self._score_grad(self._complex(coords))
        ligand = gradients[:, self._atoms]
        # A small view would otherwise retain gradients for the entire receptor.
        return energies, (
            ligand.copy() if self._runtime is np else self._runtime.clone(ligand)
        )


@dataclass(frozen=True, kw_only=True)
class LigandAligner:
    """Sample and rank rigid placements of one or more ligand conformers."""

    n_candidates: int = 4000
    cluster_rmsd: float = 2.0
    diversity_pool_size: int = 512
    score_batch_size: int = 4096

    _xp = np

    def dock(
        self,
        ligand_coords: Array,
        scorer: Callable[[Array], Array],
        heavy_atom_indices: Array,
        *,
        pocket_bounds: Array | None = None,
        n_placements: int = 1,
        seed: int = 0,
    ) -> LigandAlignment:
        """Rank rigid placements of [atom, 3] or [conformer, atom, 3] inputs.

        Candidates cycle through conformers in input order within one total
        budget. Each rotation is about the heavy-atom centroid. Explicit bounds
        are shared, otherwise each conformer uses its own grid-interior bounds.
        The scorer returns one energy per placement. Torsions stay fixed.
        """
        xp = self._xp
        if ligand_coords.ndim not in (2, 3) or ligand_coords.shape[-1] != 3:
            raise ValueError(
                "ligand_coords must have shape [atom, 3] or [conformer, atom, 3]"
            )
        if ligand_coords.ndim == 3:
            if not 0 < len(ligand_coords) <= self.n_candidates:
                raise ValueError("conformer count must be between 1 and n_candidates")
            if len(ligand_coords) == 1:
                ligand_coords = ligand_coords[0]
        if ligand_coords.dtype not in (xp.float32, xp.float64):
            raise TypeError("ligand_coords must be float32 or float64")
        if not 0 < n_placements <= self.n_candidates:
            raise ValueError("n_placements must be between 1 and n_candidates")
        if self.score_batch_size <= 0 or self.diversity_pool_size <= 0:
            raise ValueError(
                "score_batch_size and diversity_pool_size must be positive"
            )
        if not math.isfinite(self.cluster_rmsd) or self.cluster_rmsd < 0:
            raise ValueError("cluster_rmsd must be finite and nonnegative")
        indices = to_numpy(heavy_atom_indices)
        if (
            indices.ndim != 1
            or not len(indices)
            or indices.dtype.kind not in "iu"
            or indices.min() < 0
            or indices.max() >= ligand_coords.shape[-2]
            or np.unique(indices).size != indices.size
        ):
            raise ValueError("heavy_atom_indices must be distinct valid ligand indices")
        device, dtype = ligand_coords.device, ligand_coords.dtype
        heavy = xp.asarray(indices.astype(np.int64, copy=False), device=device)
        center = ligand_coords[..., heavy, :].mean(axis=-2)
        centered = ligand_coords - center[..., None, :]
        if pocket_bounds is None:
            geometry = getattr(scorer, "geometry", None)
            if geometry is None:
                raise ValueError(
                    "pocket_bounds are required for a scorer without a grid"
                )
            bounds = self._grid_bounds(geometry, centered)
        else:
            corners = to_numpy(pocket_bounds)
            if corners.shape != (2, 3) or not (
                np.isfinite(corners).all() and (corners[1] >= corners[0]).all()
            ):
                raise ValueError(
                    "pocket_bounds must contain ordered finite XYZ corners"
                )
            bounds = xp.asarray(corners, dtype=dtype, device=device)

        # The same seed gives the same candidate transforms in every frontend.
        rng = np.random.default_rng(seed)
        positions = rng.random((self.n_candidates, 3))
        q = unit_quaternions(np, rng.random((self.n_candidates, 3)).T)
        rotations = rotation_matrices(np, q.T)
        candidates = self._preselect(
            centered,
            bounds,
            xp.asarray(positions, dtype=dtype, device=device),
            xp.asarray(rotations, dtype=dtype, device=device),
            scorer,
            self._pool_size(n_placements),
        )
        result = self._rank(centered, heavy, n_placements, candidates)
        if not xp.isfinite(result.energies).all():
            raise ValueError("nonfinite rigid placement energy")
        return result

    def _grid_bounds(self, geometry, centered):
        xp = self._xp
        options = dict(dtype=centered.dtype, device=centered.device)
        origin = xp.asarray(geometry.origin, **options)
        shape = xp.asarray(geometry.dims, **options)
        grid_max = origin + (shape - 1) * geometry.voxel_spacing
        radii = xp.linalg.vector_norm(centered, axis=-1)
        radius = xp.amax(radii, axis=-1)[..., None]
        lower, upper = origin + radius, grid_max - radius
        center = 0.5 * (origin + grid_max)
        invalid = lower > upper
        return xp.stack(
            (xp.where(invalid, center, lower), xp.where(invalid, center, upper))
        )

    def _place(self, centered, centroids, rotations, indices):
        if centered.ndim == 2:
            xyz = self._xp.einsum("ae,mde->mad", centered, rotations)
        else:
            # Gather only this scoring batch, never a library x candidate product.
            conformers = centered[indices % len(centered)]
            xyz = conformers @ rotations.swapaxes(1, 2)
        return xyz + centroids[:, None]

    def _pool_size(self, count):
        if count == 1:
            return count
        return min(self.n_candidates, max(count, self.diversity_pool_size))

    def _preselect(self, centered, bounds, unit_positions, rotations, score, count):
        xp = self._xp
        lower, extent = bounds[0], bounds[1] - bounds[0]
        if bounds.ndim == 3:
            rows = xp.arange(self.n_candidates, device=unit_positions.device) % len(
                centered
            )
            lower, extent = lower[rows], extent[rows]
        centers = lower + unit_positions * extent
        selected = best = None
        for start in range(0, self.n_candidates, self.score_batch_size):
            end = min(start + self.score_batch_size, self.n_candidates)
            indices = xp.arange(start, end, device=centers.device)
            placed = self._place(
                centered, centers[start:end], rotations[start:end], indices
            )
            energies = score(placed)
            if energies.shape != (end - start,):
                raise ValueError("scorer must return one energy per placement")
            if selected is not None:
                energies = xp.concatenate((best, energies))
                indices = xp.concatenate((selected, indices))
            keep = xp.argsort(energies, stable=True)[:count]
            selected, best = indices[keep], energies[keep]
        if selected is None:
            raise RuntimeError("aligner candidate sampling produced no placements")
        return centers[selected], rotations[selected], best, selected

    def _select(self, energies, heavy, count):
        return diverse_indices(np, eager_loop, heavy, count, self.cluster_rmsd)

    def _rank(self, centered, heavy, count, candidates):
        centers, rotations, energies, indices = candidates
        placed = self._place(centered, centers, rotations, indices)
        if count == 1:
            selected = slice(count)
        else:
            selected = self._select(energies, placed[:, heavy], count)
            selected = selected[self._xp.argsort(energies[selected], stable=True)]
        return LigandAlignment(
            coordinates=placed[selected],
            energies=energies[selected],
            candidate_indices=indices[selected],
            rotations=rotations[selected],
            centroids=centers[selected],
            _n_conformers=len(centered) if centered.ndim == 3 else 1,
        )
