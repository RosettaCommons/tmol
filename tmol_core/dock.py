"""Shared conformer placement and exact scoring of ligand shortlists."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING

import numpy as np

from tmol_core.kinematics.chemical import _connected_components_uf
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


def _check_count(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _local_torsion_atoms(bt, idx):
    uaids, name = bt.ordered_torsions[idx], bt.torsions[idx].name
    if any(int(u[1]) != -1 for u in uaids):
        raise ValueError(
            f"torsion {name!r} reaches another block; docking torsions must be block-local"
        )
    atoms = tuple(int(u[0]) for u in uaids)
    if any(a < 0 for a in atoms):
        raise ValueError(f"torsion {name!r} contains an unresolved atom")
    return atoms


def _sidechain_end_local_atoms(bt, torsion_atoms):
    """Chemical component beyond the central bond, empty if the bond closes a ring."""
    _, b, c, d = torsion_atoms
    cut = (min(b, c), max(b, c))
    edges = ((i, j) for i, j in bt.bond_indices.tolist() if i < j and (i, j) != cut)
    _, r = _connected_components_uf(edges, bt.n_atoms)
    return set() if r[b] == r[d] else {i for i, x in enumerate(r) if x == r[d]}


def _ligand_axes(bt, requests):
    """Orient intact chemical components away from the ligand jump atom."""
    if _connected_components_uf(bt.bond_indices.tolist(), bt.n_atoms)[0] != 1:
        raise ValueError("ligand torsions require a connected ligand")
    axes = np.empty((len(requests), 2), dtype=np.intp)
    moving = np.zeros((len(requests), bt.n_atoms), dtype=bool)
    seen = set()
    for i, (_, _, idx, name) in enumerate(requests):
        atoms = _local_torsion_atoms(bt, idx)
        a, b, c, _ = atoms
        component = _sidechain_end_local_atoms(bt, atoms)
        if len(set(atoms)) != 4 or c not in component or a in component:
            raise ValueError(
                f"torsion {name!r} does not separate two ligand components"
            )
        if bt.default_jump_connection_atom_index in component:
            component = set(range(bt.n_atoms)) - component
            b, c = c, b
        if (b, c) in seen:
            raise ValueError(f"duplicate ligand torsion bond for {name!r}")
        seen.add((b, c))
        axes[i] = b, c
        moving[i, list(component - {c})] = True
    # Bond cuts rooted at the same atom are nested or disjoint. Sorting by
    # membership makes each moving set contiguous. Visit the smallest first
    # so every rotation axis stays at its reference position until used.
    order = np.argsort(moving.sum(axis=1), stable=True)
    permutation = np.lexsort(moving[order]) if len(order) else np.arange(bt.n_atoms)
    parts = []
    for i in order.tolist():
        ids = np.flatnonzero(moving[i, permutation])
        parts.append((i, slice(int(ids[0]), int(ids[-1]) + 1)))
    return axes, permutation, parts


class LigandTorsions:
    """Prepare named ligand rotations once for sampling or differentiable scoring.

    Angle columns follow ``names`` (by default all declared ligand torsions).
    Deltas are in radians relative to the reference pose. Each rotation moves
    the whole component opposite the ligand jump atom and keeps rings intact.
    """

    def __init__(
        self,
        pose_stack: PoseStack | HostPose,
        *,
        ligand_name3: str = "LG1",
        names: str | Sequence[str] | None = None,
    ) -> None:
        from tmol_core.pose.query import torsion_requests
        from tmol_core.scoring.grid import ligand_block_slice

        block, row, atoms = ligand_block_slice(pose_stack, ligand_name3)
        types = pose_stack.packed_block_types.active_block_types
        if types[row].properties.polymer.is_polymer or np.any(
            to_numpy(pose_stack.inter_residue_connections[0, block, :, 0]) >= 0
        ):
            raise ValueError("expected an unconnected nonpolymer ligand block")
        requests = torsion_requests(types, pose_stack.block_type_ind, 0, block, names)
        self.names = tuple(name for _, _, _, name in requests)
        axes, permutation, parts = _ligand_axes(types[row], requests)
        self._anchor = int(types[row].default_jump_connection_atom_index)
        reference = pose_stack.coords[0, atoms]
        xyz = to_numpy(reference).copy()
        if xyz.dtype not in (np.float32, np.float64) or not np.isfinite(xyz).all():
            raise ValueError("expected finite float32 or float64 ligand coordinates")
        pivots = xyz[axes[:, 1]]
        axis = pivots - xyz[axes[:, 0]]
        lengths = np.linalg.norm(axis, axis=1, keepdims=True)
        if np.any(lengths == 0):
            raise ValueError("ligand torsions require nonzero bond lengths")
        if isinstance(reference, np.ndarray):
            self._runtime = np
            self._array = np.asarray
        else:
            self._runtime = backend_for_array(reference)
            self._array = partial(self._runtime.from_numpy, device=reference.device)
        # Row-vector generators for Rodrigues rotations. Only the angles
        # change between batches, so prepare both matrix coefficients once.
        generator = np.cross((axis / lengths)[:, None], np.eye(3, dtype=xyz.dtype))
        self._generator = self._array(generator)
        self._squared = self._array(generator @ generator)
        self._xyz = self._array(xyz)
        relative = self._array(xyz[permutation] - pivots[:, None])
        self._parts = tuple((i, part, relative[i, part]) for i, part in parts)
        self._bonds = self._array(axes.astype(np.int32))
        self._order = self._array(permutation.astype(np.int32))
        self._restore = self._array(np.argsort(permutation).astype(np.int32))

    def sample_deltas(
        self, n_conformers: int, *, max_delta: float = math.pi, seed: int = 0
    ) -> Array:
        """Sample independent uniform angle changes in [-max_delta, max_delta]."""
        _check_count(n_conformers, "n_conformers")
        if not math.isfinite(max_delta) or not 0 <= max_delta <= math.pi:
            raise ValueError("max_delta must be in [0, pi] radians")
        angles = np.random.default_rng(seed).uniform(
            -max_delta, max_delta, (n_conformers, len(self.names))
        )
        return self._array(angles, dtype=self._xyz.dtype)

    def __call__(
        self, deltas: Array, *, placement: LigandAlignment | None = None
    ) -> Array:
        """Return [conformer, atom, 3] coordinates for [conformer, torsion] deltas.

        For a shortlist from this reference, pass one delta row per placement.
        The placement fixes the ligand jump atom and rigid orientation.
        """
        b, xyz = self._runtime, self._xyz
        _check_array(b, xyz, deltas)
        if (
            deltas.ndim != 2
            or deltas.shape[1] != len(self.names)
            or deltas.dtype != xyz.dtype
        ):
            raise ValueError(
                f"expected {xyz.dtype} deltas of shape [conformer, {len(self.names)}]"
            )
        if self.names:
            coords = self._rotate(deltas)
        else:
            # Keep the rigid limit differentiable with a zero-column Jacobian.
            coords = xyz + b.sum(deltas, axis=1)[:, None, None]
        if placement is None:
            return coords
        self._check_coords(placement.coordinates)
        if len(placement.coordinates) != len(deltas):
            raise ValueError("expected one torsion row per placement")
        origin = placement.coordinates[:, self._anchor, None]
        return origin + (coords - xyz[self._anchor]) @ placement.rotations.swapaxes(
            1, 2
        )

    def _rotate(self, deltas):
        b, xyz = self._runtime, self._xyz
        # Accumulate displacements to avoid repeated rounding of absolute
        # coordinates. The half-angle formula keeps 1 - cos(theta) accurate.
        sine = b.sin(deltas)[..., None, None]
        versine = (2 * b.sin(0.5 * deltas) ** 2)[..., None, None]
        change = (sine * self._generator + versine * self._squared).swapaxes(0, 1)
        offsets = b.zeros((len(deltas), *xyz.shape), dtype=xyz.dtype, device=xyz.device)
        for i, part, relative in self._parts:
            shifted = offsets[:, part]
            movement = (relative + shifted) @ change[i]
            if b is np or b.is_mutable:
                shifted += movement
            else:
                offsets = b.scatter_set(
                    offsets, (slice(None), part), shifted + movement
                )
        if b is np:
            ordered = np.take(offsets, self._restore, axis=1)
            ordered += xyz
            return ordered
        return xyz + offsets[:, self._restore]

    def _check_coords(self, array):
        _check_array(self._runtime, self._xyz, array)
        if array.dtype != self._xyz.dtype or array.shape[1:] != self._xyz.shape:
            raise ValueError("expected ligand coordinates matching the prepared ligand")

    def project_gradients(self, coordinates: Array, gradients: Array) -> Array:
        """Project Cartesian gradients onto the named rotations at fixed placement."""
        self._check_coords(coordinates)
        self._check_coords(gradients)
        if gradients.shape != coordinates.shape:
            raise ValueError("expected one Cartesian gradient per coordinate")
        b = self._runtime
        if not self.names:
            return b.zeros(
                (len(coordinates), 0), dtype=coordinates.dtype, device=self._xyz.device
            )
        # A unit change in angle moves each atom by axis x (position - pivot).
        bonds = coordinates[:, self._bonds]
        pivot = bonds[:, :, 1]
        axis = pivot - bonds[:, :, 0]
        axis = axis / b.sqrt(b.sum(axis * axis, axis=-1))[..., None]
        xyz, grad = coordinates[:, self._order], gradients[:, self._order]
        columns = [None] * len(self.names)
        for i, part, _ in self._parts:
            tangent = b.cross(axis[:, i, None], xyz[:, part] - pivot[:, i, None])
            columns[i] = b.sum(grad[:, part] * tangent, axis=(1, 2))
        return b.stack(columns, axis=1)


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

        _check_count(n_placements, "n_placements")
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
