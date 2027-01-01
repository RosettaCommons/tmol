"""Grid-guided rigid-body ligand placement for GA initialization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tmol.dock._diversity import select_diverse_low_energy

if TYPE_CHECKING:
    from tmol.dock.ga import LigandGeneLayout
    from tmol.dock.scoring_backend import GridBackend


def _seed_count(fraction, size):
    return min(int(math.floor(fraction * size)), size - 1)


def _centered_ligand(ligand, heavy):
    return ligand - ligand.index_select(0, heavy).mean(dim=0)


def _place(centered, centroids, rotations):
    return torch.einsum("ae,mde->mad", centered, rotations) + centroids[:, None]


@dataclass(frozen=True)
class LigandAlignment:
    """Diverse, energy-ranked placements of one fixed ligand conformer.

    Coordinates have shape ``[placement, ligand_atom, 3]``; energies and
    candidate indices have shape ``[placement]``.
    """

    coordinates: torch.Tensor
    energies: torch.Tensor
    candidate_indices: torch.Tensor
    rotations: torch.Tensor
    centroids: torch.Tensor


@dataclass(frozen=True, kw_only=True)
class LigandAligner:
    """Sample and rank fixed-conformer rigid placements against a receptor grid.

    Candidate centroids and uniform SO(3) rotations are sampled for one ligand,
    then scored and filtered for placement diversity.
    """

    n_candidates: int = 4000
    seed_fraction: float = 0.5
    cluster_rmsd: float = 2.0
    diversity_pool_size: int = 512
    score_batch_size: int = 4096

    def align(
        self,
        layout: "LigandGeneLayout",
        backend: "GridBackend",
        n_placements: int,
        pocket_bounds: torch.Tensor | None,
        generator: torch.Generator,
    ) -> LigandAlignment:
        """Return ``n_placements`` rigid placements of the reference ligand."""
        if n_placements > self.n_candidates:
            raise ValueError("n_placements cannot exceed n_candidates")
        template = layout.template.coords[0]
        ligand = (
            layout.template.block_coord_offset64[0, layout.docking_dofs.ligand_block]
            + layout.ligand_local_atoms[0]
        )
        heavy = layout.heavy_local_atoms[0]
        bounds = self._pocket_bounds(backend, template, ligand, heavy, pocket_bounds)
        preselect_count = min(
            self.n_candidates, max(n_placements, self.diversity_pool_size)
        )
        from tmol.dock.ga import _quaternion_rotation_matrix, _random_quaternions

        sampling = dict(dtype=bounds.dtype, device=bounds.device, generator=generator)
        positions = torch.rand((self.n_candidates, 3), **sampling)
        rotations = _quaternion_rotation_matrix(
            _random_quaternions(self.n_candidates, **sampling)
        )
        centers, rotations, energies, indices = self._score_and_preselect(
            backend,
            template,
            ligand,
            heavy,
            bounds,
            positions,
            rotations,
            preselect_count,
        )
        placed = _place(_centered_ligand(template[ligand], heavy), centers, rotations)

        selected, _ = select_diverse_low_energy(
            energies,
            placed.index_select(1, heavy),
            npool=n_placements,
            rmsdthreshold=self.cluster_rmsd,
        )
        selected = selected[torch.argsort(energies[selected], stable=True)]
        return LigandAlignment(
            coordinates=placed[selected],
            energies=energies[selected],
            candidate_indices=indices[selected],
            rotations=rotations[selected],
            centroids=centers[selected],
        )

    def seed_genes(
        self,
        layout: "LigandGeneLayout",
        backend: "GridBackend",
        random_genes: torch.Tensor,
        pocket_bounds: torch.Tensor | None,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Replace a fraction of a blind population with rigid aligner seeds."""
        if random_genes.shape != (layout.template.n_poses, layout.n_dof):
            raise ValueError("random genes do not match the gene layout")
        if random_genes.device != layout.template.device:
            raise ValueError("random genes and gene layout must share a device")
        if random_genes.dtype != layout.base_raw_dofs.dtype:
            raise ValueError("random genes and kinematic DOFs must share a dtype")
        npool = random_genes.shape[0]
        n_seeded = _seed_count(self.seed_fraction, npool)
        result = random_genes.clone()
        reference = layout.genes_from_pose_stack(layout.template)
        result[0] = reference[0]
        if n_seeded == 0:
            return result

        alignment = self.align(
            layout,
            backend,
            n_placements=n_seeded,
            pocket_bounds=pocket_bounds,
            generator=generator,
        )
        seeded_rows = torch.arange(
            1, n_seeded + 1, dtype=torch.int64, device=result.device
        )
        from tmol.dock.ga import _rotation_matrix_to_zyx

        result[seeded_rows] = reference[seeded_rows]
        result[seeded_rows, 3:6] = _rotation_matrix_to_zyx(
            alignment.rotations.transpose(-1, -2)
        )
        oriented = layout.pose_stack_from_genes(result)
        current_centroids = (
            layout.ligand_heavy_coords(oriented)
            .index_select(0, seeded_rows)
            .mean(dim=1)
        )
        result[seeded_rows, :3] += alignment.centroids - current_centroids
        return result

    def _pocket_bounds(
        self,
        backend: "GridBackend",
        template_coordinates: torch.Tensor,
        ligand_atom_indices: torch.Tensor,
        heavy_atom_indices: torch.Tensor,
        pocket_bounds: torch.Tensor | None,
    ) -> torch.Tensor:
        dtype, device = template_coordinates.dtype, template_coordinates.device
        if pocket_bounds is not None:
            return torch.as_tensor(pocket_bounds, dtype=dtype, device=device)
        geometry = backend._scorer(device, dtype).grids.geometry
        grid_max = (
            geometry.origin
            + geometry.origin.new_tensor(geometry.dims).sub(1) * geometry.voxel_spacing
        )
        ligand = template_coordinates[ligand_atom_indices]
        centered = _centered_ligand(ligand, heavy_atom_indices)
        radius = torch.linalg.vector_norm(centered, dim=1).amax()
        lower, upper = geometry.origin + radius, grid_max - radius
        center = 0.5 * (geometry.origin + grid_max)
        invalid = lower > upper
        return torch.stack(
            (torch.where(invalid, center, lower), torch.where(invalid, center, upper))
        )

    def _score_and_preselect(
        self,
        backend: "GridBackend",
        template_coordinates: torch.Tensor,
        ligand_atom_indices: torch.Tensor,
        heavy_atom_indices: torch.Tensor,
        bounds: torch.Tensor,
        unit_positions: torch.Tensor,
        rotations: torch.Tensor,
        preselect_count: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        selected = None
        span = bounds[1] - bounds[0]
        centered = _centered_ligand(
            template_coordinates[ligand_atom_indices], heavy_atom_indices
        )
        for start in range(0, self.n_candidates, self.score_batch_size):
            end = min(start + self.score_batch_size, self.n_candidates)
            target_centroids = bounds[0] + unit_positions[start:end] * span
            batch_rotations = rotations[start:end]
            placed = _place(centered, target_centroids, batch_rotations)
            coords = template_coordinates[None].expand(placed.shape[0], -1, -1).clone()
            coords[:, ligand_atom_indices] = placed
            with torch.no_grad():
                energies = backend._score_ligand_coordinates(coords)
            indices = torch.arange(
                start, end, dtype=torch.int64, device=energies.device
            )
            batch = (target_centroids, batch_rotations, energies, indices)
            if selected is not None:
                batch = tuple(torch.cat((s, b), dim=0) for s, b in zip(selected, batch))
            keep = torch.argsort(batch[2], stable=True)[:preselect_count]
            selected = tuple(t[keep] for t in batch)
        if selected is None:
            raise RuntimeError("aligner candidate sampling produced no placements")
        return selected


__all__ = ["LigandAligner", "LigandAlignment"]
