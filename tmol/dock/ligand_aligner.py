"""Grid-guided rigid-body ligand placement for GA initialization."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from tmol.dock._diversity import select_diverse_low_energy

if TYPE_CHECKING:
    from tmol.dock.ga import LigandGeneLayout
    from tmol.dock.scoring_backend import GridBackend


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


@dataclass(frozen=True)
class LigandAligner:
    """Sample and rank fixed-conformer rigid placements against a receptor grid.

    Candidate centroids and uniform SO(3) rotations are sampled for one ligand,
    then scored and filtered for placement diversity.
    """

    n_candidates: int = field(default=4000, kw_only=True)
    seed_fraction: float = field(default=0.5, kw_only=True)
    cluster_rmsd: float = field(default=2.0, kw_only=True)
    diversity_pool_size: int = field(default=512, kw_only=True)
    score_batch_size: int = field(default=4096, kw_only=True)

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
        template_coordinates = layout.template.coords[0]
        ligand_atom_indices = (
            layout.template.block_coord_offset64[0, layout.docking_dofs.ligand_block]
            + layout.ligand_local_atoms[0]
        )
        heavy_atom_indices = layout.heavy_local_atoms[0]
        bounds = self._pocket_bounds(
            backend,
            template_coordinates,
            ligand_atom_indices,
            heavy_atom_indices,
            pocket_bounds,
        )
        preselect_count = min(
            self.n_candidates, max(n_placements, self.diversity_pool_size)
        )
        unit_positions, rotations = self._sample_transforms(bounds, generator)
        (
            preselected_centroids,
            preselected_rotations,
            preselected_energies,
            preselect_indices,
        ) = self._score_and_preselect(
            backend,
            template_coordinates,
            ligand_atom_indices,
            heavy_atom_indices,
            bounds,
            unit_positions,
            rotations,
            preselect_count,
        )
        preselected_ligand = self._placed_ligand_coordinates(
            template_coordinates,
            ligand_atom_indices,
            heavy_atom_indices,
            preselected_centroids,
            preselected_rotations,
        )

        selected, _ = select_diverse_low_energy(
            preselected_energies,
            preselected_ligand.index_select(1, heavy_atom_indices),
            npool=n_placements,
            rmsdthreshold=self.cluster_rmsd,
        )
        selected = selected[torch.argsort(preselected_energies[selected], stable=True)]
        return LigandAlignment(
            coordinates=preselected_ligand[selected],
            energies=preselected_energies[selected],
            candidate_indices=preselect_indices[selected],
            rotations=preselected_rotations[selected],
            centroids=preselected_centroids[selected],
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
        n_seeded = min(int(math.floor(self.seed_fraction * npool)), npool - 1)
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
        centroid = ligand.index_select(0, heavy_atom_indices).mean(dim=0)
        radius = torch.linalg.vector_norm(ligand - centroid, dim=1).amax()
        lower, upper = geometry.origin + radius, grid_max - radius
        center = 0.5 * (geometry.origin + grid_max)
        invalid = lower > upper
        return torch.stack(
            (torch.where(invalid, center, lower), torch.where(invalid, center, upper))
        )

    def _sample_transforms(
        self,
        bounds: torch.Tensor,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from tmol.dock.ga import _quaternion_rotation_matrix, _random_quaternions

        dtype, device = bounds.dtype, bounds.device
        unit_position = torch.rand(
            (self.n_candidates, 3), dtype=dtype, device=device, generator=generator
        )
        quaternion = _random_quaternions(
            self.n_candidates, dtype=dtype, device=device, generator=generator
        )
        return unit_position, _quaternion_rotation_matrix(quaternion)

    def _placed_ligand_coordinates(
        self,
        template_coordinates: torch.Tensor,
        ligand_atom_indices: torch.Tensor,
        heavy_atom_indices: torch.Tensor,
        target_centroids: torch.Tensor,
        rotation: torch.Tensor,
    ) -> torch.Tensor:
        ligand = template_coordinates[ligand_atom_indices]
        centered = ligand - ligand.index_select(0, heavy_atom_indices).mean(dim=0)
        return (
            torch.einsum("ae,mde->mad", centered, rotation) + target_centroids[:, None]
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
        for start in range(0, self.n_candidates, self.score_batch_size):
            end = min(start + self.score_batch_size, self.n_candidates)
            target_centroids = bounds[0] + unit_positions[start:end] * span
            batch_rotations = rotations[start:end]
            placed = self._placed_ligand_coordinates(
                template_coordinates,
                ligand_atom_indices,
                heavy_atom_indices,
                target_centroids,
                batch_rotations,
            )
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
            keep = torch.argsort(batch[2], stable=True)[
                : min(preselect_count, batch[2].shape[0])
            ]
            selected = tuple(t[keep] for t in batch)
        if selected is None:
            raise RuntimeError("aligner candidate sampling produced no placements")
        return selected


__all__ = ["LigandAligner", "LigandAlignment"]
