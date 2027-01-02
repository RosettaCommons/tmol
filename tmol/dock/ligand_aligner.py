"""Grid-guided rigid-body ligand placement for GA initialization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from tmol.dock._diversity import select_diverse_low_energy
from tmol_core.dock import (
    LigandAligner as _LigandAligner,
    LigandAlignment,
    diverse_indices,
    eager_loop,
)

if TYPE_CHECKING:
    from tmol.dock.ga import LigandGeneLayout
    from tmol.dock.scoring_backend import GridBackend


def _seed_count(fraction, size):
    return min(int(math.floor(fraction * size)), size - 1)


def _centered_ligand(ligand, heavy):
    return ligand - ligand.index_select(0, heavy).mean(dim=0)


@dataclass(frozen=True, kw_only=True)
class LigandAligner(_LigandAligner):
    """Sample and rank fixed-conformer rigid placements against a receptor grid.

    Candidate centroids and uniform SO(3) rotations are sampled for one ligand,
    then scored and filtered for placement diversity.
    """

    _xp = torch
    seed_fraction: float = 0.5

    def _select(self, energies, heavy, count):
        # Avoid the full distance matrix for a few CPU poses from a large pool.
        # Small pools and CUDA benefit from the single batched computation.
        if heavy.device.type == "cpu" and len(heavy) >= max(128, count * 8):
            flat = heavy.flatten(1)

            def distance_to(i):
                return torch.cdist(
                    flat[i : i + 1], flat, compute_mode="donot_use_mm_for_euclid_dist"
                )[0]

            return diverse_indices(
                torch, eager_loop, heavy, count, self.cluster_rmsd, distance_to
            )
        return select_diverse_low_energy(
            energies, heavy, npool=count, rmsdthreshold=self.cluster_rmsd
        )[0]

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
        from tmol.dock.ga import _quaternion_rotation_matrix, _random_quaternions

        sampling = dict(dtype=bounds.dtype, device=bounds.device, generator=generator)
        positions = torch.rand((self.n_candidates, 3), **sampling)
        rotations = _quaternion_rotation_matrix(
            _random_quaternions(self.n_candidates, **sampling)
        )
        candidates = self._score_and_preselect(
            backend,
            template,
            ligand,
            heavy,
            bounds,
            positions,
            rotations,
            self._pool_size(n_placements),
        )
        return self._rank(
            _centered_ligand(template[ligand], heavy), heavy, n_placements, candidates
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
        ligand = template_coordinates[ligand_atom_indices]
        centered = _centered_ligand(ligand, heavy_atom_indices)
        return self._grid_bounds(geometry, centered)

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
        centered = _centered_ligand(
            template_coordinates[ligand_atom_indices], heavy_atom_indices
        )

        def score(placed):
            coords = template_coordinates[None].expand(placed.shape[0], -1, -1).clone()
            coords[:, ligand_atom_indices] = placed
            with torch.no_grad():
                return backend._score_ligand_coordinates(coords)

        return self._preselect(
            centered, bounds, unit_positions, rotations, score, preselect_count
        )


__all__ = ["LigandAligner", "LigandAlignment"]
