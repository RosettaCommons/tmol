"""Helpers shared by the live (ligand-vs-fixed-receptor) scorers."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import partial
from typing import Any, ClassVar

import torch


def cell_grid(
    points: torch.Tensor, cell_width: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the cell-grid origin and dimensions covering ``points``."""

    if points.shape[0] == 0:
        return (
            torch.zeros(3, dtype=torch.float64, device=points.device),
            torch.ones(3, dtype=torch.int64, device=points.device),
        )
    origin = torch.floor(points.min(dim=0).values / cell_width) * cell_width
    cells = torch.floor((points - origin) / cell_width).to(torch.int64)
    return origin, cells.max(dim=0).values + 1


def build_cell_list(
    anchors: torch.Tensor,
    origin: torch.Tensor,
    dims: torch.Tensor,
    cell_width: float,
    source_indices: torch.Tensor | None = None,
    label: str = "receptor site",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CSR ``(offsets, indices)`` binning ``anchors`` into a cell grid.

    ``indices`` are positions in ``anchors`` (or the matching entries of
    ``source_indices`` when given), ordered cell by cell.
    """

    n_cells = int(torch.prod(dims))
    if anchors.shape[0] == 0:
        return (
            torch.zeros(n_cells + 1, dtype=torch.int64, device=anchors.device),
            torch.empty(0, dtype=torch.int64, device=anchors.device),
        )
    cells = torch.floor((anchors - origin) / cell_width).to(torch.int64)
    if bool(torch.any(cells < 0) or torch.any(cells >= dims)):
        raise RuntimeError(f"{label} fell outside its cell structure")
    linear = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    order = torch.argsort(linear, stable=True)
    counts = torch.bincount(linear, minlength=n_cells)
    offsets = torch.cat(
        (torch.zeros(1, dtype=torch.int64, device=counts.device), counts.cumsum(0))
    )
    if source_indices is not None:
        order = source_indices[order]
    return offsets.contiguous(), order.to(torch.int64).contiguous()


def validate_ligand_coords(
    ligand_coords: torch.Tensor,
    n_atoms: int,
    label: str,
) -> None:
    """Check the ligand batch shape before launching a live grid term."""
    if ligand_coords.ndim != 3 or ligand_coords.shape[-1] != 3:
        raise ValueError("ligand_coords must have shape [n_poses, n_atoms, 3]")
    if ligand_coords.shape[0] == 0 or ligand_coords.shape[1] == 0:
        raise ValueError(f"live {label} scoring requires poses and ligand atoms")
    if ligand_coords.shape[1] != n_atoms:
        raise ValueError(f"ligand atom count does not match live {label} topology")


class _AnalyticScore(torch.autograd.Function):
    """Attach the Cartesian gradient returned by a grid or live scorer."""

    @staticmethod
    def forward(ctx, coords, value_and_grad):
        energy, gradients = value_and_grad(coords)
        ctx.save_for_backward(gradients)
        return energy

    @staticmethod
    def backward(ctx, grad_energy):
        (gradients,) = ctx.saved_tensors
        weights = grad_energy[..., None, None]
        if grad_energy.ndim == 1:
            return gradients * weights, None
        # Unused LK-ball channels may have undefined derivatives.
        return torch.where(weights != 0, gradients * weights, 0.0).sum(1), None


def live_energy(op, data, coords, label):
    validate_ligand_coords(coords, data.n_ligand_atoms, label)
    if torch.is_grad_enabled() and coords.requires_grad:
        return _AnalyticScore.apply(coords, partial(op, data))
    return op(data, coords)[0]


class LiveData:
    """Mixin for frozen dataclasses of tensors moved between device and dtype."""

    # Floating fields that stay float64 whatever the scoring dtype.
    _float64_fields: ClassVar[frozenset] = frozenset()

    def to(self, device: torch.device | str, dtype: torch.dtype):
        """Copy on ``device`` with coordinates and parameters in ``dtype``."""
        values = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, torch.Tensor):
                if value.dtype.is_floating_point:
                    value = value.to(
                        dtype=(
                            torch.float64
                            if field.name in self._float64_fields
                            else dtype
                        )
                    )
                value = value.to(device=device).contiguous()
            values[field.name] = value
        return type(self)(**values)

    def _pose_tables(self):
        return tuple(getattr(self, name) for name in self._variant_fields)

    def _set_variant_tables(self, tables):
        """Keep the live tensor addresses stable when only the variants change."""
        for name, table in zip(self._variant_fields, tables, strict=True):
            current = getattr(self, name)
            if current.shape != table.shape:
                current = current.new_empty(table.shape)
                object.__setattr__(self, name, current)
            current.copy_(table)


def _pad_rows(tensor, width, fill):
    """Right-pad a variant table to the shared site count."""
    missing = width - tensor.size(0)
    if not missing:
        return tensor
    return torch.cat((tensor, tensor.new_full((missing, *tensor.shape[1:]), fill)))


def pad_variant_tables(variants, fills):
    """Align each column across variants using its kernel's padding sentinel."""
    widths = [
        max(row.size(0) for row in column)
        for column in zip(*variants.values(), strict=True)
    ]
    for index, rows in variants.items():
        variants[index] = tuple(
            _pad_rows(row, width, fill)
            for row, width, fill in zip(rows, widths, fills, strict=True)
        )


def stack_variant_tables(variants, block_types, label):
    """Stack padded ligand rows in pose order, including repeated variants."""
    types = tuple(map(int, block_types))
    unknown = sorted(set(types).difference(variants))
    if unknown:
        raise ValueError(f"ligand block types {unknown} have no {label}")
    rows = (variants[b] for b in types)
    return tuple(torch.stack(column) for column in zip(*rows, strict=True))


def derived_atom_indices(pose_stack) -> torch.Tensor:
    """Hbond base atoms ``[atom, (donor heavy, acceptor base, acceptor base0)]``."""
    from tmol.score._standard_terms import _hbond_base_indices

    return _hbond_base_indices(
        pose_stack, pose_stack.packed_block_types.hbpbt_params
    ).long()


@dataclass
class _SharedReceptorTerms:
    """Per-build cache sharing receptor terms and geometry across grid and live data."""

    ljlk_term: Any = None
    elec_term: Any = None
    hbond_term: Any = None
    lk_ball_term: Any = None
    derived_atoms: torch.Tensor | None = None
    reference_waters: torch.Tensor | None = None
