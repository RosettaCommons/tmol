"""Helpers shared by the live (ligand-vs-fixed-receptor) scorers."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import partial
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import torch

if TYPE_CHECKING:
    from ._movable import MovableAtoms


def _cell_width_f64(cell_width: float, dtype: torch.dtype) -> float:
    if dtype == torch.float32:
        return float(torch.tensor(cell_width, dtype=torch.float32).item())
    return float(cell_width)


def cell_grid(
    points: torch.Tensor, cell_width: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the cell-grid origin and dimensions covering ``points``."""
    if points.shape[0] == 0:
        return (
            torch.zeros(3, dtype=points.dtype, device=points.device),
            torch.ones(3, dtype=torch.int64, device=points.device),
        )
    width = _cell_width_f64(cell_width, points.dtype)
    pmin = points.amin(dim=0)
    origin = (torch.floor(pmin.to(torch.float64) / width) * width).to(points.dtype)
    origin = torch.minimum(origin, pmin)
    extent = (points.amax(dim=0).to(torch.float64) - origin.to(torch.float64)) / width
    return origin, extent.floor().long() + 1


def build_cell_list(
    anchors: torch.Tensor,
    origin: torch.Tensor,
    dims: torch.Tensor,
    cell_width: float,
    source_indices: torch.Tensor | None = None,
    label: str = "receptor site",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CSR ``(offsets, indices)`` binning ``anchors`` into a cell grid."""
    n_cells = int(dims.prod())
    if anchors.shape[0] == 0:
        return (
            torch.zeros(n_cells + 1, dtype=torch.int64, device=anchors.device),
            torch.empty(0, dtype=torch.int64, device=anchors.device),
        )
    width = _cell_width_f64(cell_width, anchors.dtype)
    cells = torch.floor(
        (anchors.to(torch.float64) - origin.to(torch.float64)) / width
    ).to(torch.int64)
    if bool(((cells < 0) | (cells >= dims)).any()):
        raise RuntimeError(f"{label} fell outside its cell structure")
    linear = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    sorted_cells, order = linear.sort(stable=True)
    offsets = torch.searchsorted(
        sorted_cells, torch.arange(n_cells + 1, device=anchors.device)
    )
    if source_indices is not None:
        order = source_indices[order]
    return offsets.contiguous(), order.to(torch.int64).contiguous()


def validate_ligand_coords(
    ligand_coords: torch.Tensor, n_atoms: int, label: str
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
        return torch.where(weights != 0, gradients * weights, 0.0).sum(1), None


def live_energy(op, data, coords, label, *, energy_op=None):
    validate_ligand_coords(coords, data.n_ligand_atoms, label)
    if torch.is_grad_enabled() and coords.requires_grad:
        return _AnalyticScore.apply(coords, partial(op, data))
    if energy_op is not None:
        return energy_op(data, coords)
    return op(data, coords)[0]


class LiveData:
    """Mixin for frozen dataclasses of tensors moved between device and dtype."""

    _float64_fields: ClassVar[frozenset] = frozenset()

    def _rebuild_cell_lists(self, values: dict[str, Any]) -> None:
        """Rebuild spatial cell indices after a coordinate dtype change."""

    def to(self, device: torch.device | str, dtype: torch.dtype):
        """Copy on ``device`` with coordinates and parameters in ``dtype``."""
        values = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if isinstance(value, torch.Tensor):
                target_dtype = (
                    (torch.float64 if f.name in self._float64_fields else dtype)
                    if value.is_floating_point()
                    else value.dtype
                )
                value = value.to(device=device, dtype=target_dtype).contiguous()
            values[f.name] = value
        if hasattr(self, "cell_origin") and dtype != self.cell_origin.dtype:
            self._rebuild_cell_lists(values)
        return type(self)(**values)

    def _pose_tables(self):
        return tuple(getattr(self, name) for name in self._variant_fields)

    def _stack_variants(self, variants, block_types, label, *, validate=True):
        """``stack_variant_tables`` with the stacked rows cached on this data."""
        packed = pack_variant_tables(
            variants, getattr(self, "_packed_variant_tables", None)
        )
        object.__setattr__(self, "_packed_variant_tables", packed)
        return stack_variant_tables(
            variants, block_types, label, packed=packed, validate=validate
        )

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


class PackedVariantTables(NamedTuple):
    """Padded ligand rows stacked once per block type, with a device lookup."""

    block_types: tuple[int, ...]
    rows: tuple[tuple[torch.Tensor, ...], ...]
    versions: tuple[tuple[int | None, ...], ...]
    lookup: torch.Tensor
    columns: tuple[torch.Tensor, ...]


def pack_variant_tables(
    variants: dict[int, tuple[torch.Tensor, ...]],
    cached: PackedVariantTables | None = None,
) -> PackedVariantTables:
    """Stack each column over block types, reusing ``cached`` for the same rows."""
    if not variants:
        raise ValueError("variants must be non-empty")
    block_types = tuple(variants)
    if any(k < 0 for k in block_types):
        raise ValueError(f"variant block types must be non-negative, got {block_types}")
    rows = tuple(tuple(row) for row in variants.values())
    versions = tuple(
        tuple(None if t.is_inference() else t._version for t in row) for row in rows
    )
    if (
        cached is not None
        and cached.block_types == block_types
        and cached.versions == versions
        and all(
            a is b
            for old, new in zip(cached.rows, rows, strict=True)
            for a, b in zip(old, new, strict=True)
        )
        and all(v is not None for row in versions for v in row)
    ):
        return cached
    columns = tuple(torch.stack(column) for column in zip(*rows, strict=True))
    lookup = torch.full((max(block_types) + 1,), -1, dtype=torch.int64, device="cpu")
    lookup[list(block_types)] = torch.arange(
        len(block_types), dtype=torch.int64, device="cpu"
    )
    return PackedVariantTables(
        block_types, rows, versions, lookup.to(columns[0].device), columns
    )


_INTEGER_DTYPES = (
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
)


def variant_rows(
    packed: PackedVariantTables,
    block_types: torch.Tensor,
    label: str,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Each pose's stacked row, validating block types with one boolean sync."""
    if block_types.dtype not in _INTEGER_DTYPES:
        raise TypeError(
            f"block_types must be an integer tensor, got {block_types.dtype}"
        )
    block_types = block_types.to(device=packed.lookup.device, dtype=torch.int64)
    clamped = block_types.clamp(0, packed.lookup.numel() - 1)
    rows = packed.lookup[clamped]
    if validate and not bool(((rows >= 0) & (clamped == block_types)).all()):
        unknown = sorted(
            set(block_types.reshape(-1).tolist()).difference(packed.block_types)
        )
        raise ValueError(f"ligand block types {unknown} have no {label}")
    return rows


def stack_variant_tables(
    variants: dict[int, tuple[torch.Tensor, ...]],
    block_types,
    label: str,
    *,
    packed: PackedVariantTables | None = None,
    validate: bool = True,
) -> tuple[torch.Tensor, ...]:
    """Gather padded ligand rows in pose order, including repeated variants."""
    packed = pack_variant_tables(variants, packed)
    if not isinstance(block_types, torch.Tensor):
        block_types = torch.tensor(
            tuple(map(int, block_types)),
            dtype=torch.int64,
            device=packed.lookup.device,
        )
    rows = variant_rows(packed, block_types, label, validate=validate)
    return tuple(column[rows.to(column.device)] for column in packed.columns)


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
    moving: MovableAtoms | None = None


def _get_shared(shared: _SharedReceptorTerms | None, attr: str, factory, *args):
    """Return ``shared.<attr>`` if cached, otherwise compute and store it."""
    if shared is not None:
        cached = getattr(shared, attr)
        if cached is not None:
            return cached
    value = factory(*args)
    if shared is not None:
        setattr(shared, attr, value)
    return value


def _prepared_term(term_type, pose_stack, param_db):
    term = term_type(param_db, device=pose_stack.device)
    term.setup_packed_block_types(pose_stack.packed_block_types)
    return term
