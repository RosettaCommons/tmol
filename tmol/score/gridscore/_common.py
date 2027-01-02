"""Helpers shared by the live (ligand-vs-fixed-receptor) scorers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, fields
from functools import partial
import math
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

import torch

if TYPE_CHECKING:
    from ._movable import MovableAtoms

_INT_DTYPES = (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64)


def _cell_width_f64(cell_width: float, dtype: torch.dtype) -> float:
    return (
        float(torch.tensor(cell_width, dtype=torch.float32).item())
        if dtype == torch.float32
        else float(cell_width)
    )


def _contiguous_on(device: torch.device, tensor: torch.Tensor) -> torch.Tensor:
    return tensor.contiguous().to(device, non_blocking=device.type == "cuda")


def _table_row_indices(
    n_poses: int, rows: int, device: torch.device, msg: str
) -> torch.Tensor:
    if n_poses % rows:
        raise ValueError(msg)
    return torch.arange(n_poses, device=device) % rows


def cell_grid(
    points: torch.Tensor, cell_width: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the cell-grid origin and dimensions covering ``points``."""
    if not points.shape[0]:
        return (
            torch.zeros(3, dtype=points.dtype, device=points.device),
            torch.ones(3, dtype=torch.int64, device=points.device),
        )
    w, pmin = _cell_width_f64(cell_width, points.dtype), points.amin(dim=0)
    origin = torch.minimum(
        (torch.floor(pmin.to(torch.float64) / w) * w).to(points.dtype), pmin
    )
    ext = (points.amax(dim=0).to(torch.float64) - origin.to(torch.float64)) / w
    return origin, ext.floor().long() + 1


def build_cell_list(
    anchors: torch.Tensor,
    origin: torch.Tensor,
    dims: torch.Tensor,
    cell_width: float,
    source_indices: torch.Tensor | None = None,
    label: str = "receptor site",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return CSR ``(offsets, indices)`` binning ``anchors`` into a cell grid."""
    # The host needs this size. Avoid compiling a GPU reduction for three ints.
    n_cells, dev = math.prod(dims.tolist()), anchors.device
    if not anchors.shape[0]:
        return (
            torch.zeros(n_cells + 1, dtype=torch.int64, device=dev),
            torch.empty(0, dtype=torch.int64, device=dev),
        )
    w = _cell_width_f64(cell_width, anchors.dtype)
    cells = torch.floor((anchors.to(torch.float64) - origin.to(torch.float64)) / w).to(
        torch.int64
    )
    if bool(((cells < 0) | (cells >= dims)).any()):
        raise RuntimeError(f"{label} fell outside its cell structure")
    linear = (cells[:, 0] * dims[1] + cells[:, 1]) * dims[2] + cells[:, 2]
    sorted_cells, order = linear.sort(stable=True)
    offsets = torch.searchsorted(sorted_cells, torch.arange(n_cells + 1, device=dev))
    if source_indices is not None:
        order = source_indices[order]
    return offsets.contiguous(), order.to(torch.int64).contiguous()


def _receptor_cells(points, cutoff, *, label="receptor site", **groups):
    origin, dims = cell_grid(points, cutoff)
    cells = {"cell_origin": origin.contiguous(), "cell_dims": dims.contiguous()}
    for name, (anchors, inds) in groups.items():
        cells[f"{name}_cell_offsets"], cells[f"{name}_cell_indices"] = build_cell_list(
            anchors, origin, dims, cutoff, inds, label
        )
    return cells


def validate_ligand_coords(
    ligand_coords: torch.Tensor, n_atoms: int, label: str
) -> None:
    """Check the ligand batch shape before launching a live grid term."""
    if ligand_coords.ndim != 3 or ligand_coords.shape[-1] != 3:
        raise ValueError("ligand_coords must have shape [n_poses, n_atoms, 3]")
    if not ligand_coords.shape[0] or not ligand_coords.shape[1]:
        raise ValueError(f"live {label} scoring requires poses and ligand atoms")
    if ligand_coords.shape[1] != n_atoms:
        raise ValueError(f"ligand atom count does not match live {label} topology")


class _AnalyticScore(torch.autograd.Function):
    @staticmethod
    def forward(ctx, coords, value_and_grad):
        energy, grads = value_and_grad(coords)
        ctx.save_for_backward(grads)
        return energy

    @staticmethod
    def backward(ctx, grad_energy):
        (grads,) = ctx.saved_tensors
        w = grad_energy[..., None, None]
        if grad_energy.ndim == 1:
            return grads * w, None
        return torch.where(w != 0, grads * w, 0.0).sum(1), None


def _live_operator(kernel, field_names: tuple[str, ...], *, with_cell_list=False):
    if with_cell_list:

        def op(data, ligand_coords, *, use_cell_list=True):
            return kernel(
                ligand_coords.contiguous(),
                *[getattr(data, n) for n in field_names],
                use_cell_list,
            )

        return op

    def op(data, ligand_coords):
        return kernel(
            ligand_coords.contiguous(), *[getattr(data, n) for n in field_names]
        )

    return op


def live_energy(op, data, coords, label, *, energy_op=None):
    validate_ligand_coords(coords, data.n_ligand_atoms, label)
    if torch.is_grad_enabled() and coords.requires_grad:
        return _AnalyticScore.apply(coords, partial(op, data))
    return energy_op(data, coords) if energy_op is not None else op(data, coords)[0]


def _live_energy_with_gradients(
    op: Callable[[Any, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    data: Any,
    coords: torch.Tensor,
    label: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    validate_ligand_coords(coords, data.n_ligand_atoms, label)
    with torch.no_grad():
        return op(data, coords.detach())


class LiveData:
    """Mixin for frozen dataclasses of tensors moved between device and dtype."""

    _float64_fields: ClassVar[frozenset] = frozenset()

    def _rebuild_cell_lists(self, values: dict[str, Any]) -> None:
        pass

    def to(self, device: torch.device | str, dtype: torch.dtype):
        """Copy on ``device`` with coordinates and parameters in ``dtype``."""
        vals = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, torch.Tensor):
                td = (
                    (torch.float64 if f.name in self._float64_fields else dtype)
                    if v.is_floating_point()
                    else v.dtype
                )
                v = v.to(device=device, dtype=td).contiguous()
            vals[f.name] = v
        if hasattr(self, "cell_origin") and dtype != self.cell_origin.dtype:
            self._rebuild_cell_lists(vals)
        return type(self)(**vals)

    @classmethod
    def _initial_tables(cls, *tables):
        return {
            n: r[None].contiguous()
            for n, r in zip(cls._variant_fields, tables, strict=True)
        }

    def _pose_tables(self):
        return tuple(getattr(self, n) for n in self._variant_fields)

    def _stack_variants(self, variants, block_types, label, *, validate=True):
        packed = pack_variant_tables(
            variants, getattr(self, "_packed_variant_tables", None)
        )
        object.__setattr__(self, "_packed_variant_tables", packed)
        return stack_variant_tables(
            variants, block_types, label, packed=packed, validate=validate
        )

    def _set_variant_tables(self, tables):
        for n, t in zip(self._variant_fields, tables, strict=True):
            cur = getattr(self, n)
            if cur.shape != t.shape:
                cur = cur.new_empty(t.shape)
                object.__setattr__(self, n, cur)
            cur.copy_(t)


def pad_variant_tables(variants, fills):
    """Align each column across variants using its kernel's padding sentinel."""
    widths = [
        max(r.size(0) for r in col) for col in zip(*variants.values(), strict=True)
    ]
    for idx, rows in variants.items():
        variants[idx] = tuple(
            (
                torch.cat((r, r.new_full((m, *r.shape[1:]), f)))
                if (m := w - r.size(0))
                else r
            )
            for r, w, f in zip(rows, widths, fills, strict=True)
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
    bts = tuple(variants)
    if any(k < 0 for k in bts):
        raise ValueError(f"variant block types must be non-negative, got {bts}")
    rows = tuple(tuple(r) for r in variants.values())
    vers = tuple(
        tuple(None if t.is_inference() else t._version for t in r) for r in rows
    )
    if (
        cached is not None
        and cached.block_types == bts
        and cached.versions == vers
        and all(
            a is b
            for o, n in zip(cached.rows, rows, strict=True)
            for a, b in zip(o, n, strict=True)
        )
        and all(v is not None for r in vers for v in r)
    ):
        return cached
    cols = tuple(torch.stack(c) for c in zip(*rows, strict=True))
    lut = torch.full((max(bts) + 1,), -1, dtype=torch.int64, device="cpu")
    lut[list(bts)] = torch.arange(len(bts), dtype=torch.int64, device="cpu")
    return PackedVariantTables(bts, rows, vers, lut.to(cols[0].device), cols)


def variant_rows(
    packed: PackedVariantTables,
    block_types: torch.Tensor,
    label: str,
    *,
    validate: bool = True,
) -> torch.Tensor:
    """Each pose's stacked row, validating block types with one boolean sync."""
    if block_types.dtype not in _INT_DTYPES:
        raise TypeError(
            f"block_types must be an integer tensor, got {block_types.dtype}"
        )
    block_types = block_types.to(device=packed.lookup.device, dtype=torch.int64)
    clamped = block_types.clamp(0, packed.lookup.numel() - 1)
    rows = packed.lookup[clamped]
    if validate and not bool(((rows >= 0) & (clamped == block_types)).all()):
        unk = sorted(set(block_types.reshape(-1).tolist()) - set(packed.block_types))
        raise ValueError(f"ligand block types {unk} have no {label}")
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
            tuple(map(int, block_types)), dtype=torch.int64, device=packed.lookup.device
        )
    rows = variant_rows(packed, block_types, label, validate=validate)
    return tuple(c[rows.to(c.device)] for c in packed.columns)


def derived_atom_indices(pose_stack) -> torch.Tensor:
    """Hbond base atoms ``[atom, (donor heavy, acceptor base, acceptor base0)]``."""
    from tmol.score._standard_terms import _hbond_base_indices

    return _hbond_base_indices(
        pose_stack, pose_stack.packed_block_types.hbpbt_params
    ).long()


@dataclass
class _SharedReceptorTerms:
    ljlk_term: Any = None
    elec_term: Any = None
    hbond_term: Any = None
    lk_ball_term: Any = None
    derived_atoms: torch.Tensor | None = None
    reference_waters: torch.Tensor | None = None
    moving: MovableAtoms | None = None


def _get_shared(shared: _SharedReceptorTerms | None, attr: str, factory, *args):
    if shared is not None and (cached := getattr(shared, attr)) is not None:
        return cached
    val = factory(*args)
    if shared is not None:
        setattr(shared, attr, val)
    return val


def _prepared_term(term_type, pose_stack, param_db):
    term = term_type(param_db, device=pose_stack.device)
    term.setup_packed_block_types(pose_stack.packed_block_types)
    return term
