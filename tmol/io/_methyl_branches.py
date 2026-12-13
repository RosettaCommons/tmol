"""Torch VAL/LEU equivalent methyl-branch normalization over shared planning."""

from dataclasses import dataclass, field
import weakref

import torch

from tmol_core.io.methyl_branches import (  # noqa: F401
    METHYL_NAMING_PROTOCOL,
    MethylBranch,
    _MIN_BOND_LENGTH_A,
    _MIN_IDEAL_NORMALIZED_VOLUME,
    _ORIENTATION_ROUNDOFF_BOUND,
    build_methyl_branch_plan,
)


@dataclass(frozen=True)
class PreparedMethylBranchIndices:
    """Validated topology-only indices, reusable across coordinate graphs."""

    rows: torch.Tensor
    desired_sign: torch.Tensor
    n_heavy: int
    _plan: tuple[MethylBranch, ...] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _mapping_ref: weakref.ReferenceType[torch.Tensor] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _mapping_version: int | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )
    _packed_signature: tuple[int, ...] | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )


def prepare_methyl_branch_indices(
    source_heavy_to_packed: torch.Tensor,
    plan: tuple[MethylBranch, ...],
    *,
    device: torch.device | str | None = None,
) -> PreparedMethylBranchIndices:
    """Resolve packed atom identities once; no coordinate-dependent decisions."""
    if source_heavy_to_packed.ndim != 1:
        raise ValueError("Invalid source-heavy mapping")
    packed = tuple(int(p) for p in source_heavy_to_packed.detach().cpu().tolist())
    if len(set(packed)) != len(packed) or any(p < 0 for p in packed):
        raise ValueError("Invalid source-heavy mapping")
    plan = tuple(plan)
    lookup = {p: i for i, p in enumerate(packed)}
    try:
        row_values = [[lookup[p] for p in item.packed_indices] for item in plan]
    except KeyError as error:
        raise ValueError(
            "MethylBranch naming requires all four heavy atoms to be retained"
        ) from error
    branch_rows = [row[i] for row in row_values for i in (2, 3)]
    if len(set(branch_rows)) != len(branch_rows):
        raise ValueError("Overlapping branch canonicalization plans")
    device = source_heavy_to_packed.device if device is None else device
    version = (
        None
        if source_heavy_to_packed.is_inference()
        else source_heavy_to_packed._version
    )
    return PreparedMethylBranchIndices(
        torch.tensor(row_values, dtype=torch.long, device=device).reshape(-1, 4),
        torch.tensor([p.desired_sign for p in plan], device=device),
        len(packed),
        _plan=plan,
        _mapping_ref=weakref.ref(source_heavy_to_packed),
        _mapping_version=version,
        _packed_signature=packed,
    )


def _validate_prepared_indices(
    prepared: PreparedMethylBranchIndices,
    source_heavy_to_packed: torch.Tensor,
    plan: tuple[MethylBranch, ...],
    n_heavy: int,
) -> None:
    if (
        source_heavy_to_packed.ndim != 1
        or len(source_heavy_to_packed) != n_heavy
        or prepared.n_heavy != n_heavy
    ):
        raise ValueError("Invalid source-heavy mapping")
    plan = tuple(plan)
    if len(prepared.rows) != len(plan) or len(prepared.desired_sign) != len(plan):
        raise ValueError("Prepared branch indices do not match plan")
    if prepared._plan is not None:
        if prepared._plan != plan:
            raise ValueError("Prepared branch indices do not match plan")
    elif plan:
        expected_signs = torch.tensor(
            [item.desired_sign for item in plan],
            dtype=prepared.desired_sign.dtype,
            device=prepared.desired_sign.device,
        )
        if not torch.equal(prepared.desired_sign, expected_signs):
            raise ValueError("Prepared branch indices do not match plan")
    if (
        prepared._mapping_ref is not None
        and prepared._mapping_ref() is source_heavy_to_packed
        and prepared._mapping_version is not None
        and not source_heavy_to_packed.is_inference()
        and source_heavy_to_packed._version == prepared._mapping_version
    ):
        return
    packed = tuple(int(p) for p in source_heavy_to_packed.detach().cpu().tolist())
    if len(set(packed)) != len(packed) or any(p < 0 for p in packed):
        raise ValueError("Invalid source-heavy mapping")
    if prepared._packed_signature is not None:
        if packed != prepared._packed_signature:
            raise ValueError(
                "Prepared branch indices do not match source-heavy mapping"
            )
        return
    if plan:
        rows = prepared.rows.detach().cpu().tolist()
        if any(
            any(idx < 0 or idx >= n_heavy for idx in row)
            or tuple(packed[idx] for idx in row) != item.packed_indices
            for row, item in zip(rows, plan, strict=True)
        ):
            raise ValueError(
                "Prepared branch indices do not match source-heavy mapping"
            )


def _normalized_methyl_volume(x: torch.Tensor) -> torch.Tensor:
    vectors = x[..., 1:, :] - x[..., :1, :]
    lengths = torch.linalg.vector_norm(vectors, dim=-1)
    if not bool(torch.isfinite(vectors).all()) or bool(
        (lengths < _MIN_BOND_LENGTH_A).any()
    ):
        raise ValueError(
            "Cannot canonically name a nonfinite or coincident methyl-branch center"
        )
    unit = vectors / lengths[..., None]
    return (
        torch.linalg.cross(unit[..., 0, :], unit[..., 1, :], dim=-1) * unit[..., 2, :]
    ).sum(-1)


def normalize_methyl_branches(
    heavy: torch.Tensor,
    source_heavy_to_packed: torch.Tensor,
    plan: tuple[MethylBranch, ...],
    *,
    prepared: PreparedMethylBranchIndices | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a pure coordinate permutation and an auditable source-row map."""
    if heavy.ndim != 2 or heavy.shape[-1] != 3:
        raise ValueError("Expected [n_heavy,3] angstrom coordinates")
    permutation = torch.arange(len(heavy), device=heavy.device)
    if prepared is not None:
        _validate_prepared_indices(prepared, source_heavy_to_packed, plan, len(heavy))
    if not plan:
        return heavy, permutation
    if prepared is None:
        prepared = prepare_methyl_branch_indices(
            source_heavy_to_packed, plan, device=heavy.device
        )
    rows = prepared.rows
    if rows.device != heavy.device or prepared.desired_sign.device != heavy.device:
        raise ValueError("Prepared branch indices must be on the coordinate device")
    volume = _normalized_methyl_volume(heavy[rows].detach().to(torch.float64))
    if bool((volume.abs() <= _ORIENTATION_ROUNDOFF_BOUND).any()):
        raise ValueError(
            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
        )
    swap = volume.detach() * prepared.desired_sign < 0
    left, right = rows[swap, 2], rows[swap, 3]
    permutation[left] = right
    permutation[right] = left
    return heavy[permutation], permutation
