"""Torch VAL/LEU equivalent methyl-branch normalization over shared planning."""

from collections.abc import Sequence
from dataclasses import dataclass, field
import itertools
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


def normalize_methyl_branches_batch(
    heavies: Sequence[torch.Tensor],
    source_heavy_to_packed: Sequence[torch.Tensor],
    plans: Sequence[tuple[MethylBranch, ...]],
    *,
    prepared: Sequence[PreparedMethylBranchIndices | None] | None = None,
    return_permutations: bool = True,
) -> tuple[list[torch.Tensor], list[torch.Tensor] | None]:
    """Canonicalize equivalent VAL/LEU methyl branches across a batch in one sync."""
    n_poses = len(heavies)
    if len(source_heavy_to_packed) != n_poses or len(plans) != n_poses:
        raise ValueError(
            "heavies, source_heavy_to_packed and plans must have equal length"
        )
    if prepared is not None and len(prepared) != n_poses:
        raise ValueError("prepared must match heavies length")
    if n_poses == 0:
        return [], ([] if return_permutations else None)

    device = heavies[0].device
    heavy_counts: list[int] = []
    shifted_rows: list[torch.Tensor] = []
    signs_list: list[torch.Tensor] = []
    offset = 0
    for i, heavy in enumerate(heavies):
        if heavy.ndim != 2 or heavy.shape[-1] != 3:
            raise ValueError("Expected [n_heavy,3] angstrom coordinates")
        if heavy.device != device:
            raise ValueError("All batch heavy coordinate tensors must share a device")
        n_h = len(heavy)
        plan_i = plans[i]
        prep_i = None if prepared is None else prepared[i]
        if prep_i is not None:
            _validate_prepared_indices(prep_i, source_heavy_to_packed[i], plan_i, n_h)
        if plan_i:
            if prep_i is None:
                prep_i = prepare_methyl_branch_indices(
                    source_heavy_to_packed[i], plan_i, device=device
                )
            if prep_i.rows.device != device or prep_i.desired_sign.device != device:
                raise ValueError(
                    "Prepared branch indices must be on the coordinate device"
                )
            shifted_rows.append(prep_i.rows + offset)
            signs_list.append(prep_i.desired_sign)
        heavy_counts.append(n_h)
        offset += n_h

    if not shifted_rows:
        perms = (
            [torch.arange(n_h, device=device) for n_h in heavy_counts]
            if return_permutations
            else None
        )
        return list(heavies), perms

    all_heavy = torch.cat(list(heavies), dim=0)
    global_rows = torch.cat(shifted_rows, dim=0)
    all_signs = torch.cat(signs_list, dim=0)
    x = all_heavy.detach()[global_rows].to(torch.float64)
    vectors = x[:, 1:, :] - x[:, :1, :]
    lengths = torch.linalg.vector_norm(vectors, dim=-1)
    unit = vectors / lengths[..., None]
    volume = (
        torch.linalg.cross(unit[:, 0, :], unit[:, 1, :], dim=-1) * unit[:, 2, :]
    ).sum(-1)
    valid = (
        torch.isfinite(vectors).all()
        & ~(lengths < _MIN_BOND_LENGTH_A).any()
        & ~(volume.abs() <= _ORIENTATION_ROUNDOFF_BOUND).any()
    )
    if not bool(valid):
        out_heavies: list[torch.Tensor] = []
        out_perms: list[torch.Tensor] | None = [] if return_permutations else None
        for i, heavy in enumerate(heavies):
            ch, perm = normalize_methyl_branches(
                heavy,
                source_heavy_to_packed[i],
                plans[i],
                prepared=None if prepared is None else prepared[i],
            )
            out_heavies.append(ch)
            if out_perms is not None:
                out_perms.append(perm)
        return out_heavies, out_perms

    global_perm = torch.arange(len(all_heavy), device=device)
    swap = (volume * all_signs) < 0
    left, right = global_rows[swap, 2], global_rows[swap, 3]
    global_perm[left] = right
    global_perm[right] = left
    canonical_heavies = list(all_heavy[global_perm].split(heavy_counts, dim=0))
    if not return_permutations:
        return canonical_heavies, None

    counts_t = torch.tensor(heavy_counts, device=device, dtype=torch.long)
    starts_t = torch.tensor(
        [0, *itertools.accumulate(heavy_counts[:-1])],
        device=device,
        dtype=global_perm.dtype,
    )
    base_offsets = torch.repeat_interleave(starts_t, counts_t)
    local_perms = list((global_perm - base_offsets).split(heavy_counts, dim=0))
    return canonical_heavies, local_perms
