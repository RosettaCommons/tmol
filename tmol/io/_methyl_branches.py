"""Torch VAL/LEU equivalent methyl-branch normalization over shared planning."""

from collections.abc import Sequence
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


def _normalized_methyl_volume(
    x: torch.Tensor, *, require_resolved=False
) -> torch.Tensor:
    vectors = x[..., 1:, :] - x[..., :1, :]
    lengths = torch.linalg.vector_norm(vectors, dim=-1)
    unit = vectors / lengths[..., None]
    volume = (
        torch.linalg.cross(unit[..., 0, :], unit[..., 1, :], dim=-1) * unit[..., 2, :]
    ).sum(-1)
    valid = torch.isfinite(vectors).all() & (lengths >= _MIN_BOND_LENGTH_A).all()
    resolved = (
        (volume.abs() > _ORIENTATION_ROUNDOFF_BOUND).all() if require_resolved else True
    )
    if not bool(valid & resolved):
        if not bool(valid):
            raise ValueError(
                "Cannot canonically name a nonfinite or coincident methyl-branch center"
            )
        raise ValueError(
            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
        )
    return volume


def _methyl_permutation(heavy, rows, signs):
    volume = _normalized_methyl_volume(
        heavy.detach()[rows].double(), require_resolved=True
    )
    # A fixed-size scatter avoids synchronizing CUDA to count selected rows.
    branches = rows[:, 2:4]
    permutation = torch.arange(len(heavy), device=heavy.device)
    permutation[branches] = torch.where(
        (volume * signs < 0)[:, None], branches.flip(1), branches
    )
    return permutation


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
    if prepared is not None:
        _validate_prepared_indices(prepared, source_heavy_to_packed, plan, len(heavy))
    if not plan:
        return heavy, torch.arange(len(heavy), device=heavy.device)
    if prepared is None:
        prepared = prepare_methyl_branch_indices(
            source_heavy_to_packed, plan, device=heavy.device
        )
    rows = prepared.rows
    if rows.device != heavy.device or prepared.desired_sign.device != heavy.device:
        raise ValueError("Prepared branch indices must be on the coordinate device")
    permutation = _methyl_permutation(heavy, rows, prepared.desired_sign)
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
    # Host-prepared rows can be concatenated before a single batch upload.
    index_device = torch.device("cpu")
    if prepared is not None:
        index_device = next((p.rows.device for p in prepared if p is not None), device)
        if index_device.type != "cpu" and index_device != device:
            raise ValueError(
                "Prepared branch indices must be on the host or coordinate device"
            )
    resolved = {}
    counts, starts, rows, signs = [], [], [], []
    offset = 0
    for i, (heavy, mapping, plan) in enumerate(
        zip(heavies, source_heavy_to_packed, plans, strict=True)
    ):
        if heavy.shape != (mapping.numel(), 3) or mapping.ndim != 1:
            raise ValueError(
                "Expected [n_heavy,3] coordinates matching the source-heavy mapping"
            )
        if heavy.device != device:
            raise ValueError("All batch heavy coordinate tensors must share a device")
        indices = None if prepared is None else prepared[i]
        if indices is not None:
            _validate_prepared_indices(indices, mapping, plan, len(heavy))
        if plan:
            if indices is None:
                key = (id(mapping), id(plan))
                if key not in resolved:
                    resolved[key] = prepare_methyl_branch_indices(
                        mapping, plan, device=index_device
                    )
                indices = resolved[key]
            if (
                indices.rows.device != index_device
                or indices.desired_sign.device != index_device
            ):
                raise ValueError(
                    "Prepared branch indices must be on the coordinate device"
                )
            rows.append(indices.rows + offset)
            signs.append(indices.desired_sign)
        counts.append(len(heavy))
        starts.append(offset)
        offset += len(heavy)

    if not rows:
        perms = (
            [torch.arange(n, device=device) for n in counts]
            if return_permutations
            else None
        )
        return list(heavies), perms

    coords = torch.cat(tuple(heavies))
    permutation = _methyl_permutation(
        coords, torch.cat(rows).to(device), torch.cat(signs).to(device)
    )
    result = list(coords[permutation].split(counts))
    if not return_permutations:
        return result, None
    offsets = torch.repeat_interleave(
        torch.tensor(starts, device=device),
        torch.tensor(counts, device=device),
        output_size=len(coords),
    )
    return result, list((permutation - offsets).split(counts))
