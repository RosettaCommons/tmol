"""CM-free VAL/LEU branch naming for native TMol completion and scoring.

This does not relax, rotate, or displace an atom. It selects a naming convention
for two chemically equivalent terminal methyl branches from the current heavy
geometry and the native ideal template. Use only after native chemistry has
been qualified. Canonicalization is piecewise differentiable through its gather;
Distortion alone does not prevent scoring. Only nonfinite/coincident geometry or
handedness unresolved at double precision fails naming.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
import itertools
from typing import Any
import weakref

import numpy as np
import torch

METHYL_NAMING_PROTOCOL = "native_val_leu_equivalent_methyl_naming_fp64_sign_v2"
_MIN_IDEAL_NORMALIZED_VOLUME = 0.05
# This is a floating-point uncertainty bound, not a geometry-quality cutoff.
# All three normalized vectors have components of magnitude at most one.
_ORIENTATION_ROUNDOFF_BOUND = 64 * torch.finfo(torch.float64).eps
_MIN_BOND_LENGTH_A = 1.0e-4


@dataclass(frozen=True)
class MethylBranch:
    """Qualified packed atom identities and their native orientation sign."""

    residue: str
    packed_indices: tuple[
        int, int, int, int
    ]  # center, inward neighbor, branch1, branch2
    desired_sign: int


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
    """Reject stale or mismatched prepared indices without syncing on unchanged tensors."""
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
    same_live_mapping = (
        prepared._mapping_ref is not None
        and prepared._mapping_ref() is source_heavy_to_packed
        and prepared._mapping_version is not None
        and not source_heavy_to_packed.is_inference()
        and source_heavy_to_packed._version == prepared._mapping_version
    )
    if same_live_mapping:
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
    """Signed orientation of three heavy substituents around one center."""
    vectors = x[..., 1:, :] - x[..., :1, :]
    lengths = torch.linalg.vector_norm(vectors, dim=-1)
    if not bool(torch.isfinite(vectors).all() & ~(lengths < _MIN_BOND_LENGTH_A).any()):
        raise ValueError(
            "Cannot canonically name a nonfinite or coincident methyl-branch center"
        )
    unit = vectors / lengths[..., None]
    return (
        torch.linalg.cross(unit[..., 0, :], unit[..., 1, :], dim=-1) * unit[..., 2, :]
    ).sum(-1)


def build_methyl_branch_plan(  # noqa: C901
    native: Any, pose: Any, *, source: Any = None, diagnostics: dict | None = None
) -> tuple[MethylBranch, ...]:
    """Qualify actual native branch chemistry and take convention from ideal coords.

    Restriction to exact canonical VAL/LEU methyl neighborhoods is deliberate.
    Different branch graph/H/charge/isotope states are not interchangeable.
    Native topology is provided in packed atom order, as in the scorer's export.
    """
    if pose.block_type_ind64.ndim != 2 or pose.block_type_ind64.shape[0] != 1:
        raise ValueError("MethylBranch plan requires a single packed pose")
    candidates = []
    definitions = {
        "VAL": ("CB", "CA", "CG1", "CG2", "HB"),
        "LEU": ("CG", "CB", "CD1", "CD2", "HG"),
    }
    adjacency = [set() for _ in range(len(native))]
    edge_order = {}
    for a, b, order in native.bonds.as_array():
        a, b = int(a), int(b)
        adjacency[a].add(b)
        adjacency[b].add(a)
        edge_order[tuple(sorted((a, b)))] = int(order)
    source_by_key = {}
    source_adjacency = None
    source_orders = {}
    if source is not None:
        if source.bonds is None:
            raise ValueError(
                "Source topology must include bonds for branch qualification"
            )
        source_adjacency = [set() for _ in range(len(source))]
        for a, b, order in source.bonds.as_array():
            a, b = int(a), int(b)
            source_adjacency[a].add(b)
            source_adjacency[b].add(a)
            source_orders[tuple(sorted((a, b)))] = int(order)
        for i in range(len(source)):
            key = (
                str(source.chain_id[i]),
                int(source.res_id[i]),
                (
                    str(source.ins_code[i])
                    if "ins_code" in source.get_annotation_categories()
                    else ""
                ),
                str(source.atom_name[i]),
            )
            if key in source_by_key:
                raise ValueError("Ambiguous source atom identity for branch naming")
            source_by_key[key] = i
    result = []
    packed_indices = (
        native.tmol_packed_index
        if "tmol_packed_index" in native.get_annotation_categories()
        else np.arange(len(native))
    )
    if len(set(map(int, packed_indices))) != len(native):
        raise ValueError("Duplicate physical-to-packed atom mapping")
    physical_for_packed = {int(packed): i for i, packed in enumerate(packed_indices)}
    types = pose.block_type_ind64[0].detach().cpu().tolist()
    offsets = pose.block_coord_offset[0].detach().cpu().tolist()
    for block, type_id in enumerate(types):
        if type_id < 0:
            continue
        bt = pose.packed_block_types.active_block_types[type_id]
        base = bt.base_name
        if base not in definitions:
            continue
        candidates.append(block)
        names = definitions[base]
        if any(name not in bt.atom_to_idx for name in names):
            continue
        local = [int(bt.atom_to_idx[name]) for name in names]
        packed_ids = [int(offsets[block]) + j for j in local]
        if any(j not in physical_for_packed for j in packed_ids):
            raise ValueError("Native topology omits a physical branch atom")
        ids = [physical_for_packed[j] for j in packed_ids]
        center, inward, left, right, h = ids
        if max(ids) >= len(native):
            raise ValueError("Native topology is not in packed atom order")
        if [str(native.atom_name[j]) for j in ids] != list(names):
            raise ValueError("Native/template atom identity mismatch in branch naming")
        if any(str(native.res_name[j]) != base for j in ids):
            continue
        if [str(native.element[j]).upper() for j in ids] != ["C", "C", "C", "C", "H"]:
            continue
        if adjacency[center] != {inward, left, right, h} or adjacency[h] != {center}:
            continue
        child_h = []
        valid = True
        for branch in (left, right):
            children = adjacency[branch] - {center}
            if len(children) != 3 or any(
                str(native.element[j]).upper() != "H" or adjacency[j] != {branch}
                for j in children
            ):
                valid = False
                break
            child_h.append(sorted(children))
        if not valid:
            continue
        motif = sorted({center, inward, left, right, h, *child_h[0], *child_h[1]})
        relevant_edges = (
            [(center, j) for j in (inward, left, right, h)]
            + [(left, j) for j in child_h[0]]
            + [(right, j) for j in child_h[1]]
        )
        if any(edge_order[tuple(sorted(e))] != 1 for e in relevant_edges):
            continue
        # A patched/substituted methyl or isotope label is not covered by this policy.
        for array, indices in [(native, list(motif))]:
            categories = array.get_annotation_categories()
            if any(
                np.any(array.get_annotation(k)[indices] != 0)
                for k in ("isotope", "isotope_number", "mass_number")
                if k in categories
            ):
                valid = False
            if "formal_charge" in categories and np.any(
                array.get_annotation("formal_charge")[indices] != 0
            ):
                valid = False
            for k in ("charge", "formal_charge"):
                if k in categories:
                    charges = array.get_annotation(k)
                    if charges[left] != charges[right] or sorted(
                        charges[child_h[0]].tolist()
                    ) != sorted(charges[child_h[1]].tolist()):
                        valid = False
        if source is not None:
            source_pairs = []
            for j in motif:
                key = (
                    str(native.chain_id[j]),
                    int(native.res_id[j]),
                    (
                        str(native.ins_code[j])
                        if "ins_code" in native.get_annotation_categories()
                        else ""
                    ),
                    str(native.atom_name[j]),
                )
                if key not in source_by_key:
                    # Missing H is expected: native completion will construct it.
                    if str(native.element[j]).upper() != "H":
                        valid = False
                    continue
                source_pairs.append((j, source_by_key[key]))
            source_ids = [i for _, i in source_pairs]
            if valid:
                categories = source.get_annotation_categories()
                if any(
                    np.any(source.get_annotation(k)[source_ids] != 0)
                    for k in ("isotope", "isotope_number", "mass_number")
                    if k in categories
                ):
                    valid = False
                for j, i in source_pairs:
                    if (
                        str(source.element[i]).upper() != str(native.element[j]).upper()
                        or str(source.res_name[i]) != base
                    ):
                        valid = False
                by_native = dict(source_pairs)
                # Inspect every attached source atom, including names absent from
                # the native motif, so renamed D or extra substituents cannot hide.
                selected = set(source_ids)
                for native_center, expected_heavy, max_h in (
                    (center, {inward, left, right}, 1),
                    (left, {center}, 3),
                    (right, {center}, 3),
                ):
                    source_center = by_native[native_center]
                    neighbors = source_adjacency[source_center]
                    heavy_neighbors = {
                        i
                        for i in neighbors
                        if str(source.element[i]).upper() not in {"H", "D", "T"}
                    }
                    if heavy_neighbors != {by_native[j] for j in expected_heavy}:
                        valid = False
                    hydrogens = neighbors - heavy_neighbors
                    if len(hydrogens) not in (0, max_h):
                        valid = False
                    for i in hydrogens:
                        if (
                            str(source.element[i]).upper() != "H"
                            or i not in selected
                            or source_adjacency[i] != {source_center}
                        ):
                            valid = False
                    if any(
                        source_orders[tuple(sorted((source_center, i)))] != 1
                        for i in neighbors
                    ):
                        valid = False
                for k in ("charge", "formal_charge"):
                    if k in categories:
                        charges = source.get_annotation(k)
                        if charges[by_native[left]] != charges[by_native[right]]:
                            valid = False
                        # Existing H must agree with the qualified native chemistry.
                        if k in native.get_annotation_categories() and any(
                            charges[i] != native.get_annotation(k)[j]
                            for j, i in source_pairs
                        ):
                            valid = False
                if "nhyd" in categories:
                    # Here the complete explicit branch graph is authoritative;
                    # otherwise nhyd is the represented implicit-H count.
                    for j, expected in ((center, 1), (left, 3), (right, 3)):
                        i = by_native[j]
                        explicit = sum(
                            str(source.element[k]).upper() == "H"
                            for k in source_adjacency[i]
                        )
                        if explicit == 0:
                            implicit = source.get_annotation("nhyd")[i]
                            if not np.isfinite(implicit) or implicit != expected:
                                valid = False

        if not valid:
            continue
        # Native ideal_coords follows ICOOR order, including connection nodes;
        # it does not follow atom_to_idx / packed atom order.
        icoor_indices = [int(bt.icoors_index[name]) for name in names[:4]]
        ideal = torch.as_tensor(
            np.asarray(bt.ideal_coords)[icoor_indices],
            dtype=torch.float64,
            device="cpu",
        )
        volume = float(_normalized_methyl_volume(ideal))
        if abs(volume) < _MIN_IDEAL_NORMALIZED_VOLUME:
            raise ValueError("Native ideal branch convention is degenerate")
        residue = f"{native.chain_id[center]}:{native.res_name[center]}{native.res_id[center]}"
        result.append(
            MethylBranch(residue, tuple(packed_ids[:4]), 1 if volume > 0 else -1)
        )
    if diagnostics is not None:
        diagnostics.update(
            candidate_residues=len(candidates),
            qualified_residues=len(result),
            skipped_residues=len(candidates) - len(result),
            protocol=METHYL_NAMING_PROTOCOL,
        )
    return tuple(result)


def normalize_methyl_branches(
    heavy: torch.Tensor,
    source_heavy_to_packed: torch.Tensor,
    plan: tuple[MethylBranch, ...],
    *,
    prepared: PreparedMethylBranchIndices | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return a pure coordinate permutation and an auditable source-row map.

    No target/reference coordinates or energy enter this decision. The returned
    permutation must be used for both detached completion AND live-heavy restore.
    Restoring the unpermuted heavy tensor afterward would undo the convention.
    """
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
    # The discrete decision has no derivative. Promote before subtraction and
    # normalization; retain the original dtype and live gather for scoring.
    # A 0.05 geometry cutoff rejected distorted yet scoreable predictions and
    # prevented an energy loss from providing gradients to correct them.
    volume = _normalized_methyl_volume(heavy[rows].detach().to(torch.float64))
    if bool((volume.abs() <= _ORIENTATION_ROUNDOFF_BOUND).any()):
        raise ValueError(
            "Cannot canonically name a planar or numerically unresolved methyl-branch center"
        )
    desired = prepared.desired_sign
    swap = volume.detach() * desired < 0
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
    """Canonicalize equivalent VAL/LEU methyl branches across a pose batch in one GPU sync."""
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
