"""Unified packed rotamer container and Biotite projection."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import attr
import numpy as np

from tmol_core.chemical.restypes import _get_element_from_atom_name
from tmol_core.pack.correlation import (  # noqa: F401
    CorrelatedBlockGroup,
    correlation_indices,
)
from tmol_core.runtime import (
    Array,
    Device,
    backend_for_array,
    register_pytree_class,
    to_numpy,
)

if TYPE_CHECKING:
    from biotite.structure import AtomArray
    from tmol_core.pose.packed_block_types import PackedBlockTypes
    from tmol_core.pose.pose_stack import PoseStack


def atom_array_from_rotamers(
    active_block_types: Any,
    coords: np.ndarray,
    block_type_ind_for_rot: np.ndarray,
    block_ind_for_rot: np.ndarray,
    coord_offset_for_rot: np.ndarray,
) -> AtomArray:
    """Export each rotamer as a numbered model using the mature atom-name policy."""
    import biotite.structure as struc

    def atoms(bt, start=None, res_id=0):
        return [
            struc.Atom(
                (0, 0, 0) if start is None else coords[start + j],
                chain_id="A",
                res_id=res_id,
                res_name=bt.name3,
                atom_name=a.name,
                element=_get_element_from_atom_name(a.name),
            )
            for j, a in enumerate(bt.atoms)
        ]

    def scalar():
        # Preserve scalar indexing and Biotite's exceptions for nonstandard input.
        out, models = [], []
        for i in range(len(block_ind_for_rot)):
            start = int(coord_offset_for_rot[i])
            bt = active_block_types[int(block_type_ind_for_rot[i])]
            row = atoms(bt, start, int(block_ind_for_rot[i]) + 1)
            out.extend(row)
            models.extend([i] * len(row))
        result = struc.array(out)
        result.set_annotation("model", np.array(models, dtype=np.int32))
        return result

    n = len(block_ind_for_rot)
    columns = (block_type_ind_for_rot, block_ind_for_rot, coord_offset_for_rot)

    def index_column(a):
        return (
            type(a) is np.ndarray
            and a.ndim == 1
            and a.dtype.kind == "i"
            and len(a) >= n
        )

    if not (
        all(map(index_column, columns))
        and type(coords) is np.ndarray
        and coords.shape[1:] == (3,)
        and coords.dtype.kind == "f"
    ):
        return scalar()
    types, inverse = np.unique(block_type_ind_for_rot[:n], return_inverse=True)
    try:
        residues = [active_block_types[int(i)] for i in types]
        counts = np.array([len(bt.atoms) for bt in residues], dtype=np.intp)
        widths = counts[inverse]
        model = np.repeat(np.arange(n), widths)
        # One template per used chemistry lets Biotite choose annotation dtypes,
        # including string widths. Actual coordinates are gathered in model order.
        template = struc.array([atom for bt in residues for atom in atoms(bt)])
        local = np.arange(len(model)) - (widths.cumsum() - widths)[model]
        result = template[(counts.cumsum() - counts)[inverse[model]] + local]
        result.coord = coords[coord_offset_for_rot[model] + local]
        ids = block_ind_for_rot.astype(np.int64, copy=False)[model]
        bounds = np.iinfo(result.res_id.dtype)
        if ids.max(initial=0) >= bounds.max or ids.min(initial=0) < bounds.min - 1:
            return scalar()
        result.res_id[:] = ids + 1
        result.set_annotation("model", model.astype(np.int32))
    except (IndexError, ValueError, OverflowError, TypeError, KeyError, AttributeError):
        return scalar()
    return result


class ConformerContext:
    """Static provenance; coordinate replacement does not change topology."""

    fields = (
        "block_type_ind",
        "inter_residue_connections",
        "near_blocks",
        "bondsep",
    )

    def __init__(self, pose: PoseStack) -> None:
        self.packed_block_types = pose.packed_block_types
        self.topology = tuple(getattr(pose, name) for name in self.fields)

    def validate(self, pose: PoseStack) -> None:
        if pose.packed_block_types is not self.packed_block_types or any(
            old is not new and not np.array_equal(to_numpy(old), to_numpy(new))
            for old, new in zip(
                self.topology, (getattr(pose, name) for name in self.fields)
            )
        ):
            raise ValueError("conformers belong to a different pose topology")


def _correlation_indices(
    n_rots_for_block: Array, groups: tuple[CorrelatedBlockGroup, ...]
) -> Array:
    be = backend_for_array(n_rots_for_block)
    shape = n_rots_for_block.shape
    device = be.device_of(n_rots_for_block)
    if not groups:
        return be.full(shape, -1, dtype=be.dtype("int32"), device=device)
    indices = correlation_indices(shape, groups, be.to_numpy(n_rots_for_block))
    return be.from_numpy(indices, device=device)


@attr.s(auto_attribs=True, slots=False, frozen=True)
class RotamerSet:
    """Packed coordinates and pose/block indexing for generated rotamers."""

    n_rots_for_pose: Array
    rot_offset_for_pose: Array
    n_rots_for_block: Array
    rot_offset_for_block: Array
    pose_for_rot: Array
    block_type_ind_for_rot: Array
    block_ind_for_rot: Array
    coord_offset_for_rot: Array
    coords: Array

    correlated_groups: tuple[CorrelatedBlockGroup, ...] = attr.ib(
        default=(), kw_only=True
    )
    group_for_block: Array = attr.ib(kw_only=True)

    @group_for_block.default
    def _group_for_block(self) -> Array:
        return _correlation_indices(self.n_rots_for_block, self.correlated_groups)

    first_rot_block_type: Array = attr.ib(kw_only=True)

    @first_rot_block_type.default
    def _block_type_for_first_rot_for_block(self) -> Array:
        be = backend_for_array(self.coords)
        dev = be.device_of(self.coords)
        has_rots = self.n_rots_for_block != 0
        if self.block_type_ind_for_rot.shape[0] == 0:
            return be.full(
                self.rot_offset_for_block.shape, -1, dtype=be.idx_dtype, device=dev
            )
        safe = be.where(has_rots, self.rot_offset_for_block, 0)
        return be.where(has_rots, self.block_type_ind_for_rot[safe], -1)

    max_n_rots_per_pose: int = attr.ib(kw_only=True)

    @max_n_rots_per_pose.default
    def _max_n_rots_per_pose(self) -> int:
        be = backend_for_array(self.n_rots_for_pose)
        return int(be.to_numpy(self.n_rots_for_pose).max(initial=0))

    pose_ind_for_atom: Array = attr.ib(kw_only=True)

    @pose_ind_for_atom.default
    def _pose_ind_for_atom(self) -> Array:
        be = backend_for_array(self.coords)
        dev = be.device_of(self.coords)
        n_atoms = self.coords.shape[0]
        pifa = be.zeros((n_atoms,), dtype=be.idx_dtype, device=dev)
        if n_atoms == 0 or self.rot_offset_for_pose.shape[0] <= 1:
            return pifa
        starts = self.coord_offset_for_rot[self.rot_offset_for_pose[1:]]
        pifa = be.scatter_set(pifa, be.cast(starts, be.idx_dtype), 1)
        return be.cumsum(pifa, axis=0)

    context: ConformerContext | None = attr.ib(default=None, kw_only=True)

    @property
    def n_rotamers_total(self) -> int:
        return int(self.block_ind_for_rot.shape[0])

    @property
    def device(self) -> Device:
        if isinstance(self.coords, np.ndarray):
            return "cpu"
        return backend_for_array(self.coords).device_of(self.coords)

    def to_atom_array(self, pbt: PackedBlockTypes) -> AtomArray:
        """Export named conformers as Biotite models using the shared policy."""
        return atom_array_from_rotamers(
            pbt.active_block_types,
            to_numpy(self.coords),
            to_numpy(self.block_type_ind_for_rot),
            to_numpy(self.block_ind_for_rot),
            to_numpy(self.coord_offset_for_rot),
        )


_ROTAMER_LEAVES = (
    "n_rots_for_pose",
    "rot_offset_for_pose",
    "n_rots_for_block",
    "rot_offset_for_block",
    "pose_for_rot",
    "block_type_ind_for_rot",
    "block_ind_for_rot",
    "coord_offset_for_rot",
    "coords",
    "group_for_block",
    "first_rot_block_type",
    "pose_ind_for_atom",
)


def _flatten_rotamer_set(rs: RotamerSet):
    return (
        tuple(getattr(rs, k) for k in _ROTAMER_LEAVES),
        (rs.max_n_rots_per_pose, rs.correlated_groups, rs.context),
    )


def _unflatten_rotamer_set(aux, children):
    max_n, groups, context = aux
    return RotamerSet(
        **dict(zip(_ROTAMER_LEAVES, children)),
        max_n_rots_per_pose=max_n,
        correlated_groups=groups,
        context=context,
    )


register_pytree_class(RotamerSet, _flatten_rotamer_set, _unflatten_rotamer_set)
