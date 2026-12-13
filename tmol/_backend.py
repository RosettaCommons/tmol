"""PyTorch implementation of the shared ``tmol_core.runtime.Backend`` protocol."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

from tmol_core.runtime import register_backend

_TORCH_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


class TorchBackend:
    """Thin PyTorch runtime adapter for shared ``tmol_core`` containers & workflows."""

    name = "torch"
    is_mutable = True
    idx_dtype = torch.int64

    def resolve_device(self, device: Any = None) -> torch.device:
        if device is None:
            return torch.device("cpu")
        return device if isinstance(device, torch.device) else torch.device(device)

    def device_of(self, arr: torch.Tensor) -> torch.device:
        return arr.device

    def device_kind(self, device: Any) -> str:
        return self.resolve_device(device).type

    def same_device(self, *named: tuple[str, Any]) -> torch.device:
        from tmol.utility._device import _check_same_device

        return _check_same_device(*named)

    def device_scope(self, device: Any):
        return nullcontext()

    def synchronize(self, device: Any = None) -> None:
        from tmol.utility._device import _synchronize_device

        _synchronize_device(self.resolve_device(device))

    def is_array(self, value: Any) -> bool:
        return isinstance(value, torch.Tensor)

    def is_tracer(self, value: Any) -> bool:
        return False

    def default_param_db(self):
        from tmol.database import ParameterDatabase

        return ParameterDatabase.get_default()

    def check_float64_allowed(self) -> None:
        return None

    def is_float_dtype(self, arr: torch.Tensor) -> bool:
        return bool(arr.is_floating_point())

    def is_bool_dtype(self, arr: torch.Tensor) -> bool:
        return arr.dtype == torch.bool

    def dtype(self, name: str) -> torch.dtype:
        return _TORCH_DTYPES[name]

    def from_numpy(
        self, arr: Any, *, device: Any = None, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        dev = self.resolve_device(device)
        if isinstance(arr, torch.Tensor):
            return arr.to(device=dev, dtype=dtype or arr.dtype)
        np_arr = np.asarray(arr)
        if not np_arr.size:
            target = dtype if dtype is not None else torch.from_numpy(np_arr).dtype
            return torch.empty(np_arr.shape, dtype=target, device=dev)
        if not np_arr.flags.c_contiguous:
            np_arr = np.ascontiguousarray(np_arr)
        t = torch.from_numpy(np_arr)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        return t.to(device=dev)

    def to_numpy(self, arr: Any) -> np.ndarray:
        if isinstance(arr, torch.Tensor):
            return arr.detach().cpu().numpy()
        return np.asarray(arr)

    def to_device(self, arr: torch.Tensor, device: Any) -> torch.Tensor:
        return arr.to(device=self.resolve_device(device))

    def cast(self, arr: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        return arr if arr.dtype == dtype else arr.to(dtype=dtype)

    def clone(self, arr: torch.Tensor) -> torch.Tensor:
        return arr.clone()

    def detach(self, arr: torch.Tensor) -> torch.Tensor:
        return arr.detach()

    def zeros(
        self, shape: tuple[int, ...], *, dtype: torch.dtype, device: Any
    ) -> torch.Tensor:
        return torch.zeros(shape, dtype=dtype, device=self.resolve_device(device))

    def ones(
        self, shape: tuple[int, ...], *, dtype: torch.dtype, device: Any
    ) -> torch.Tensor:
        return torch.ones(shape, dtype=dtype, device=self.resolve_device(device))

    def full(
        self,
        shape: tuple[int, ...],
        fill_value: Any,
        *,
        dtype: torch.dtype,
        device: Any,
    ) -> torch.Tensor:
        return torch.full(
            shape, fill_value, dtype=dtype, device=self.resolve_device(device)
        )

    def empty(
        self, shape: tuple[int, ...], *, dtype: torch.dtype, device: Any
    ) -> torch.Tensor:
        return torch.empty(shape, dtype=dtype, device=self.resolve_device(device))

    def arange(
        self,
        start: int,
        stop: int | None = None,
        *,
        dtype: torch.dtype,
        device: Any,
    ) -> torch.Tensor:
        dev = self.resolve_device(device)
        if stop is None:
            return torch.arange(start, dtype=dtype, device=dev)
        return torch.arange(start, stop, dtype=dtype, device=dev)

    def concatenate(self, arrays: Any, axis: int = 0) -> torch.Tensor:
        return torch.cat(list(arrays), dim=axis)

    def stack(self, arrays: Any, axis: int = 0) -> torch.Tensor:
        return torch.stack(list(arrays), dim=axis)

    def pad(self, arr: torch.Tensor, pad_width: Any, value: Any = 0) -> torch.Tensor:
        # pad_width follows numpy convention: ((before_0, after_0), ..., (before_k, after_k))
        flat = []
        for before, after in reversed(pad_width):
            flat.extend((int(before), int(after)))
        return torch.nn.functional.pad(arr, flat, value=value)

    def tile(self, arr: torch.Tensor, reps: Any) -> torch.Tensor:
        return arr.repeat(*reps)

    def repeat_interleave(
        self, arr: torch.Tensor, repeats: Any, axis: int | None = None
    ) -> torch.Tensor:
        return torch.repeat_interleave(arr, repeats, dim=axis)

    def broadcast_to(self, arr: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
        return torch.broadcast_to(arr, shape)

    def clip_min(self, arr: torch.Tensor, minimum: Any) -> torch.Tensor:
        return arr.clamp_min(minimum)

    def where(self, cond: torch.Tensor, x: Any, y: Any) -> torch.Tensor:
        return torch.where(cond, x, y)

    def sum(self, arr: torch.Tensor, axis: int | None = None) -> torch.Tensor:
        return arr.sum() if axis is None else arr.sum(dim=axis)

    def any(self, arr: torch.Tensor, axis: int | None = None) -> torch.Tensor:
        return arr.any() if axis is None else arr.any(dim=axis)

    def all(self, arr: torch.Tensor, axis: int | None = None) -> torch.Tensor:
        return arr.all() if axis is None else arr.all(dim=axis)

    def isfinite(self, arr: torch.Tensor) -> torch.Tensor:
        return torch.isfinite(arr)

    def equal(self, left: torch.Tensor, right: torch.Tensor) -> bool:
        return bool(torch.equal(left, right))

    def argsort(
        self, arr: torch.Tensor, axis: int = -1, *, stable: bool = True
    ) -> torch.Tensor:
        return torch.argsort(arr, dim=axis, stable=stable)

    def take_along_axis(
        self, arr: torch.Tensor, indices: torch.Tensor, axis: int = -1
    ) -> torch.Tensor:
        return torch.take_along_dim(arr, indices.to(torch.int64), dim=axis)

    def nonzero_flat(self, mask: torch.Tensor) -> torch.Tensor:
        return mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)

    def nonzero_tuple(self, mask: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return torch.nonzero(mask, as_tuple=True)

    def scatter_set(self, arr: torch.Tensor, indices: Any, values: Any) -> torch.Tensor:
        out = arr.clone()
        out[indices] = values
        return out

    def scatter_add(self, arr: torch.Tensor, indices: Any, values: Any) -> torch.Tensor:
        out = arr.clone()
        out.index_put_(
            indices if isinstance(indices, tuple) else (indices,),
            values,
            accumulate=True,
        )
        return out

    def cumsum(self, arr: torch.Tensor, axis: int = 0) -> torch.Tensor:
        return torch.cumsum(arr, dim=axis)

    def exclusive_cumsum2d(self, arr: torch.Tensor) -> torch.Tensor:
        from tmol.utility.tensor._common_operations import _exclusive_cumsum2d

        return _exclusive_cumsum2d(arr)

    def coord_dihedrals(
        self,
        p0: torch.Tensor,
        p1: torch.Tensor,
        p2: torch.Tensor,
        p3: torch.Tensor,
        *,
        output_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        from tmol.numeric import coord_dihedrals

        return coord_dihedrals(p0, p1, p2, p3, output_dtype=output_dtype)

    def fit_bspline_coefficients(self, values: np.ndarray) -> np.ndarray:
        from tmol.numeric._bspline import BSplineInterpolation

        t = torch.from_numpy(np.ascontiguousarray(values))
        return BSplineInterpolation._coefficients_from_coordinates(t).numpy()

    def beta2016_score_function(
        self, *, param_db: Any = None, device: Any = None
    ) -> Any:
        from tmol.score import beta2016_score_function

        return beta2016_score_function(param_db=param_db, device=device)

    def pack_rotamers(
        self, pose_stack: Any, sfxn: Any, task: Any, *, seed: int | None = None, **kw
    ) -> Any:
        from tmol.pack._pack_rotamers import pack_rotamers

        return pack_rotamers(pose_stack, sfxn, task, seed=seed, **kw)

    def dunbrack_sampler(self, param_db: Any, *, device: Any = None) -> Any:
        from tmol.pack.rotamer._samplers import create_dunbrack_sampler_from_database

        return create_dunbrack_sampler_from_database(param_db, device=device)

    def add_conjugated_group_sampler(
        self, task: Any, pose_stack: Any, sampler: Any = None, exclude: Any = ()
    ) -> Any:
        from tmol.pack.rotamer._samplers import _add_conjugated_group_sampler

        return _add_conjugated_group_sampler(
            task, pose_stack, sampler=sampler, exclude=exclude
        )

    def pack_fill_dofs(self, kind: str, *args: Any, **kwargs: Any) -> None:
        from tmol.pack.rotamer._samplers import _torch_pack_fill_dofs

        _torch_pack_fill_dofs(kind, *args, **kwargs)

    def opth_score_function(self, param_db: Any, *, device: Any = None) -> Any:
        from tmol.score import beta2016_score_function
        from tmol.score._score_types import ScoreType
        from tmol_core.pack.input_completion import opth_score_function_from

        return opth_score_function_from(
            beta2016_score_function, ScoreType, param_db=param_db, device=device
        )

    def na_sampler(self, param_db: Any, *, device: Any = None) -> Any:
        from tmol.pack import NaChiRotamerSampler

        return NaChiRotamerSampler.from_database(param_db, device=device)

    def prepare_ligands_from_smiles(self, smiles: Any, *, param_db: Any = None) -> Any:
        from tmol.ligand._preparation import _prepare_ligands_from_smiles

        return _prepare_ligands_from_smiles(smiles, param_db=param_db)

    def restype_set_for_db(self, param_db: Any) -> Any:
        from tmol.chemical import ResidueTypeSet
        from tmol.database import ParameterDatabase

        if param_db is ParameterDatabase.get_default():
            return ResidueTypeSet.get_default()
        return ResidueTypeSet.from_database(param_db.chemical)

    def packed_block_types_for_db(
        self, restype_set: Any, *, device: Any = None, default_db: bool = False
    ) -> Any:
        from tmol.io._canonical import _default_packed_block_types
        from tmol.pose._packed_block_types import PackedBlockTypes

        dev = self.resolve_device(device)
        if default_db:
            return _default_packed_block_types(dev)
        return PackedBlockTypes.from_restype_list(
            restype_set.chem_db, restype_set, restype_set.residue_types, device=dev
        )

    def apply_torsion_deltas(self, pose_stack: Any, requests: Any, deltas: Any) -> Any:
        from tmol.kinematics._kinematics import _apply_torsion_deltas

        return _apply_torsion_deltas(pose_stack, requests, deltas)

    def pose_stack_from_atom_array(
        self, array: Any, *, device: Any = None, **kwargs: Any
    ) -> Any:
        from tmol.io._pose_stack_from_biotite import pose_stack_from_atom_array

        return pose_stack_from_atom_array(array, device=device, **kwargs)

    def canonical_ordering_default(self) -> Any:
        from tmol.io._canonical import _default_canonical_ordering

        return _default_canonical_ordering()

    def canonical_ordering_cls(self) -> type:
        from tmol.io._canonical import CanonicalOrdering

        return CanonicalOrdering

    def minimize_proton_chis(self, pose_stack: Any, sfxn: Any) -> Any:
        from tmol.io.details._missing_atoms import _minimize_proton_chis

        return _minimize_proton_chis(pose_stack, sfxn)


_INSTANCE = TorchBackend()


def get_torch_backend() -> TorchBackend:
    return _INSTANCE


register_backend("torch", get_torch_backend)
