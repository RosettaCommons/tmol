"""PyTorch implementation of the shared ``tmol_core.runtime.Backend`` adapter."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any

import numpy as np
import torch

from tmol_core.runtime import Backend, lazy_method, register_backend

_TORCH_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "int32": torch.int32,
    "int64": torch.int64,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


class TorchBackend(Backend):
    """Thin PyTorch runtime adapter for shared ``tmol_core`` containers & workflows."""

    name = "torch"
    is_mutable = True
    idx_dtype = torch.int64
    _dtypes = _TORCH_DTYPES
    _score_type_module = "tmol.score._score_types"
    _param_db_module = "tmol.database"
    _restype_set_module = "tmol.chemical"

    def resolve_device(self, device: Any = None) -> torch.device:
        if device is None:
            return torch.device("cpu")
        return device if isinstance(device, torch.device) else torch.device(device)

    device_of = staticmethod(lambda arr: arr.device)
    device_scope = staticmethod(lambda device: nullcontext())
    is_array = staticmethod(lambda value: isinstance(value, torch.Tensor))
    is_float_dtype = staticmethod(lambda arr: bool(arr.is_floating_point()))
    is_bool_dtype = staticmethod(lambda arr: arr.dtype == torch.bool)
    cast = staticmethod(
        lambda arr, dtype: arr if arr.dtype == dtype else arr.to(dtype=dtype)
    )
    clone = staticmethod(lambda arr: arr.clone())
    detach = staticmethod(lambda arr: arr.detach())
    concatenate = staticmethod(lambda arrays, axis=0: torch.cat(list(arrays), dim=axis))
    stack = staticmethod(lambda arrays, axis=0: torch.stack(list(arrays), dim=axis))
    tile = staticmethod(lambda arr, reps: arr.repeat(*reps))
    repeat_interleave = staticmethod(
        lambda arr, repeats, axis=None: torch.repeat_interleave(arr, repeats, dim=axis)
    )
    broadcast_to = staticmethod(torch.broadcast_to)
    clip_min = staticmethod(lambda arr, minimum: arr.clamp_min(minimum))
    where = staticmethod(torch.where)
    amin = staticmethod(torch.amin)
    cross = staticmethod(torch.linalg.cross)
    atan2 = staticmethod(torch.atan2)
    sin = staticmethod(torch.sin)
    sqrt = staticmethod(torch.sqrt)
    sigmoid = staticmethod(torch.sigmoid)
    softmax = staticmethod(torch.softmax)
    sum = staticmethod(
        lambda arr, axis=None: arr.sum() if axis is None else arr.sum(dim=axis)
    )
    any = staticmethod(
        lambda arr, axis=None: arr.any() if axis is None else arr.any(dim=axis)
    )
    isfinite = staticmethod(torch.isfinite)
    argsort = staticmethod(
        lambda arr, axis=-1, *, stable=True: torch.argsort(arr, dim=axis, stable=stable)
    )
    take_along_axis = staticmethod(
        lambda arr, indices, axis=-1: torch.take_along_dim(
            arr, indices.to(torch.int64), dim=axis
        )
    )
    nonzero_flat = staticmethod(
        lambda mask: mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    )
    nonzero_tuple = staticmethod(lambda mask: torch.nonzero(mask, as_tuple=True))
    cumsum = staticmethod(lambda arr, axis=0: torch.cumsum(arr, dim=axis))

    def device_kind(self, device: Any) -> str:
        return self.resolve_device(device).type

    def synchronize(self, device: Any = None) -> None:
        from tmol.utility._device import _synchronize_device

        _synchronize_device(self.resolve_device(device))

    def from_numpy(
        self, arr: Any, *, device: Any = None, dtype: torch.dtype | None = None
    ) -> torch.Tensor:
        dev = self.resolve_device(device)
        if isinstance(arr, torch.Tensor):
            return arr.to(device=dev, dtype=dtype or arr.dtype)
        np_arr = np.asarray(arr)
        if not np_arr.size:
            return torch.empty(
                np_arr.shape,
                dtype=dtype if dtype is not None else torch.from_numpy(np_arr).dtype,
                device=dev,
            )
        t = torch.from_numpy(np.ascontiguousarray(np_arr))
        return t.to(device=dev, dtype=dtype or t.dtype)

    def to_numpy(self, arr: Any) -> np.ndarray:
        return (
            arr.detach().cpu().numpy()
            if isinstance(arr, torch.Tensor)
            else np.asarray(arr)
        )

    def to_device(self, arr: torch.Tensor, device: Any) -> torch.Tensor:
        return arr.to(device=self.resolve_device(device))

    def zeros(self, shape, *, dtype, device):
        return torch.zeros(shape, dtype=dtype, device=self.resolve_device(device))

    def ones(self, shape, *, dtype, device):
        return torch.ones(shape, dtype=dtype, device=self.resolve_device(device))

    def full(self, shape, fill_value, *, dtype, device):
        return torch.full(
            shape, fill_value, dtype=dtype, device=self.resolve_device(device)
        )

    def empty(self, shape, *, dtype, device):
        return torch.empty(shape, dtype=dtype, device=self.resolve_device(device))

    def arange(self, start, stop=None, *, dtype, device):
        dev = self.resolve_device(device)
        return (
            torch.arange(start, dtype=dtype, device=dev)
            if stop is None
            else torch.arange(start, stop, dtype=dtype, device=dev)
        )

    def pad(self, arr: torch.Tensor, pad_width: Any, value: Any = 0) -> torch.Tensor:
        flat = [int(x) for pair in reversed(pad_width) for x in pair]
        return torch.nn.functional.pad(arr, flat, value=value)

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

    def coord_dihedrals(self, p0, p1, p2, p3, *, output_dtype=None):
        from tmol.numeric import coord_dihedrals

        return coord_dihedrals(
            *(p.to(torch.float64) for p in (p0, p1, p2, p3)), output_dtype=output_dtype
        )

    def inverse_kinematics_cpu(self, *arrays: np.ndarray) -> np.ndarray:
        from tmol.kinematics.compiled._compiled_ops import _inverse_kin

        return _inverse_kin(*(torch.from_numpy(a) for a in arrays)).numpy()

    def na_sampler(self, param_db: Any, *, device: Any = None) -> Any:
        from tmol.pack import NaChiRotamerSampler

        return NaChiRotamerSampler.from_database(param_db, device=device)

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

    def canonical_ordering_cls(self) -> type:
        from tmol.io._canonical import CanonicalOrdering

        return CanonicalOrdering

    same_device = lazy_method("tmol.utility._device", "_check_same_device")
    beta2016_score_function = lazy_method("tmol.score", "beta2016_score_function")
    pack_rotamers = lazy_method("tmol.pack._pack_rotamers", "pack_rotamers")
    dunbrack_sampler = lazy_method(
        "tmol.pack.rotamer._samplers", "create_dunbrack_sampler_from_database"
    )
    add_conjugated_group_sampler = lazy_method(
        "tmol.pack.rotamer._samplers", "_add_conjugated_group_sampler"
    )
    pack_fill_dofs = lazy_method("tmol.pack.rotamer._samplers", "_torch_pack_fill_dofs")
    prepare_ligands_from_smiles = lazy_method(
        "tmol.ligand._preparation", "_prepare_ligands_from_smiles"
    )
    apply_torsion_deltas = lazy_method(
        "tmol.kinematics._kinematics", "_apply_torsion_deltas"
    )
    pose_stack_from_atom_array = lazy_method(
        "tmol.io._pose_stack_from_biotite", "pose_stack_from_atom_array"
    )
    canonical_ordering_default = lazy_method(
        "tmol.io._canonical", "_default_canonical_ordering"
    )
    create_cartesian_minimizer = lazy_method(
        "tmol.optimization._minimizers", "CartesianMinimizer"
    )
    create_kinematic_minimizer = lazy_method(
        "tmol.optimization._minimizers", "KinematicMinimizer"
    )

    def run_relax_cartesian_min(
        self, minimizer, pose_stack, sfxn, *, rtol=None, verbose=False
    ):
        from tmol_core.relax import _resolve_graph_mode

        opts: dict[str, object] = {"verbose": verbose}
        if rtol is not None:
            opts["rtol"] = rtol
        if minimizer.max_iter is not None:
            opts["max_iter"] = minimizer.max_iter
        runner = minimizer.minimizer
        runner.cuda_graph = _resolve_graph_mode(minimizer.cuda_graph, pose_stack)
        return runner(
            pose_stack,
            sfxn,
            coord_mask=minimizer.move_map.coord_mask,
            verbose=verbose,
            optimizer_kwargs=opts,
        )

    def run_relax_kinematic_min(
        self, minimizer, pose_stack, sfxn, *, rtol=None, verbose=False
    ):
        from tmol.kinematics._kinematics import MoveMap as TorchMoveMap
        from tmol_core.kinematics.fold_forest import FoldForest
        from tmol_core.relax import (
            KINEMATIC_RELAX_LBFGS_OPTIONS,
            _resolve_graph_mode,
            default_kinematic_relax_args,
        )

        move_map, fold_forest = default_kinematic_relax_args(
            pose_stack,
            minimizer.move_map,
            minimizer.fold_forest,
            TorchMoveMap,
            FoldForest,
        )
        runner = minimizer.minimizer
        runner.cuda_graph = _resolve_graph_mode(minimizer.cuda_graph, pose_stack)
        opts = dict(KINEMATIC_RELAX_LBFGS_OPTIONS, verbose=verbose)
        if rtol is not None:
            opts["rtol"] = rtol
        return runner(
            pose_stack,
            sfxn,
            fold_forest,
            move_map,
            verbose=verbose,
            optimizer_kwargs=opts,
        )


register_backend("torch", TorchBackend)
