"""NumPy receptor grids backed by the same native CPU and Metal kernels."""

from dataclasses import dataclass, field

import numpy as np

from tmol_core._native import GridPlan, Host
from tmol_core.scoring.grid import (
    BUILD,
    DEFAULT_BBOX_PADDING,
    DEFAULT_VOXEL_SPACING,
    GRID_CHANNELS,
    OUT_OF_BOUNDS_PENALTY,
    PREFILTER,
    GridGeometry,
    ReceptorChannels,
    grid_operation,
    ligand_grid_inputs,
    prepare_receptor_grid,
    probe_atom_types_from_name3,
    scorer_parameters,
)
from tmol_core.scoring.score_function import beta2016_weights


@dataclass(frozen=True)
class GridSet(ReceptorChannels):
    """Rigid channels and their cubic coefficients on the host."""

    host: Host = field(default_factory=Host, kw_only=True, repr=False)

    def _prefilter(self, values):
        if values.dtype not in (np.float32, np.float64):
            raise TypeError("grid values must be float32 or float64")
        data = np.array(values, dtype=np.float64, order="C", copy=True)
        view = data.reshape(-1, *data.shape[-3:])
        self.host.grid(PREFILTER, 1, 0, (view,), view)
        return data.astype(values.dtype, copy=False)


def build_grid(
    pose_stack,
    probe_atom_types,
    param_db,
    *,
    ligand_name3="LG1",
    voxel_spacing=DEFAULT_VOXEL_SPACING,
    bbox_padding=DEFAULT_BBOX_PADDING,
    excluded_receptor_blocks=(),
    host=None,
):
    """Build FP64 receptor grids from a fixed-topology host pose."""
    names, geometry, args, shapes = prepare_receptor_grid(
        pose_stack,
        probe_atom_types,
        param_db,
        ligand_name3,
        excluded_receptor_blocks,
        voxel_spacing,
        bbox_padding,
    )
    geometry = GridGeometry(*geometry)
    outputs = [np.empty(shape, np.float64) for shape in shapes]
    host = Host() if host is None else host
    host.grid(BUILD, geometry.voxel_spacing, 0, args, *outputs)
    return GridSet(
        geometry,
        names,
        args[4],
        *(g.reshape(*g.shape[:-1], *geometry.dims) for g in outputs),
        host=host,
    )


class GridScorer:
    """Score [pose, atom, 3] NumPy coordinates, optionally with Metal offload."""

    def __init__(
        self,
        grids,
        ligand_atom_types,
        ligand_charges,
        *,
        grid_atoms=None,
        dtype=np.float32,
        offload=None,
    ):
        self.geometry = grids.geometry
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.float32, np.float64):
            raise TypeError("grid compute dtype must be float32 or float64")
        if offload is not None and not isinstance(offload, bool):
            raise TypeError("offload must be a bool or None")
        self._offload = offload
        preset = beta2016_weights()
        params = scorer_parameters(
            grids,
            ligand_atom_types,
            ligand_charges,
            grid_atoms,
            tuple(preset[name] for name in GRID_CHANNELS),
            integer=lambda x: np.ascontiguousarray(x, dtype=np.int32),
            real=lambda x: np.ascontiguousarray(x, dtype=self.dtype),
        )
        self._plan = GridPlan(
            grids.host, self.geometry.voxel_spacing, OUT_OF_BOUNDS_PENALTY, params
        )

    def _run(self, coords, gradient):
        params = self._plan.params
        operation = grid_operation(coords, params, self.dtype, self._offload)
        energies = np.empty((len(coords), params[0].size), self.dtype)
        outputs = (
            (energies, np.empty(coords.shape, self.dtype)) if gradient else (energies,)
        )
        self._plan.run(operation, coords, *outputs)
        total = energies.sum(axis=1)
        return (total, outputs[1]) if gradient else total

    def __call__(self, coords):
        return self._run(coords, False)

    def value_and_grad(self, coords):
        return self._run(coords, True)


__all__ = [
    "GridGeometry",
    "GridScorer",
    "GridSet",
    "build_grid",
    "ligand_grid_inputs",
    "probe_atom_types_from_name3",
]
