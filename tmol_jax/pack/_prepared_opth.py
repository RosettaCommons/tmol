"""Reusable eager JAX preparation for fixed-topology hydrogen optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import jax

from tmol_core.pack.prepared_opth import PreparedOptHBase
from tmol_core.pack.task import SetPackerTask
from .samplers import OptHSampler, prepare_atom_copy_plan, prepare_rotamer_kinematics

if TYPE_CHECKING:
    from tmol_core.pose.pose_stack import PoseStack


class PreparedOptHTask(PreparedOptHBase):
    """Prepare fixed-chemistry OptH once, then pack fresh coordinates normally."""

    device: jax.Device
    enabled: bool

    def __init__(
        self,
        pose_stack: PoseStack,
        state: Mapping[str, Any] | None = None,
        *,
        flip_NHQ: bool = True,
    ) -> None:
        backend = self._capture_layout(pose_stack, "jax")
        for name, array in self._topology_arrays():
            if backend.array_version(array) is None or array.device != self.device:
                raise ValueError(f"Prepared OptH requires eager JAX arrays for {name}")
        self._prepare_task(pose_stack, OptHSampler(flip_NHQ=flip_NHQ), state)
        if state is None:
            prepare_rotamer_kinematics(self._pbt)
            prepare_atom_copy_plan(self._pbt, self._task.conformer_samplers)
        self._capture_annotations(state)

    def snapshot(self) -> dict[str, Any]:
        """Return the annotations and immutable topology for this device."""
        return self._snapshot(dict(self._topology_by_name), self._bondsep)

    def bind(self, pose_stack: PoseStack) -> SetPackerTask:
        """Reuse only the original topology with fresh eager coordinates."""
        if isinstance(pose_stack.coords, jax.core.Tracer):
            raise TypeError("Prepared OptH requires eager coordinates")
        self._check_layout(pose_stack)
        self._apply_annotations()
        return self._task
