"""Torch fixed-topology leaf, hydrogen, and metal-virtual coordinate placement."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import torch

from tmol_core.pose.pose_stack import PoseStack
from tmol_core.scoring.tensor_leaf import (
    _free_ion_frames_numpy,
    compute_free_ion_displacements_numpy,
    prepare_tensor_leaf_plan_numpy,
)


def _move_tensor_state(value: Any, device: torch.device) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().to(device)
    if isinstance(value, np.ndarray):
        return torch.from_numpy(np.ascontiguousarray(value)).to(device)
    if type(value) in (tuple, list):
        return type(value)(_move_tensor_state(item, device) for item in value)
    if type(value) is dict:
        return {k: _move_tensor_state(v, device) for k, v in value.items()}
    if type(value) in (int, float, bool, str, type(None)):
        return value
    raise ValueError(f"Unexpected tensor state value: {type(value).__name__}")


def _place_torch(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    dist: float,
    theta: float,
    phi: float,
) -> torch.Tensor:
    bc = torch.nn.functional.normalize(c - b, dim=-1)
    n = torch.nn.functional.normalize(torch.linalg.cross(b - a, bc, dim=-1), dim=-1)
    m = torch.linalg.cross(n, bc, dim=-1)
    return c + dist * (
        -math.cos(theta) * bc
        + math.sin(theta) * math.cos(phi) * m
        + math.sin(theta) * math.sin(phi) * n
    )


def _place_context_frames(coords: torch.Tensor, frames: tuple[Any, ...]) -> None:
    if not frames:
        return

    def ref_xyz(ref: Any) -> torch.Tensor:
        if not isinstance(ref, tuple):
            return coords[0, ref]
        kind, origin, through = ref
        o = coords[0, origin]
        if kind == "perp" and through is not None:
            axis = torch.nn.functional.normalize(coords[0, through] - o, dim=-1)
            other = torch.nn.functional.one_hot(torch.argmin(axis.abs()), 3).to(o.dtype)
            return o + torch.linalg.cross(axis, other, dim=-1)
        return o + o.new_tensor([1.0, 0.0, 0.0] if kind == "perp" else [0.0, 1.0, 0.0])

    for atom, (a, b, c), dist, theta, phi in frames:
        coords[0, atom] = _place_torch(
            ref_xyz(a), ref_xyz(b), ref_xyz(c), dist, theta, phi
        )


def _place_hydrogens(
    coords: torch.Tensor, frames: tuple[Any, ...], *, in_place: bool = False
) -> torch.Tensor:
    if not frames:
        return coords
    pose, target, parent_idx, distance, neighbors = frames
    parent = coords[pose, parent_idx]

    def directions(indices: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        vec = coords[pose[:, None], indices] - parent[:, None]
        vec = torch.where(valid[..., None], vec, torch.ones_like(vec))
        unit = vec / torch.linalg.vector_norm(vec, dim=-1, keepdim=True)
        return torch.where(valid[..., None], unit, 0).sum(dim=1)

    acc = directions(*neighbors[0])
    if len(neighbors) == 2:
        acc = acc + directions(*neighbors[1])
    out = coords if in_place else coords.clone()
    out[pose, target] = parent - distance * acc / torch.linalg.vector_norm(
        acc, dim=-1, keepdim=True
    )
    return out


def _free_ion_frames(pose: Any) -> tuple[tuple[Any, ...], torch.Tensor]:
    frames, virtual = _free_ion_frames_numpy(pose)
    dev = getattr(pose, "device", torch.device("cpu"))
    return _move_tensor_state(frames, dev), torch.from_numpy(virtual).to(dev)


def _place_free_ions(coords: torch.Tensor, frames: tuple[Any, ...]) -> torch.Tensor:
    if not frames:
        return coords
    anchor_xyz = [
        coords[0, torch.as_tensor(anchors, dtype=torch.long, device=coords.device)]
        .detach()
        .cpu()
        .numpy()
        for (_metal, _targets, anchors, *_rest) in frames
    ]
    for metal, targets, disp in compute_free_ion_displacements_numpy(
        anchor_xyz, frames
    ):
        coords[0, list(targets)] = coords[0, metal] + coords.new_tensor(disp)
    return coords


@dataclass(frozen=True)
class _TensorLeafPlan:
    source: torch.Tensor
    leaf_args: tuple[torch.Tensor, ...]
    terminal_frames: tuple[Any, ...]
    hydrogen_frames: tuple[Any, ...]
    metal_frames: tuple[Any, ...] = ()
    post_leaf_steps: tuple[Any, ...] = ()

    @classmethod
    @torch.no_grad()
    def from_pose(cls, pose: PoseStack, source: torch.Tensor) -> _TensorLeafPlan:
        from .compiled._compiled import _gen_pose_leaf_atoms

        if (
            source.dtype != torch.long
            or source.ndim != 1
            or source.device != pose.device
        ):
            raise ValueError("Invalid heavy-atom mapping")

        def run_probe(
            coords_np: np.ndarray, args_np: tuple[np.ndarray, ...]
        ) -> np.ndarray:
            c_t = torch.from_numpy(coords_np).to(pose.device)
            a_t = tuple(
                torch.from_numpy(np.ascontiguousarray(x)).to(pose.device)
                for x in args_np
            )
            return _gen_pose_leaf_atoms(c_t, *a_t).detach().cpu().numpy()

        raw = prepare_tensor_leaf_plan_numpy(
            pose, source.detach().cpu().numpy(), run_leaf_probe=run_probe
        )
        return cls(**_move_tensor_state(raw, pose.device))

    @torch.no_grad()
    def __call__(
        self, heavy: torch.Tensor, *, _check_finite: bool = True
    ) -> torch.Tensor:
        from .compiled._compiled import _gen_pose_leaf_atoms

        if (
            heavy.shape != (self.source.numel(), 3)
            or heavy.dtype != torch.float32
            or heavy.device != self.source.device
        ):
            raise ValueError("Heavy coordinates differ from the prepared layout")
        coords = heavy.new_full((*self.leaf_args[1].shape, 3), float("nan"))
        coords[0, self.source] = heavy
        _place_context_frames(coords, self.terminal_frames)
        built = _gen_pose_leaf_atoms(coords, *self.leaf_args)
        for kind, payload in self.post_leaf_steps:
            if kind == "icoor":
                built = _gen_pose_leaf_atoms(
                    built, payload[0], payload[1], *self.leaf_args[2:]
                )
            else:
                _place_context_frames(built, payload)
        result = _place_free_ions(
            _place_hydrogens(built, self.hydrogen_frames, in_place=True),
            self.metal_frames,
        )
        if _check_finite and not bool(torch.isfinite(result).all()):
            raise ValueError("Unresolved or nonfinite coordinates after leaf placement")
        return result
