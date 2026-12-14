"""PyTorch precompiled EnergyTensorStore over shared BaseEnergyTensorStore."""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from pathlib import Path
import threading
from typing import Any

import torch

from tmol.score._energy_tensor_plan import (
    BoundEnergyTensors,
    EnergyTensorPlan,
    ScoringTensorParameters,
    _AttachHeavyGrad,
)
from tmol.utility import resolve_device
from tmol_core.pack.annealing import DEFAULT_ANNEAL_TRAJECTORIES
from tmol_core.scoring.tensor_store import (
    BaseEnergyTensorStore,
    BaseEnergyTensorStoreWriter,
)

_exec_streams: dict[int, list[torch.cuda.Stream]] = {}
_prefetch_streams: dict[int, tuple[torch.cuda.Stream, threading.Lock]] = {}
_STREAM_GUARD = threading.Lock()


def _get_exec_streams(device: torch.device, count: int) -> list[torch.cuda.Stream]:
    idx = 0 if device.index is None else int(device.index)
    with _STREAM_GUARD:
        pool = _exec_streams.setdefault(idx, [])
        while len(pool) < count:
            pool.append(torch.cuda.Stream(device=device))
        return pool[:count]


def _pose_streams(
    keys: Sequence[str], pool: Sequence[torch.cuda.Stream]
) -> list[torch.cuda.Stream | None]:
    """Keep repeated uses of a bound plan and its lazy buffers on one stream."""
    if not pool:
        return [None] * len(keys)
    by_key = {key: pool[i % len(pool)] for i, key in enumerate(dict.fromkeys(keys))}
    return [by_key[key] for key in keys]


def _get_prefetch_stream(
    device: torch.device,
) -> tuple[torch.cuda.Stream, threading.Lock]:
    idx = 0 if device.index is None else int(device.index)
    with _STREAM_GUARD:
        if idx not in _prefetch_streams:
            _prefetch_streams[idx] = (
                torch.cuda.Stream(device=device),
                threading.Lock(),
            )
        return _prefetch_streams[idx]


class _EnergyTensorStoreWriter(BaseEnergyTensorStoreWriter):
    _plan_cls = EnergyTensorPlan
    _param_cls = ScoringTensorParameters

    def _pose_from_file(self, path: str | Path, device: Any) -> Any:
        from tmol.io._pose_stack_from_biotite import pose_stack_from_file

        return pose_stack_from_file(
            path, optimize_hydrogens=False, device=resolve_device(device)
        )


class EnergyTensorStore(BaseEnergyTensorStore):
    """Dataset-scale precompiled energy store with GPU LRU and async prefetch."""

    _writer_cls = _EnergyTensorStoreWriter
    _plan_cls = EnergyTensorPlan
    _param_cls = ScoringTensorParameters

    _parameter_suffixes = (".bin", ".pt")

    @staticmethod
    def _resolve_score_dtype(dtype: torch.dtype | None) -> torch.dtype:
        score_dtype = torch.float64 if dtype is None else dtype
        if score_dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        return score_dtype

    def _init_backend_streams(self) -> None:
        if self.prefetch_workers > 0 and self.device.type == "cuda":
            self._prefetch_stream, self._stream_lock = _get_prefetch_stream(self.device)
        else:
            self._prefetch_stream, self._stream_lock = None, threading.Lock()

    def _is_gpu_device(self) -> bool:
        return self.device.type == "cuda"

    @classmethod
    def _resolve_cls_device(cls, device: Any) -> torch.device:
        return torch.empty(0, device=resolve_device(device)).device

    @classmethod
    def _default_bound_dtype(cls, sample: Any) -> torch.dtype:
        return getattr(
            sample,
            "_score_dtype",
            getattr(getattr(sample, "scorer", None), "_dtype", torch.float64),
        )

    def _load_parameters(
        self,
        ppath: Path,
        expected_rid: str,
        target_dev: torch.device,
        max_parameter_bytes: int,
        score_dtype: torch.dtype,
    ) -> ScoringTensorParameters:
        params = super()._load_parameters(
            ppath, expected_rid, target_dev, max_parameter_bytes, score_dtype
        )
        if score_dtype == torch.float64:
            for k, v in params._tables.items():
                if v.dtype == torch.float32:
                    params._tables_f64[k] = v.double()
        return params

    def _load_plan_worker(self, key: str) -> tuple[EnergyTensorPlan, Any]:
        row, pin = self.rows[key], self.device.type == "cuda"
        parsed = EnergyTensorPlan._load_host(
            self._record_dir(key, row),
            row["record"],
            self.runtime_id,
            max_bytes=self.max_batch_bytes,
            pin_memory=pin,
        )
        if pin and self._prefetch_stream is not None:
            with (
                self._stream_lock,
                torch.cuda.device(self.device),
                torch.cuda.stream(self._prefetch_stream),
            ):
                plan = EnergyTensorPlan._from_host(
                    parsed, self.runtime_id, non_blocking=True, device=self.device
                )
                ev = torch.cuda.Event()
                ev.record(self._prefetch_stream)
            return plan, ev
        return (
            EnergyTensorPlan._from_host(
                parsed, self.runtime_id, non_blocking=False, device=self.device
            ),
            None,
        )

    def _wait_worker_event(self, ev: Any) -> None:
        torch.cuda.current_stream(self.device).wait_event(ev)

    def acquire_batch(self, keys: Sequence[str]) -> dict[str, BoundEnergyTensors]:
        with torch.no_grad():
            return super().acquire_batch(keys)

    def _score_batch(
        self,
        keys: list[str],
        bounds: list[BoundEnergyTensors],
        heavies: list[torch.Tensor],
        seeds: list[int],
        *,
        sum_terms: bool,
        apply_weights: bool,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        from tmol.pack._tensor_opth import _BoundTensorOptH, _run_batch_opth_inplace

        parallel = (
            self.device.type == "cuda"
            and sum_terms
            and len(keys) > 1
            and not torch.cuda.is_current_stream_capturing()
        )
        pool = (
            _get_exec_streams(self.device, min(len(keys), self.cuda_streams))
            if parallel and self.cuda_streams > 1
            else []
        )
        streams = _pose_streams(keys, pool)
        if pool:
            caller = torch.cuda.current_stream(self.device)
            for stream in pool:
                stream.wait_stream(caller)
            for h, stream in zip(heavies, streams, strict=True):
                h.record_stream(stream)

        comps = []
        if parallel and all(
            isinstance(b, BoundEnergyTensors)
            and (b._opth is None or isinstance(b._opth, _BoundTensorOptH))
            for b in bounds
        ):
            with torch.no_grad():
                for b, h, stream in zip(bounds, heavies, streams, strict=True):
                    with torch.cuda.stream(stream):
                        comps.append(
                            b._leaf(h.detach().to(torch.float32), _check_finite=False)
                        )
                _run_batch_opth_inplace(
                    [b._opth for b in bounds],
                    comps,
                    [b._hydrogen for b in bounds],
                    seeds,
                    DEFAULT_ANNEAL_TRAJECTORIES,
                    streams,
                    self._pack_batch,
                )

        results = []
        for i, (b, h, stream) in enumerate(zip(bounds, heavies, streams, strict=True)):
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                if comps:
                    with torch.no_grad():
                        live = comps[i].to(b._score_dtype)
                        live[0, b.source_heavy_to_packed] = h.detach().to(
                            b._score_dtype
                        )
                    result = b._eval_whole_pose(
                        live,
                        needs_grad=torch.is_grad_enabled() and h.requires_grad,
                        sum_terms=True,
                        apply_weights=apply_weights,
                    )
                else:
                    result = b._score_pose_unchecked(
                        h,
                        seeds[i],
                        sum_terms=sum_terms,
                        apply_weights=apply_weights,
                        _fork_rng=False,
                    )
                results.append(result)
        if pool:
            for stream in pool:
                caller.wait_stream(stream)
            for energy, grad in results:
                energy.record_stream(caller)
                if grad is not None:
                    grad.record_stream(caller)
        return results

    def score_batch(
        self,
        keys: Sequence[str],
        heavy_coords: Sequence[torch.Tensor] | torch.Tensor,
        seed: int | Sequence[int] = 0,
        *,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        key_list, bounds, heavies, seeds = self._prepare_batch(
            keys,
            heavy_coords,
            seed,
            is_padded_array=isinstance(heavy_coords, torch.Tensor),
        )
        results = self._score_batch(
            key_list,
            bounds,
            heavies,
            seeds,
            sum_terms=sum_terms,
            apply_weights=apply_weights,
        )

        energies, grads = [], []
        for h, (e, g) in zip(heavies, results, strict=True):
            if sum_terms and e.ndim:
                e = e.squeeze(0)
            elif not sum_terms and e.ndim == 2:
                e = e.squeeze(-1)
            if g is not None:
                grads.append(g.reshape(-1))
                e = _AttachHeavyGrad.apply(h, e, g)
            energies.append(e)
        out = torch.stack(energies)
        e_ok = torch.isfinite(out.detach()).all()
        h_ok = torch.isfinite(
            torch.cat([h.detach().reshape(-1) for h in heavies])
        ).all()
        if not bool(
            e_ok
            & h_ok
            & (True if not grads else torch.isfinite(torch.cat(grads)).all())
        ):
            raise ValueError(
                "Nonfinite coordinates, energy, or gradient in score_batch"
            )
        return out

    __call__ = score_batch


_EnergyTensorStoreWriter._store_cls = EnergyTensorStore
