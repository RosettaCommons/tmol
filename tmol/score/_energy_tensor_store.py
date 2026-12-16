"""PyTorch precompiled EnergyTensorStore over shared BaseEnergyTensorStore."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
import threading
from typing import Any

import torch

from tmol.score._energy_tensor_plan import (
    BoundEnergyTensors,
    EnergyTensorPlan,
    ScoringTensorParameters,
    _AttachHeavyGrad,
    _resolve_torch_score_dtype,
)
from tmol_core.scoring.tensor_store import BaseEnergyTensorStore, run_batch_opth
from tmol_core.io.methyl_branches import MethylBranch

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


def _normalize_methyl(keys, bounds, heavies, plans):
    """Cache only host topology with each versioned plan, never the permutation."""
    from tmol.io import normalize_methyl_branches_batch, prepare_methyl_branch_indices

    unique = dict(zip(keys, bounds, strict=True))
    cached = {k: b._methyl for k, b in unique.items()}
    missing = {
        k: b.source_heavy_to_packed
        for k, b in unique.items()
        if b._methyl is None or b._methyl[0] != plans[k]
    }
    if missing:
        # Stage all new mappings in one transfer, including with the LRU disabled.
        with torch.inference_mode(False):
            flat = torch.cat(tuple(missing.values())).cpu()
            rows = flat.split([len(m) for m in missing.values()])
            for key, row in zip(missing, rows, strict=True):
                plan = tuple(plans[key])
                cached[key] = unique[key]._methyl = (
                    plan,
                    row,
                    prepare_methyl_branch_indices(row, plan),
                )
    branches, maps, prepared = zip(*(cached[k] for k in keys), strict=True)
    return normalize_methyl_branches_batch(
        heavies, maps, branches, prepared=prepared, return_permutations=False
    )[0]


class EnergyTensorStore(BaseEnergyTensorStore):
    """Dataset-scale precompiled energy store with GPU LRU and async prefetch."""

    _plan_cls = EnergyTensorPlan
    _param_cls = ScoringTensorParameters

    _parameter_suffixes = (".bin", ".pt")

    _resolve_score_dtype = staticmethod(_resolve_torch_score_dtype)

    def _init_backend_streams(self) -> None:
        if self.prefetch_workers > 0 and self.device.type == "cuda":
            self._prefetch_stream, self._stream_lock = _get_prefetch_stream(self.device)
        else:
            self._prefetch_stream, self._stream_lock = None, threading.Lock()

    def _is_gpu_device(self) -> bool:
        return self.device.type == "cuda"

    def _prepare_parameters(self, parameters, score_dtype):
        if score_dtype == torch.float64:
            for key in parameters._tables:
                parameters._resolve(key, score_dtype)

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
        # Cached indices need version counters even when validation loads them first.
        with torch.inference_mode(False), torch.no_grad():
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
        parallel = (
            self.device.type == "cuda"
            and sum_terms
            and len(keys) > 1
            and not torch.cuda.is_current_stream_capturing()
        )
        count = min(len(set(keys)), self.cuda_streams) if parallel else 0
        pool = _get_exec_streams(self.device, count) if count > 1 else []
        streams = _pose_streams(keys, pool)
        if pool:
            caller = torch.cuda.current_stream(self.device)
            for stream in pool:
                stream.wait_stream(caller)
            for h, stream in zip(heavies, streams, strict=True):
                h.record_stream(stream)

        comps = []
        if parallel and all(isinstance(b, BoundEnergyTensors) for b in bounds):
            heavies = [
                b._score_input(h, sum_terms)
                for b, h in zip(bounds, heavies, strict=True)
            ]
            for b, h, stream in zip(bounds, heavies, streams, strict=True):
                with torch.cuda.stream(stream):
                    comps.append(b._leaf(h.float(), _check_finite=False))
            run_batch_opth(bounds, comps, seeds, self._pack_batch, streams=streams)

        results = []
        for i, (b, h, stream) in enumerate(zip(bounds, heavies, streams, strict=True)):
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                results.append(
                    b._score_pose_unchecked(
                        h,
                        seeds[i],
                        sum_terms=sum_terms,
                        apply_weights=apply_weights,
                        completed=comps[i] if comps else None,
                    )
                )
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
        methyl_branches: Mapping[str, tuple[MethylBranch, ...]] | None = None,
        sum_terms: bool = True,
        apply_weights: bool = True,
    ) -> torch.Tensor:
        """Score a batch in key order, optionally normalizing VAL/LEU labels.

        Pass float32 or float64 coordinates in angstroms as [n_heavy, 3] per key
        or [batch, max_n_heavy, 3] with ignored trailing padding. Returns scores
        of shape [batch] or [batch, n_score_types] when ``sum_terms=False``.
        """
        key_list, bounds, heavies, seeds = self._prepare_batch(
            keys,
            heavy_coords,
            seed,
            is_padded_array=isinstance(heavy_coords, torch.Tensor),
        )
        if methyl_branches:
            heavies = _normalize_methyl(key_list, bounds, heavies, methyl_branches)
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
