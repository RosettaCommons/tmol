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
from tmol_core.scoring.tensor_store import SqliteRowMap as _SqliteRowMap  # noqa: F401
from tmol_core.scoring.tensor_store import atomic_json as _atomic_json  # noqa: F401

_exec_streams: dict[int, list[torch.cuda.Stream]] = {}
_prefetch_streams: dict[int, tuple[torch.cuda.Stream, threading.Lock]] = {}
_STREAM_GUARD = threading.Lock()


def _get_exec_streams(device: torch.device, count: int) -> list[torch.cuda.Stream]:
    idx = 0 if device.index is None else int(device.index)
    with _STREAM_GUARD:
        pool = _exec_streams.setdefault(idx, [])
        while len(pool) < count:
            pool.append(torch.cuda.Stream(device=device))
        return list(pool[:count])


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


def _merge_parameter_shards(root: Path, expected_rid: str) -> ScoringTensorParameters:
    sdir = root / "parameter_shards"
    roots = [
        p for p in (root / "parameters.bin", root / "parameters.pt") if p.is_file()
    ]
    shards = roots + (
        sorted(
            p for pat in ("parameters*.bin", "parameters*.pt") for p in sdir.glob(pat)
        )
        if sdir.is_dir()
        else []
    )
    if not shards:
        raise FileNotFoundError(f"No parameter shards found under {root}")
    merged, cpu = ScoringTensorParameters(expected_rid), torch.device("cpu")
    for sf in shards:
        merged._tables.update(
            ScoringTensorParameters.load(sf, expected_rid, device=cpu)._tables
        )
    return merged


class _EnergyTensorStoreWriter(BaseEnergyTensorStoreWriter):
    _plan_cls = EnergyTensorPlan
    _param_cls = ScoringTensorParameters

    def _load_existing_shard_params(self) -> None:
        legacy_pt = self._shard_param_path.with_suffix(".pt")
        src = (
            self._shard_param_path
            if self._shard_param_path.is_file()
            else (legacy_pt if legacy_pt.is_file() else None)
        )
        if src is not None:
            loaded = ScoringTensorParameters.load(
                src, self.runtime_id, device=torch.device("cpu")
            )
            self.parameters._tables.update(loaded._tables)

    def _param_table_count(self) -> int:
        return len(self.parameters._tables)

    def _resolve_device(self, device: Any) -> torch.device:
        return torch.empty(0, device=resolve_device(device)).device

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

    def __init__(
        self,
        root: str | Path,
        *,
        max_cached_gpu_bytes: int = 512 * 2**20,
        max_batch_bytes: int = 512 * 2**20,
        max_parameter_bytes: int = 512 * 2**20,
        prefetch_workers: int = 4,
        cuda_streams: int = 4,
        runtime_id: str | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> None:
        if any(
            type(b) is not int or b < 1
            for b in (max_batch_bytes, max_parameter_bytes, cuda_streams)
        ):
            raise ValueError("Byte budgets and cuda_streams must be positive integers")
        if any(
            type(n) is not int or n < 0
            for n in (max_cached_gpu_bytes, prefetch_workers)
        ):
            raise ValueError("max_cached_gpu_bytes and prefetch_workers must be >= 0")
        score_dtype = torch.float64 if dtype is None else dtype
        if score_dtype not in (torch.float32, torch.float64):
            raise ValueError("dtype must be torch.float32 or torch.float64")
        target_dev = torch.empty(0, device=resolve_device(device)).device
        self._init_store_common(
            root,
            max_cached_gpu_bytes=max_cached_gpu_bytes,
            max_batch_bytes=max_batch_bytes,
            max_parameter_bytes=max_parameter_bytes,
            prefetch_workers=prefetch_workers,
            cuda_streams=cuda_streams,
            runtime_id=runtime_id,
            score_dtype=score_dtype,
            target_dev=target_dev,
        )

    def _init_backend_streams(self) -> None:
        if self.prefetch_workers > 0 and self.device.type == "cuda":
            self._prefetch_stream, self._stream_lock = _get_prefetch_stream(self.device)
        else:
            self._prefetch_stream, self._stream_lock = None, threading.Lock()

    def _is_gpu_device(self) -> bool:
        return self.device.type == "cuda"

    @classmethod
    def _merge_parameter_shards(
        cls, root: Path, expected_rid: str
    ) -> ScoringTensorParameters:
        return _merge_parameter_shards(root, expected_rid)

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
        params = ScoringTensorParameters.load(
            ppath,
            expected_rid,
            max_bytes=max_parameter_bytes,
            device=target_dev,
            _verify_keys=False,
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

    def _score_batch_fast_waves(
        self,
        bounds: list[BoundEnergyTensors],
        heavies: list[torch.Tensor],
        seeds: list[int],
        *,
        apply_weights: bool,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        from tmol.pack._tensor_opth import _run_batch_opth_inplace

        n_streams = min(len(bounds), max(self.cuda_streams, 1))
        streams = _get_exec_streams(self.device, n_streams) if n_streams > 1 else []
        caller = torch.cuda.current_stream(self.device)
        for s in streams:
            s.wait_stream(caller)

        comps: list[torch.Tensor] = []
        with torch.no_grad():
            for i, (b, h) in enumerate(zip(bounds, heavies, strict=True)):
                es = streams[i % len(streams)] if streams else None
                if es is not None:
                    h.record_stream(es)
                with (
                    torch.cuda.device(self.device) if es is not None else nullcontext()
                ), (torch.cuda.stream(es) if es is not None else nullcontext()):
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
            )

        grad_enabled = torch.is_grad_enabled()
        results: list[tuple[torch.Tensor, torch.Tensor | None]] = []
        for i, (b, h, comp) in enumerate(zip(bounds, heavies, comps, strict=True)):
            es = streams[i % len(streams)] if streams else None
            with (
                torch.cuda.device(self.device) if es is not None else nullcontext(),
                torch.cuda.stream(es) if es is not None else nullcontext(),
            ):
                with torch.no_grad():
                    dt = b._score_dtype
                    live = comp.to(dt)
                    live[0, b.source_heavy_to_packed] = h.detach().to(dt)
                results.append(
                    b._eval_whole_pose(
                        live,
                        needs_grad=grad_enabled and h.requires_grad,
                        sum_terms=True,
                        apply_weights=apply_weights,
                    )
                )
        for s in streams:
            caller.wait_stream(s)
        for e_i, g_i in results:
            e_i.record_stream(caller)
            if g_i is not None:
                g_i.record_stream(caller)
        return results

    def _score_batch_per_pose(
        self,
        key_list: list[str],
        unique: tuple[str, ...],
        bounds: list[Any],
        heavies: list[torch.Tensor],
        seeds: list[int],
        *,
        sum_terms: bool,
        apply_weights: bool,
    ) -> list[tuple[torch.Tensor, torch.Tensor | None]]:
        use_streams = (
            self.device.type == "cuda"
            and sum_terms
            and len(key_list) > 1
            and self.cuda_streams > 1
            and not torch.cuda.is_current_stream_capturing()
        )
        streams = (
            _get_exec_streams(self.device, min(len(unique), self.cuda_streams))
            if use_streams
            else []
        )
        caller = torch.cuda.current_stream(self.device) if streams else None
        for s in streams:
            s.wait_stream(caller)  # type: ignore[arg-type]
        by_key = (
            {uk: streams[i % len(streams)] for i, uk in enumerate(unique)}
            if streams
            else {}
        )
        results = []
        for k, b, h, s_seed in zip(key_list, bounds, heavies, seeds, strict=True):
            if (es := by_key.get(k)) is not None:
                h.record_stream(es)
            with (
                torch.cuda.device(self.device) if es is not None else nullcontext(),
                torch.cuda.stream(es) if es is not None else nullcontext(),
            ):
                results.append(
                    b._score_pose_unchecked(
                        h,
                        s_seed,
                        sum_terms=sum_terms,
                        apply_weights=apply_weights,
                        _fork_rng=False,
                    )
                )
        for s in streams:
            caller.wait_stream(s)  # type: ignore[union-attr]
        if caller is not None:
            for e_i, g_i in results:
                e_i.record_stream(caller)
                if g_i is not None:
                    g_i.record_stream(caller)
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
        from tmol.pack._tensor_opth import _BoundTensorOptH

        key_list, coord_items, seeds, is_padded = self._unpack_batch_inputs(
            keys,
            heavy_coords,
            seed,
            is_padded_array=isinstance(heavy_coords, torch.Tensor),
        )
        unique = tuple(dict.fromkeys(key_list))
        staged = self.acquire_batch(unique)
        bounds = [staged[k] for k in key_list]
        heavies = [
            b._normalize_heavy(
                c[: b.source_heavy_to_packed.numel()] if is_padded else c
            )
            for b, c in zip(bounds, coord_items, strict=True)
        ]
        use_fast = (
            self.device.type == "cuda"
            and sum_terms
            and len(key_list) > 1
            and not torch.cuda.is_current_stream_capturing()
            and all(
                isinstance(b, BoundEnergyTensors)
                and (b._opth is None or isinstance(b._opth, _BoundTensorOptH))
                for b in bounds
            )
        )
        results = (
            self._score_batch_fast_waves(
                bounds, heavies, seeds, apply_weights=apply_weights
            )
            if use_fast
            else self._score_batch_per_pose(
                key_list,
                unique,
                bounds,
                heavies,
                seeds,
                sum_terms=sum_terms,
                apply_weights=apply_weights,
            )
        )

        raw_e = [
            (
                e.squeeze(0)
                if (sum_terms and e.ndim > 0 and e.shape[0] == 1)
                else (
                    e.squeeze(-1)
                    if (not sum_terms and e.ndim == 2 and e.shape[-1] == 1)
                    else e
                )
            )
            for e, _ in results
        ]
        grads = [g.reshape(-1) for _, g in results if g is not None]
        e_ok = torch.isfinite(torch.stack([e.detach() for e in raw_e])).all()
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
        return torch.stack(
            [
                _AttachHeavyGrad.apply(h, eo, g) if g is not None else eo
                for h, eo, (_, g) in zip(heavies, raw_e, results, strict=True)
            ],
            dim=0,
        )

    __call__ = score_batch


_EnergyTensorStoreWriter._store_cls = EnergyTensorStore
