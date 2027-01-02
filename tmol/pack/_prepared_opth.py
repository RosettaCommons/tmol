"""Reusable topology setup for coordinate-only hydrogen optimization."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from tmol.pack.rotamer._build_rotamers import _annotate_everything
from tmol.pack.rotamer._samplers import OptHSampler
from tmol.score.common._scoring_module import _reusable_setup
from tmol.utility._device import _numpy_from_tensors
from tmol.utility.weak_identity_cache import (
    _cuda_devices,
    _record_cuda_readiness,
    _wait_for_cuda_readiness,
)
from tmol_core.pack.prepared_opth import (
    PreparedOptHBase,
    _TOPOLOGY_CHANGED,
    require_arrays_equal,
    topology_arrays,
)
from tmol_core.pack.task import SetPackerTask
from tmol_core.pose.bond_separation import InterBlockBondsep, compact_dense_bondsep

if TYPE_CHECKING:
    from tmol_core.pose.pose_stack import PoseStack


def _clone_val(val: Any) -> Any:
    if isinstance(val, InterBlockBondsep):
        return InterBlockBondsep(
            near_blocks=_clone_val(val.near_blocks), bondsep=_clone_val(val.bondsep)
        )
    return None if val is None else val.detach().clone()


def _clone_topology(topo: Mapping[str, Any], sep: Any) -> tuple[dict[str, Any], Any]:
    with torch.inference_mode(False):
        return {n: _clone_val(t) for n, t in topo.items()}, _clone_val(sep)


def _live_cache_value(
    cache: Mapping[str, Any], key: str, backend: Any, *sources: Any
) -> Any:
    """Return the cached value ``PoseStack`` would currently serve, or None."""
    if (hit := cache.get(key)) is None:
        return None
    previous, saved_versions, value = hit
    if len(previous) != len(sources) or any(
        old is not new or (ver := backend.array_version(new)) is None or ver != saved
        for old, new, saved in zip(previous, sources, saved_versions)
    ):
        return None
    return value


class PreparedOptHTask(PreparedOptHBase):
    """Prepare fixed-chemistry OptH once, then pack fresh coordinates normally."""

    device: torch.device
    enabled: bool

    @_reusable_setup
    def __init__(
        self,
        pose_stack: PoseStack,
        state: Mapping[str, Any] | None = None,
        *,
        flip_NHQ: bool = True,
    ) -> None:
        backend = self._capture_layout(pose_stack, "torch")

        def track(name: str, tensor: Any) -> tuple[str, torch.Tensor, int]:
            if (version := backend.array_version(tensor)) is None:
                raise ValueError(
                    f"Prepared OptH requires {name} to be a PyTorch tensor "
                    "created outside torch.inference_mode()"
                )
            return name, tensor, version

        self._all_versions = tuple(track(n, t) for n, t in self._topology_arrays())
        self._topology_snapshot, self._bondsep_snapshot = _clone_topology(
            self._topology_by_name, self._bondsep
        )
        self._expected_derived: dict[str, Any] = {}
        self._verified_derived: dict[
            str, tuple[tuple[torch.Tensor, ...], tuple[int, ...]]
        ] = {}
        self._check_derived_caches(pose_stack)
        had_bti64 = "block_type_ind64" in self._verified_derived
        self._prepare_task(pose_stack, OptHSampler(flip_NHQ=flip_NHQ), state)
        types = pose_stack.block_type_ind64
        if not had_bti64 and (ver := backend.array_version(types)) is not None:
            self._verified_derived["block_type_ind64"] = ((types,), (ver,))
        if state is None:
            _annotate_everything(
                self._chem_db, tuple(self._task.conformer_samplers), self._pbt
            )
        self._capture_annotations(state)
        self._readiness = _record_cuda_readiness(
            tuple(values for _, values in self._annotations)
        )

    def _expected_derived_value(self, name: str) -> tuple[Any, torch.dtype | None]:
        topo = self._topology_snapshot
        if name.endswith("64"):
            base = name[:-2]
            src = topo.get(base)
            if src is None and base == "chain_id":
                src = self._expected_derived_value("chain_id")[0]
            if src is not None:
                return src, torch.int64
        if (expected := self._expected_derived.get(name)) is not None:
            return expected, None
        with torch.inference_mode(False):
            if name == "chain_id":
                from tmol_core.io.chain_deduction import (
                    chain_indices,
                    connection_masks,
                )

                bti, irc = _numpy_from_tensors(
                    topo["block_type_ind"], topo["inter_residue_connections"]
                )
                masks = connection_masks(
                    self._pbt.active_block_types, self._pbt.max_n_conn
                )
                expected = torch.as_tensor(
                    chain_indices(bti, irc, masks),
                    dtype=torch.int32,
                    device=self.device,
                )
            elif name == "inter_block_bondsep":
                near, dist = compact_dense_bondsep(
                    self._bondsep_snapshot.detach().cpu().numpy()
                )
                expected = InterBlockBondsep(
                    near_blocks=torch.as_tensor(near, device=self.device),
                    bondsep=torch.as_tensor(dist, device=self.device),
                )
            else:
                raise KeyError(name)
        self._expected_derived[name] = expected
        return expected, None

    def _check_derived_caches(self, pose_stack: PoseStack) -> None:
        """Reject in-place mutations to cached int64, chain_id or bondsep views."""
        backend, i64, topo = (
            pose_stack._backend(),
            pose_stack._i64_cache,
            pose_stack._topo_cache,
        )

        def live(cache: Mapping[str, Any], key: str, *sources: Any) -> Any:
            return _live_cache_value(cache, key, backend, *sources)

        entries = {
            f"{f}64": live(c, f"{f}64", getattr(pose_stack, f))
            for f, c in zip(self._pose_fields, (i64, i64, topo), strict=True)
        }
        if (chain := pose_stack._chain_id) is None:
            chain = entries["chain_id"] = live(
                pose_stack._rot_cache,
                "_derived_chain_id",
                pose_stack.block_type_ind,
                pose_stack.inter_residue_connections,
            )
        if chain is not None:
            entries["chain_id64"] = live(i64, "chain_id64", chain)
        if not isinstance(sep := pose_stack.inter_block_bondsep, InterBlockBondsep):
            entries["inter_block_bondsep"] = live(topo, "_sparse_bondsep", sep)
        checks, to_record = [], {}
        for name, cached in entries.items():
            if cached is None:
                continue
            actual = topology_arrays(cached)
            versions = tuple(backend.array_version(t) for t in actual)
            verified = self._verified_derived.get(name)
            if (
                verified is not None
                and len(actual) == len(verified[0])
                and all(a is v for a, v in zip(actual, verified[0]))
            ):
                if versions != verified[1]:
                    raise ValueError(f"{_TOPOLOGY_CHANGED}: {name}")
                continue
            checks.append((name, cached, *self._expected_derived_value(name)))
            if None not in versions:
                to_record[name] = actual, versions
        if checks:
            require_arrays_equal(backend, checks, _TOPOLOGY_CHANGED)
            self._verified_derived.update(to_record)

    def _check_topology_versions(self) -> None:
        for name, tensor, version in self._all_versions:
            if tensor._version != version:
                raise ValueError(f"{_TOPOLOGY_CHANGED}: {name}")

    def snapshot(self) -> dict[str, Any]:
        """Return static state for a trusted, version-bound topology archive."""
        self._check_topology_versions()
        _wait_for_cuda_readiness(self._readiness)
        topo, bondsep = _clone_topology(self._topology_snapshot, self._bondsep_snapshot)
        return self._snapshot(topo, bondsep)

    @classmethod
    def _validate_state(
        cls, pose_stack: PoseStack, state: Mapping[str, Any], flip_NHQ: bool
    ) -> None:
        super()._validate_state(pose_stack, state, flip_NHQ)
        annotations = state["annotations"]
        if any(
            d != pose_stack.device
            for d in _cuda_devices(tuple(v for _, v in annotations))
        ):
            raise ValueError(
                "Prepared OptH snapshot annotations are on a different device"
            )

    def bind(self, pose_stack: PoseStack) -> SetPackerTask:
        """Reject topology edits rather than silently reusing a stale task."""
        self._check_layout(pose_stack)
        self._check_topology_versions()
        self._check_derived_caches(pose_stack)
        return self._task

    def _restore_annotations(
        self, pose_stack: PoseStack, task: SetPackerTask, chem_db: Any
    ) -> None:
        if self.bind(pose_stack) is not task or chem_db is not self._chem_db:
            raise ValueError("Prepared OptH task or chemical database changed")
        _wait_for_cuda_readiness(self._readiness)
        self._apply_annotations()
