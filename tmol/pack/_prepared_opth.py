"""Reusable topology setup for coordinate-only hydrogen optimization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import attr
import torch

from tmol.pack.rotamer._build_rotamers import _annotate_everything
from tmol.pack.rotamer._samplers import OptHSampler
from tmol.score.common._scoring_module import _reusable_setup
from tmol.utility.weak_identity_cache import (
    _cuda_devices,
    _record_cuda_readiness,
    _wait_for_cuda_readiness,
)
from tmol_core.pack.task import PackerPalette, PackerTask, SetPackerTask
from tmol_core.pose.bond_separation import InterBlockBondsep, compact_dense_bondsep

if TYPE_CHECKING:
    from tmol_core.pose.pose_stack import PoseStack


def _is_seq(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _clone_tensor(tensor: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode(False):
        return tensor.detach().clone()


def _to_int64(tensor: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode(False):
        return tensor.detach().to(torch.int64)


def _clone_bondsep(sep: Any) -> Any:
    if isinstance(sep, InterBlockBondsep):
        return InterBlockBondsep(
            near_blocks=_clone_tensor(sep.near_blocks),
            bondsep=_clone_tensor(sep.bondsep),
        )
    return _clone_tensor(sep)


def _tensors_equal(actual: Any, expected: Any) -> bool:
    return (
        isinstance(actual, torch.Tensor)
        and isinstance(expected, torch.Tensor)
        and actual.device == expected.device
        and actual.dtype == expected.dtype
        and actual.shape == expected.shape
        and torch.equal(actual, expected)
    )


def _bondsep_equal(actual: Any, expected: Any) -> bool:
    if isinstance(expected, InterBlockBondsep):
        return (
            isinstance(actual, InterBlockBondsep)
            and _tensors_equal(actual.near_blocks, expected.near_blocks)
            and _tensors_equal(actual.bondsep, expected.bondsep)
        )
    return _tensors_equal(actual, expected)


def _live_cache_value(
    cache: Mapping[str, Any], key: str, backend: Any, *sources: Any
) -> Any:
    """Return the cached value ``PoseStack`` would currently serve, or None."""
    hit = cache.get(key)
    if hit is None:
        return None
    previous, saved_versions, value = hit
    versions = tuple(map(backend.array_version, sources))
    if None in versions or saved_versions != versions:
        return None
    if len(previous) != len(sources) or any(
        old is not new for old, new in zip(previous, sources)
    ):
        return None
    return value


def _derive_chain_id(
    pbt: Any,
    block_type_ind: torch.Tensor,
    inter_residue_connections: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    from tmol_core.io.chain_deduction import chain_indices, connection_masks

    derived = chain_indices(
        block_type_ind.detach().cpu().numpy(),
        inter_residue_connections.detach().cpu().numpy(),
        connection_masks(pbt.active_block_types, pbt.max_n_conn),
    )
    with torch.inference_mode(False):
        return torch.as_tensor(derived, dtype=torch.int32, device=device)


def _derive_sparse_bondsep(
    dense_bondsep: torch.Tensor, device: torch.device
) -> InterBlockBondsep:
    near, dist = compact_dense_bondsep(dense_bondsep.detach().cpu().numpy())
    with torch.inference_mode(False):
        return InterBlockBondsep(
            near_blocks=torch.as_tensor(near, device=device),
            bondsep=torch.as_tensor(dist, device=device),
        )


class PreparedOptHTask:
    """Prepare fixed-chemistry OptH once, then pack fresh coordinates normally.

    Retains topology annotations for repeated ``pack_rotamers`` calls on a live
    ``PoseStack`` (including ``flip_NHQ=True`` and custom score functions). For
    heavy-atom-only differentiable scoring or batched dataset training, prefer
    ``EnergyTensorPlan`` or ``EnergyTensorStore``.
    """

    _pose_fields = (
        "block_coord_offset",
        "block_type_ind",
        "inter_residue_connections",
    )
    _residue_fields = (
        "rotamer_kinforest",
        "opth_sampler_cache",
        "_opth_sampler_key",
        "_mc_fingerprint_annotations",
        "mc_fingerprints",
        "_mc_sampler_labels",
        "_mc_sampler_aliases",
    )
    _packed_fields = (
        "rotamer_kinforest",
        "opth_sample_cache",
        "_opth_sampler_host_cache",
        "_opth_sampler_key",
        "mc_fingerprints",
    )
    _required_snapshot_keys = frozenset(
        {
            "protocol",
            "packed_block_types",
            "topology",
            "bondsep",
            "coordinate_shape",
            "flip_NHQ",
            "sampler_id",
            "annotations",
        }
    )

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
        self._pbt = pose_stack.packed_block_types
        self._chem_db = self._pbt.chem_db
        backend = pose_stack._backend()

        def track(name, tensor):
            version = backend.array_version(tensor)
            if version is None:
                raise ValueError(
                    f"Prepared OptH requires {name} to be a PyTorch tensor "
                    "created outside torch.inference_mode()"
                )
            return name, tensor, version

        self._has_chain_id = pose_stack._chain_id is not None
        topology = [
            track(name, getattr(pose_stack, name)) for name in self._pose_fields
        ]
        if self._has_chain_id:
            topology.append(track("chain_id", pose_stack._chain_id))
        self._topology = tuple(topology)
        self._topology_snapshots: dict[str, torch.Tensor | None] = {
            name: _clone_tensor(tensor) for name, tensor, _ in self._topology
        }
        if not self._has_chain_id:
            self._topology_snapshots["chain_id"] = None
        self._bondsep = sep = pose_stack.inter_block_bondsep
        distances = (
            (sep.near_blocks, sep.bondsep)
            if isinstance(sep, InterBlockBondsep)
            else (sep,)
        )
        self._bondsep_versions = tuple(
            track("inter_block_bondsep", t) for t in distances
        )
        self._bondsep_snapshot = _clone_bondsep(sep)
        self._shape = tuple(pose_stack.coords.shape)
        self.device = pose_stack.device
        self._expected_derived: dict[str, Any] = {
            f"{name}64": _to_int64(self._topology_snapshots[name])
            for name in self._pose_fields
        }
        if self._has_chain_id:
            self._expected_derived["chain_id64"] = _to_int64(
                self._topology_snapshots["chain_id"]
            )
        self._verified_derived: dict[str, Any] = {}
        self._check_derived_caches(pose_stack)
        self._sampler = OptHSampler(flip_NHQ=flip_NHQ)
        self._flip_NHQ = flip_NHQ
        if state is not None:
            self._validate_state(pose_stack, state, flip_NHQ)
        task = PackerTask(pose_stack, PackerPalette())
        types = pose_stack.block_type_ind64
        self._check_derived_caches(pose_stack)
        enabled = (types >= 0) & self._sampler.defines_rotamers_for_block_types(
            self._pbt, types.clamp_min(0)
        )
        task.restrict_to_repacking()
        task.add_conformer_sampler_by_block_mask(self._sampler, enabled)
        task.disable_packing_by_block_mask((types >= 0) & ~enabled)
        self.enabled = bool(enabled.any())
        self._unprepared_task = task
        self._task = SetPackerTask.from_packer_task(task)
        if state is None:
            _annotate_everything(
                self._chem_db, tuple(self._task.conformer_samplers), self._pbt
            )
        else:
            prev_id, cur_id = state["sampler_id"], id(self._sampler)
            for owner, values in state["annotations"]:
                for name, value in values:
                    if name == "_mc_sampler_aliases":
                        value = {
                            cur_id if k == prev_id else k: v for k, v in value.items()
                        }
                    elif owner is self._pbt and name == "mc_fingerprints":
                        value = attr.evolve(
                            value,
                            sampler_mapping={
                                cur_id if k == prev_id else k: v
                                for k, v in value.sampler_mapping.items()
                            },
                        )
                    setattr(owner, name, value)
        self._annotations = tuple(
            (
                owner,
                tuple(
                    (name, getattr(owner, name))
                    for name in names
                    if hasattr(owner, name)
                ),
            )
            for owner, names in [
                *((rt, self._residue_fields) for rt in self._pbt.active_block_types),
                (self._pbt, self._packed_fields),
            ]
        )
        self._readiness = _record_cuda_readiness(
            tuple(values for _, values in self._annotations)
        )

    def _expected_derived_value(self, name: str) -> Any:
        expected = self._expected_derived.get(name)
        if expected is not None:
            return expected
        if name == "chain_id":
            expected = _derive_chain_id(
                self._pbt,
                self._topology_snapshots["block_type_ind"],
                self._topology_snapshots["inter_residue_connections"],
                self.device,
            )
            self._expected_derived["chain_id"] = expected
            return expected
        if name == "chain_id64":
            chain_id = self._expected_derived_value("chain_id")
            expected = _to_int64(chain_id)
            self._expected_derived["chain_id64"] = expected
            return expected
        if name == "inter_block_bondsep":
            expected = _derive_sparse_bondsep(self._bondsep_snapshot, self.device)
            self._expected_derived["inter_block_bondsep"] = expected
            return expected
        raise KeyError(name)

    def _check_derived_tensor(self, name: str, cached: Any, backend: Any) -> None:
        verified = self._verified_derived.get(name)
        version = (
            backend.array_version(cached) if isinstance(cached, torch.Tensor) else None
        )
        if verified is not None:
            prev_tensor, prev_version = verified
            if cached is prev_tensor:
                if version == prev_version:
                    return
                raise ValueError(f"Prepared OptH topology changed: {name}")
        expected = self._expected_derived_value(name)
        if not _tensors_equal(cached, expected):
            raise ValueError(f"Prepared OptH topology changed: {name}")
        if version is not None:
            self._verified_derived[name] = (cached, version)

    def _check_derived_bondsep(self, cached: Any, backend: Any) -> None:
        name = "inter_block_bondsep"
        verified = self._verified_derived.get(name)
        if isinstance(cached, InterBlockBondsep):
            v_near = backend.array_version(cached.near_blocks)
            v_dist = backend.array_version(cached.bondsep)
        else:
            v_near = v_dist = None
        if verified is not None:
            (prev_near, prev_near_v), (prev_dist, prev_dist_v) = verified
            if (
                isinstance(cached, InterBlockBondsep)
                and cached.near_blocks is prev_near
                and cached.bondsep is prev_dist
            ):
                if v_near == prev_near_v and v_dist == prev_dist_v:
                    return
                raise ValueError(f"Prepared OptH topology changed: {name}")
        expected = self._expected_derived_value(name)
        if not _bondsep_equal(cached, expected):
            raise ValueError(f"Prepared OptH topology changed: {name}")
        if v_near is not None and v_dist is not None:
            self._verified_derived[name] = (
                (cached.near_blocks, v_near),
                (cached.bondsep, v_dist),
            )

    def _check_derived_caches(self, pose_stack: PoseStack) -> None:
        """Reject in-place mutations to cached int64, chain_id or bondsep views."""
        backend = pose_stack._backend()
        for name, cache, key, src in (
            (
                "block_coord_offset64",
                pose_stack._i64_cache,
                "block_coord_offset64",
                pose_stack.block_coord_offset,
            ),
            (
                "block_type_ind64",
                pose_stack._i64_cache,
                "block_type_ind64",
                pose_stack.block_type_ind,
            ),
            (
                "inter_residue_connections64",
                pose_stack._topo_cache,
                "inter_residue_connections64",
                pose_stack.inter_residue_connections,
            ),
        ):
            cached = _live_cache_value(cache, key, backend, src)
            if cached is not None:
                self._check_derived_tensor(name, cached, backend)

        derived_chain = None
        if pose_stack._chain_id is None:
            derived_chain = _live_cache_value(
                pose_stack._rot_cache,
                "_derived_chain_id",
                backend,
                pose_stack.block_type_ind,
                pose_stack.inter_residue_connections,
            )
            if derived_chain is not None:
                self._check_derived_tensor("chain_id", derived_chain, backend)
        chain_src = (
            pose_stack._chain_id if pose_stack._chain_id is not None else derived_chain
        )
        if chain_src is not None:
            cached_chain64 = _live_cache_value(
                pose_stack._i64_cache, "chain_id64", backend, chain_src
            )
            if cached_chain64 is not None:
                self._check_derived_tensor("chain_id64", cached_chain64, backend)

        if not isinstance(pose_stack.inter_block_bondsep, InterBlockBondsep):
            cached_sparse = _live_cache_value(
                pose_stack._topo_cache,
                "_sparse_bondsep",
                backend,
                pose_stack.inter_block_bondsep,
            )
            if cached_sparse is not None:
                self._check_derived_bondsep(cached_sparse, backend)

    def _check_topology_versions(self) -> None:
        for name, tensor, version in self._topology + self._bondsep_versions:
            if tensor._version != version:
                raise ValueError(f"Prepared OptH topology changed: {name}")

    def snapshot(self) -> dict[str, Any]:
        """Return static state for a trusted, version-bound topology archive."""
        self._check_topology_versions()
        _wait_for_cuda_readiness(self._readiness)
        topology = {
            name: (None if tensor is None else _clone_tensor(tensor))
            for name, tensor in self._topology_snapshots.items()
        }
        return {
            "protocol": "prepared_opth_annotations_v1",
            "packed_block_types": self._pbt,
            "topology": topology,
            "bondsep": _clone_bondsep(self._bondsep_snapshot),
            "coordinate_shape": self._shape,
            "flip_NHQ": self._flip_NHQ,
            "sampler_id": id(self._sampler),
            "annotations": self._annotations,
        }

    @classmethod
    def _validate_state(
        cls, pose_stack: PoseStack, state: Mapping[str, Any], flip_NHQ: bool
    ) -> None:
        if (
            not isinstance(state, Mapping)
            or not cls._required_snapshot_keys <= state.keys()
            or state["protocol"] != "prepared_opth_annotations_v1"
            or state["packed_block_types"] is not pose_stack.packed_block_types
            or state["coordinate_shape"] != tuple(pose_stack.coords.shape)
            or state["flip_NHQ"] != flip_NHQ
            or type(state["sampler_id"]) is not int
        ):
            raise ValueError(
                "Prepared OptH snapshot has different chemistry, topology or settings"
            )
        topology = state["topology"]
        if (
            not isinstance(topology, Mapping)
            or any(name not in topology for name in cls._pose_fields)
            or "chain_id" not in topology
        ):
            raise ValueError("Prepared OptH snapshot topology is incomplete")
        for name in cls._pose_fields:
            actual, expected = getattr(pose_stack, name), topology[name]
            if not _tensors_equal(actual, expected):
                raise ValueError(f"Prepared OptH snapshot topology differs: {name}")
        actual_chain = pose_stack._chain_id
        expected_chain = topology["chain_id"]
        if expected_chain is None:
            if actual_chain is not None:
                raise ValueError("Prepared OptH snapshot topology differs: chain_id")
        elif actual_chain is None or not _tensors_equal(actual_chain, expected_chain):
            raise ValueError("Prepared OptH snapshot topology differs: chain_id")
        if not _bondsep_equal(pose_stack.inter_block_bondsep, state["bondsep"]):
            raise ValueError(
                "Prepared OptH snapshot topology differs: inter_block_bondsep"
            )
        owners = [
            *(
                (rt, cls._residue_fields)
                for rt in pose_stack.packed_block_types.active_block_types
            ),
            (pose_stack.packed_block_types, cls._packed_fields),
        ]
        annotations = state["annotations"]
        if not _is_seq(annotations):
            raise ValueError("Prepared OptH snapshot annotations are malformed")
        if len(owners) != len(annotations):
            raise ValueError("Prepared OptH snapshot annotations have different owners")
        for (owner, allowed), entry in zip(owners, annotations):
            if not _is_seq(entry) or len(entry) != 2:
                raise ValueError("Prepared OptH snapshot annotations are malformed")
            expected, values = entry
            if owner is not expected:
                raise ValueError(
                    "Prepared OptH snapshot annotations have different owners"
                )
            if not _is_seq(values):
                raise ValueError("Prepared OptH snapshot annotations are malformed")
            if any(
                not _is_seq(pair) or len(pair) != 2 or pair[0] not in allowed
                for pair in values
            ):
                raise ValueError(
                    "Prepared OptH snapshot contains an unsupported annotation attribute"
                )
        if any(
            d != pose_stack.device
            for d in _cuda_devices(tuple(v for _, v in annotations))
        ):
            raise ValueError(
                "Prepared OptH snapshot annotations are on a different device"
            )

    def bind(self, pose_stack: PoseStack) -> SetPackerTask:
        """Reject topology edits rather than silently reusing a stale task."""
        if (
            pose_stack.packed_block_types is not self._pbt
            or self._pbt.chem_db is not self._chem_db
            or pose_stack.inter_block_bondsep is not self._bondsep
            or tuple(pose_stack.coords.shape) != self._shape
            or pose_stack.device != self.device
        ):
            raise ValueError(
                "Prepared OptH requires its original topology, coordinate layout and device"
            )
        if (pose_stack._chain_id is not None) != self._has_chain_id:
            raise ValueError("Prepared OptH topology changed: chain_id")
        self._check_topology_versions()
        for name, tensor, _ in self._topology:
            actual = (
                pose_stack._chain_id
                if name == "chain_id"
                else getattr(pose_stack, name)
            )
            if actual is not tensor:
                raise ValueError(f"Prepared OptH topology changed: {name}")
        self._check_derived_caches(pose_stack)
        return self._task

    def _restore_annotations(
        self, pose_stack: PoseStack, task: SetPackerTask, chem_db: Any
    ) -> None:
        if self.bind(pose_stack) is not task or chem_db is not self._chem_db:
            raise ValueError("Prepared OptH task or chemical database changed")
        _wait_for_cuda_readiness(self._readiness)
        for owner, values in self._annotations:
            for name, value in values:
                setattr(owner, name, value)
