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

_MISSING = object()


def _is_seq(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _clone_val(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, InterBlockBondsep):
        return InterBlockBondsep(
            near_blocks=_clone_val(val.near_blocks),
            bondsep=_clone_val(val.bondsep),
        )
    return val.detach().clone()


def _tracked_tensors(obj: Any) -> tuple[torch.Tensor, ...] | None:
    if isinstance(obj, InterBlockBondsep):
        pair = (obj.near_blocks, obj.bondsep)
        return pair if all(isinstance(t, torch.Tensor) for t in pair) else None
    return (obj,) if isinstance(obj, torch.Tensor) else None


def _require_tensors_equal(
    checks: Sequence[tuple[str, Any, Any, torch.dtype | None]], prefix: str
) -> None:
    """Validate tensor or bondsep values, batching CUDA comparisons into one sync."""
    cuda_checks: list[tuple[str, torch.Tensor]] = []
    for name, actual, expected, dtype in checks:
        a_t, e_t = _tracked_tensors(actual), _tracked_tensors(expected)
        if (
            a_t is None
            or e_t is None
            or isinstance(actual, InterBlockBondsep)
            != isinstance(expected, InterBlockBondsep)
        ):
            raise ValueError(f"{prefix}: {name}")
        for a, e in zip(a_t, e_t, strict=True):
            if (
                a.device != e.device
                or a.shape != e.shape
                or a.dtype != (e.dtype if dtype is None else dtype)
            ):
                raise ValueError(f"{prefix}: {name}")
            if a.device.type == "cuda":
                cuda_checks.append((name, (a == e).all()))
            elif not bool((a == e).all()):
                raise ValueError(f"{prefix}: {name}")
    if cuda_checks:
        results = torch.stack([ok for _, ok in cuda_checks]).cpu().tolist()
        for (name, _), ok in zip(cuda_checks, results):
            if not ok:
                raise ValueError(f"{prefix}: {name}")


def _is_allowed_annotation_name(name: Any, allowed: frozenset[str]) -> bool:
    try:
        return isinstance(name, str) and name in allowed
    except TypeError:
        return False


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


class PreparedOptHTask:
    """Prepare fixed-chemistry OptH once, then pack fresh coordinates normally.

    Retains topology annotations for repeated ``pack_rotamers`` calls on a live
    ``PoseStack`` (including ``flip_NHQ=True`` and custom score functions). For
    heavy-atom-only differentiable scoring or batched dataset training, prefer
    ``EnergyTensorPlan`` or ``EnergyTensorStore``.
    """

    _pose_fields = ("block_coord_offset", "block_type_ind", "inter_residue_connections")
    _residue_fields = frozenset(
        (
            "rotamer_kinforest",
            "opth_sampler_cache",
            "_opth_sampler_key",
            "_mc_fingerprint_annotations",
            "mc_fingerprints",
            "_mc_sampler_labels",
            "_mc_sampler_aliases",
        )
    )
    _packed_fields = frozenset(
        (
            "rotamer_kinforest",
            "opth_sample_cache",
            "_opth_sampler_host_cache",
            "_opth_sampler_key",
            "mc_fingerprints",
        )
    )
    _required_snapshot_keys = frozenset(
        (
            "protocol",
            "packed_block_types",
            "topology",
            "bondsep",
            "coordinate_shape",
            "flip_NHQ",
            "sampler_id",
            "annotations",
        )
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

        def track(name: str, tensor: Any) -> tuple[str, torch.Tensor, int]:
            if (version := backend.array_version(tensor)) is None:
                raise ValueError(
                    f"Prepared OptH requires {name} to be a PyTorch tensor "
                    "created outside torch.inference_mode()"
                )
            return name, tensor, version

        self._topology_by_name: dict[str, torch.Tensor | None] = {
            **{n: getattr(pose_stack, n) for n in self._pose_fields},
            "chain_id": pose_stack._chain_id,
        }
        self._bondsep = sep = pose_stack.inter_block_bondsep
        if (bondsep_tensors := _tracked_tensors(sep)) is None:
            raise ValueError(
                "Prepared OptH requires inter_block_bondsep to be a PyTorch tensor "
                "or InterBlockBondsep"
            )
        self._all_versions = tuple(
            track(n, t)
            for n, t in self._topology_by_name.items()
            if n != "chain_id" or t is not None
        ) + tuple(track("inter_block_bondsep", t) for t in bondsep_tensors)
        with torch.inference_mode(False):
            self._topology_snapshot = {
                n: _clone_val(t) for n, t in self._topology_by_name.items()
            }
            self._bondsep_snapshot = _clone_val(sep)
        self._shape = tuple(pose_stack.coords.shape)
        self.device = pose_stack.device
        self._expected_derived: dict[str, Any] = {}
        self._verified_derived: dict[
            str, tuple[tuple[torch.Tensor, ...], tuple[int, ...]]
        ] = {}
        self._check_derived_caches(pose_stack)
        self._sampler = OptHSampler(flip_NHQ=flip_NHQ)
        self._flip_NHQ = flip_NHQ
        if state is not None:
            self._validate_state(pose_stack, state, flip_NHQ)
        had_bti64 = "block_type_ind64" in self._verified_derived
        task = PackerTask(pose_stack, PackerPalette())
        types = pose_stack.block_type_ind64
        if not had_bti64 and (ver := backend.array_version(types)) is not None:
            self._verified_derived["block_type_ind64"] = ((types,), (ver,))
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

            def remap(m: Mapping[int, Any]) -> dict[int, Any]:
                return {cur_id if k == prev_id else k: v for k, v in m.items()}

            for owner, values in state["annotations"]:
                for name, value in values:
                    if name == "_mc_sampler_aliases":
                        value = remap(value)
                    elif owner is self._pbt and name == "mc_fingerprints":
                        value = attr.evolve(
                            value, sampler_mapping=remap(value.sampler_mapping)
                        )
                    setattr(owner, name, value)
        self._annotations = tuple(
            (
                owner,
                tuple(
                    (name, val)
                    for name in names
                    if (val := getattr(owner, name, _MISSING)) is not _MISSING
                ),
            )
            for owner, names in self._annotation_owners(self._pbt)
        )
        self._readiness = _record_cuda_readiness(
            tuple(values for _, values in self._annotations)
        )

    @classmethod
    def _annotation_owners(cls, pbt: Any) -> tuple[tuple[Any, frozenset[str]], ...]:
        return (
            *((rt, cls._residue_fields) for rt in pbt.active_block_types),
            (pbt, cls._packed_fields),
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
        if name == "chain_id":
            from tmol_core.io.chain_deduction import chain_indices, connection_masks

            bti = topo["block_type_ind"].detach().cpu().numpy()
            irc = topo["inter_residue_connections"].detach().cpu().numpy()
            derived = chain_indices(
                bti,
                irc,
                connection_masks(self._pbt.active_block_types, self._pbt.max_n_conn),
            )
            with torch.inference_mode(False):
                expected = torch.as_tensor(
                    derived, dtype=torch.int32, device=self.device
                )
        elif name == "inter_block_bondsep":
            near, dist = compact_dense_bondsep(
                self._bondsep_snapshot.detach().cpu().numpy()
            )
            with torch.inference_mode(False):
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
        backend = pose_stack._backend()
        i64, topo = pose_stack._i64_cache, pose_stack._topo_cache
        bti, irc = pose_stack.block_type_ind, pose_stack.inter_residue_connections

        def live(cache: Mapping[str, Any], key: str, *srcs: Any) -> Any:
            return _live_cache_value(cache, key, backend, *srcs)

        derived_chain = (
            None
            if pose_stack._chain_id is not None
            else live(pose_stack._rot_cache, "_derived_chain_id", bti, irc)
        )
        chain_src = (
            derived_chain if pose_stack._chain_id is None else pose_stack._chain_id
        )
        sep = pose_stack.inter_block_bondsep
        entries = (
            *(
                (f"{f}64", live(c, f"{f}64", getattr(pose_stack, f)))
                for f, c in (
                    ("block_coord_offset", i64),
                    ("block_type_ind", i64),
                    ("inter_residue_connections", topo),
                )
            ),
            ("chain_id", derived_chain),
            (
                "chain_id64",
                None if chain_src is None else live(i64, "chain_id64", chain_src),
            ),
            (
                "inter_block_bondsep",
                (
                    None
                    if isinstance(sep, InterBlockBondsep)
                    else live(topo, "_sparse_bondsep", sep)
                ),
            ),
        )
        checks: list[tuple[str, Any, Any, torch.dtype | None]] = []
        to_record: list[tuple[str, tuple[torch.Tensor, ...], tuple[int, ...]]] = []
        for name, cached in entries:
            if cached is None:
                continue
            if (actual := _tracked_tensors(cached)) is None:
                raise ValueError(f"Prepared OptH topology changed: {name}")
            versions = tuple(backend.array_version(t) for t in actual)
            verified = self._verified_derived.get(name)
            if (
                verified is not None
                and len(actual) == len(verified[0])
                and all(a is v for a, v in zip(actual, verified[0]))
            ):
                if versions != verified[1]:
                    raise ValueError(f"Prepared OptH topology changed: {name}")
                continue
            checks.append((name, cached, *self._expected_derived_value(name)))
            if None not in versions:
                to_record.append((name, actual, versions))
        if checks:
            _require_tensors_equal(checks, "Prepared OptH topology changed")
            for name, actual, versions in to_record:
                self._verified_derived[name] = (actual, versions)

    def _check_topology_versions(self) -> None:
        for name, tensor, version in self._all_versions:
            if tensor._version != version:
                raise ValueError(f"Prepared OptH topology changed: {name}")

    def snapshot(self) -> dict[str, Any]:
        """Return static state for a trusted, version-bound topology archive."""
        self._check_topology_versions()
        _wait_for_cuda_readiness(self._readiness)
        with torch.inference_mode(False):
            return {
                "protocol": "prepared_opth_annotations_v1",
                "packed_block_types": self._pbt,
                "topology": {
                    n: _clone_val(t) for n, t in self._topology_snapshot.items()
                },
                "bondsep": _clone_val(self._bondsep_snapshot),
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
        if not isinstance(topology, Mapping) or any(
            name not in topology for name in (*cls._pose_fields, "chain_id")
        ):
            raise ValueError("Prepared OptH snapshot topology is incomplete")

        prefix = "Prepared OptH snapshot topology differs"
        actual_chain, expected_chain = pose_stack._chain_id, topology["chain_id"]
        if (expected_chain is None) != (actual_chain is None):
            raise ValueError(f"{prefix}: chain_id")
        checks: list[tuple[str, Any, Any, torch.dtype | None]] = [
            *((n, getattr(pose_stack, n), topology[n], None) for n in cls._pose_fields),
            (
                "inter_block_bondsep",
                pose_stack.inter_block_bondsep,
                state["bondsep"],
                None,
            ),
        ]
        if expected_chain is not None:
            checks.append(("chain_id", actual_chain, expected_chain, None))
        _require_tensors_equal(checks, prefix)

        owners = cls._annotation_owners(pose_stack.packed_block_types)
        malformed = "Prepared OptH snapshot annotations are malformed"
        diff_owners = "Prepared OptH snapshot annotations have different owners"
        annotations = state["annotations"]
        if not _is_seq(annotations):
            raise ValueError(malformed)
        if len(owners) != len(annotations):
            raise ValueError(diff_owners)
        for (owner, allowed), entry in zip(owners, annotations):
            if not _is_seq(entry) or len(entry) != 2:
                raise ValueError(malformed)
            expected, values = entry
            if owner is not expected:
                raise ValueError(diff_owners)
            if not _is_seq(values):
                raise ValueError(malformed)
            if any(
                not _is_seq(p)
                or len(p) != 2
                or not _is_allowed_annotation_name(p[0], allowed)
                for p in values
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
        self._check_topology_versions()
        for name, tensor in self._topology_by_name.items():
            attr_name = "_chain_id" if name == "chain_id" else name
            if getattr(pose_stack, attr_name) is not tensor:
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
