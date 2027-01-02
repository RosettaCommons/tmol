"""Reusable OptH masks, annotation snapshots and topology guards."""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import attr

from tmol_core.pack.input_completion import prepare_input_completion_task
from tmol_core.pack.task import SetPackerTask
from tmol_core.pose.bond_separation import InterBlockBondsep

if TYPE_CHECKING:
    from tmol_core.pack.samplers import OptHSamplerBase
    from tmol_core.pose.pose_stack import PoseStack
    from tmol_core.runtime import Array, Backend

_MISSING = object()
_TOPOLOGY_CHANGED = "Prepared OptH topology changed"


def _is_seq(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _is_pair(val: Any) -> bool:
    return _is_seq(val) and len(val) == 2


def _is_allowed_annotation_name(name: Any, allowed: frozenset[str]) -> bool:
    try:
        return isinstance(name, str) and name in allowed
    except TypeError:
        return False


def topology_arrays(value: Any) -> tuple[Array, ...]:
    if isinstance(value, InterBlockBondsep):
        return value.near_blocks, value.bondsep
    return (value,)


def require_arrays_equal(
    backend: Backend, checks: Sequence[tuple[str, Any, Any, Any]], prefix: str
) -> None:
    """Batch accelerator comparisons into one host read."""
    pending = []
    for name, actual, expected, dtype in checks:
        a_t, e_t = topology_arrays(actual), topology_arrays(expected)
        if len(a_t) != len(e_t):
            raise ValueError(f"{prefix}: {name}")
        for a, e in zip(a_t, e_t, strict=True):
            if (
                not backend.is_array(a)
                or not backend.is_array(e)
                or backend.is_tracer(a)
                or backend.is_tracer(e)
                or a.device != e.device
                or a.shape != e.shape
                or a.dtype != (e.dtype if dtype is None else dtype)
            ):
                raise ValueError(f"{prefix}: {name}")
            if a is e:
                continue
            equal = (a == e).all()
            if backend.device_kind(a.device) != "cpu":
                pending.append((name, equal))
            elif not equal:
                raise ValueError(f"{prefix}: {name}")
    if pending:
        results = backend.to_numpy(backend.stack([ok for _, ok in pending]))
        for (name, _), ok in zip(pending, results, strict=True):
            if not ok:
                raise ValueError(f"{prefix}: {name}")


class PreparedOptHBase:
    """Shared setup for replaying a finalized task on new coordinates."""

    _pose_fields = ("block_coord_offset", "block_type_ind", "inter_residue_connections")
    _common_fields = frozenset(
        "rotamer_kinforest _opth_sampler_key mc_fingerprints".split()
    )
    _residue_fields = _common_fields | frozenset(
        "opth_sampler_cache _mc_fingerprint_annotations "
        "_mc_sampler_labels _mc_sampler_aliases".split()
    )
    _packed_fields = _common_fields | {"opth_sample_cache", "_opth_sampler_host_cache"}
    _required_snapshot_keys = frozenset(
        "protocol packed_block_types topology bondsep "
        "coordinate_shape flip_NHQ sampler_id annotations".split()
    )

    def _capture_layout(self, pose_stack: PoseStack, frontend: str) -> Backend:
        backend = pose_stack._backend()
        if backend.name != frontend or backend.is_tracer(pose_stack.coords):
            raise TypeError(f"Prepared OptH requires an eager {frontend} pose")
        self._pbt = pose_stack.packed_block_types
        self._chem_db = self._pbt.chem_db
        self._shape, self.device = tuple(pose_stack.coords.shape), pose_stack.device
        self._topology_by_name = {
            **{n: getattr(pose_stack, n) for n in self._pose_fields},
            "chain_id": pose_stack._chain_id,
        }
        self._bondsep = pose_stack.inter_block_bondsep
        return backend

    def _topology_arrays(self) -> Iterator[tuple[str, Array]]:
        for name, value in self._topology_by_name.items():
            if name != "chain_id" or value is not None:
                yield name, value
        for array in topology_arrays(self._bondsep):
            yield "inter_block_bondsep", array

    def _prepare_task(
        self,
        pose_stack: PoseStack,
        sampler: OptHSamplerBase,
        state: Mapping[str, Any] | None,
    ) -> None:
        self._sampler, self._flip_NHQ = sampler, sampler.flip_NHQ
        if state is not None:
            self._validate_state(pose_stack, state, self._flip_NHQ)
        task = prepare_input_completion_task(
            pose_stack, None, opth=sampler, has_missing_atoms=False
        )
        self._unprepared_task = task
        self._task = SetPackerTask.from_packer_task(task)
        self.enabled = len(self._task.allowed_bt_pose) > 0

    def _capture_annotations(self, state: Mapping[str, Any] | None) -> None:
        pbt = self._pbt
        if state is not None:
            prev_id, cur_id = state["sampler_id"], id(self._sampler)

            def remap(m: Mapping[int, Any]) -> dict[int, Any]:
                return {cur_id if k == prev_id else k: v for k, v in m.items()}

            for owner, values in state["annotations"]:
                for name, value in values:
                    if name == "_mc_sampler_aliases":
                        value = remap(value)
                    elif owner is pbt and name == "mc_fingerprints":
                        value = attr.evolve(
                            value, sampler_mapping=remap(value.sampler_mapping)
                        )
                    setattr(owner, name, value)
        self._annotations = tuple(
            (
                owner,
                tuple(
                    (n, v)
                    for n in names
                    if (v := getattr(owner, n, _MISSING)) is not _MISSING
                ),
            )
            for owner, names in self._annotation_owners(pbt)
        )

    @classmethod
    def _annotation_owners(cls, pbt: Any) -> tuple[tuple[Any, frozenset[str]], ...]:
        return (
            *((rt, cls._residue_fields) for rt in pbt.active_block_types),
            (pbt, cls._packed_fields),
        )

    def _apply_annotations(self) -> None:
        for owner, values in self._annotations:
            for name, value in values:
                setattr(owner, name, value)

    def _snapshot(self, topo: Mapping[str, Any], bondsep: Any) -> dict[str, Any]:
        return {
            "protocol": "prepared_opth_annotations_v1",
            "packed_block_types": self._pbt,
            "topology": topo,
            "bondsep": bondsep,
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
        checks = [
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
        require_arrays_equal(pose_stack._backend(), checks, prefix)

        owners = cls._annotation_owners(pose_stack.packed_block_types)
        malformed = "Prepared OptH snapshot annotations are malformed"
        diff_owners = "Prepared OptH snapshot annotations have different owners"
        annotations = state["annotations"]
        if not _is_seq(annotations):
            raise ValueError(malformed)
        if len(owners) != len(annotations):
            raise ValueError(diff_owners)
        for (owner, allowed), entry in zip(owners, annotations):
            if not _is_pair(entry):
                raise ValueError(malformed)
            expected, values = entry
            if owner is not expected:
                raise ValueError(diff_owners)
            if not _is_seq(values):
                raise ValueError(malformed)
            if any(
                not _is_pair(p) or not _is_allowed_annotation_name(p[0], allowed)
                for p in values
            ):
                raise ValueError(
                    "Prepared OptH snapshot contains an unsupported annotation attribute"
                )

    def _check_layout(self, pose_stack: PoseStack) -> None:
        if (
            pose_stack.packed_block_types is not self._pbt
            or self._pbt.chem_db is not self._chem_db
            or pose_stack.inter_block_bondsep is not self._bondsep
            or tuple(pose_stack.coords.shape) != self._shape
            or pose_stack.device != self.device
            or pose_stack.coords.device != self.device
        ):
            raise ValueError(
                "Prepared OptH requires its original topology, coordinate layout and device"
            )
        for name, tensor in self._topology_by_name.items():
            if (
                getattr(pose_stack, "_chain_id" if name == "chain_id" else name)
                is not tensor
            ):
                raise ValueError(f"{_TOPOLOGY_CHANGED}: {name}")
