"""Reusable topology setup for coordinate-only hydrogen optimization."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch

from tmol.pack._packer_task import PackerTask, PackerPalette, SetPackerTask
from tmol.pack.rotamer._opth_sampler import OptHSampler
from tmol.pack.rotamer._build_rotamers import _annotate_everything
from tmol.utility.weak_identity_cache import (
    _cuda_devices,
    _record_cuda_readiness,
    _wait_for_cuda_readiness,
)

if TYPE_CHECKING:
    from tmol.pose._pose_stack import PoseStack


class PreparedOptHTask:
    """Prepare fixed-chemistry OptH once, then pack fresh coordinates normally.

    Pass this object as the task to ``pack_rotamers``. Only task construction
    and chemical annotations are reused. Conformer coordinates, interaction
    energies and annealing are recomputed on every call. The pose must retain
    the same immutable topology objects; replacing coordinates is supported.

    The captured annotations belong to this task's exact chemical database and
    sampler. Reinstating them also handles alternating other packer tasks on
    the same packed types. Score-function annotations are never overwritten.
    Like ordinary packing on shared annotation owners, calls must be serialized
    on the host. This object is process/device local, not a portable archive.
    """

    _pose_fields = (
        "block_coord_offset",
        "block_coord_offset64",
        "block_type_ind",
        "block_type_ind64",
        "inter_residue_connections",
        "inter_residue_connections64",
        "chain_id",
        "chain_id64",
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
        "_opth_sampler_key",
        "mc_fingerprints",
    )

    enabled: bool

    def __init__(
        self,
        pose_stack: PoseStack,
        state: Mapping[str, Any] | None = None,
        *,
        flip_NHQ: bool = True,
    ) -> None:
        self._pbt = pose_stack.packed_block_types
        self._chem_db = self._pbt.chem_db
        self._topology = tuple(
            (name, getattr(pose_stack, name), getattr(pose_stack, name)._version)
            for name in self._pose_fields
        )
        self._bondsep = pose_stack.inter_block_bondsep
        self._bondsep_versions = (
            self._bondsep.near_blocks._version,
            self._bondsep.bondsep._version,
        )
        self._shape = tuple(pose_stack.coords.shape)
        self._device = pose_stack.device
        self._sampler = OptHSampler(flip_NHQ=flip_NHQ)
        self._flip_NHQ = flip_NHQ
        if state is not None:
            self._validate_state(pose_stack, state, flip_NHQ)
        task = PackerTask(pose_stack, PackerPalette())
        types = pose_stack.block_type_ind64
        defines_rotamers = getattr(
            self._sampler,
            "defines_rotamers_for_block_types",
            None,
        ) or getattr(self._sampler, "defines_rotamers_for_bts")
        enabled = (types >= 0) & defines_rotamers(self._pbt, types.clamp_min(0))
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
            # Only instance aliases change when a qualified snapshot is decoded.
            # The retained chemistry and tensor plans are the same objects as
            # those in the decoded PoseStack/context.
            import attr

            previous = state["sampler_id"]
            current = id(self._sampler)
            for owner, values in state["annotations"]:
                for name, value in values:
                    if name == "_mc_sampler_aliases":
                        value = {
                            current if key == previous else key: item
                            for key, item in value.items()
                        }
                    elif owner is self._pbt and name == "mc_fingerprints":
                        mapping = {
                            current if key == previous else key: item
                            for key, item in value.sampler_mapping.items()
                        }
                        value = attr.evolve(value, sampler_mapping=mapping)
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

    def _check_topology_versions(self) -> None:
        if self._bondsep_versions != (
            self._bondsep.near_blocks._version,
            self._bondsep.bondsep._version,
        ):
            raise ValueError("Prepared OptH topology changed: inter_block_bondsep")
        for name, tensor, version in self._topology:
            if tensor._version != version:
                raise ValueError(f"Prepared OptH topology changed: {name}")

    def snapshot(self) -> dict[str, Any]:
        """Return static state for a trusted, version-bound topology archive.

        Archive this together with its pose/context so shared chemical objects
        keep their identity. The caller owns format/version qualification and
        serialization of TMol chemical objects; this is not a portable model
        file or a cache for coordinate-dependent conformers/energies.
        """
        self._check_topology_versions()
        _wait_for_cuda_readiness(self._readiness)
        return {
            "protocol": "prepared_opth_annotations_v1",
            "packed_block_types": self._pbt,
            "topology": {name: tensor for name, tensor, _ in self._topology},
            "bondsep": self._bondsep,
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
            or state["bondsep"] is not pose_stack.inter_block_bondsep
            or state["coordinate_shape"] != tuple(pose_stack.coords.shape)
            or state["flip_NHQ"] != flip_NHQ
            or type(state["sampler_id"]) is not int
        ):
            raise ValueError(
                "Prepared OptH snapshot has different chemistry, topology or settings"
            )
        topology = state["topology"]
        if not isinstance(topology, Mapping) or any(
            name not in topology for name in cls._pose_fields
        ):
            raise ValueError("Prepared OptH snapshot topology is incomplete")
        for name in cls._pose_fields:
            actual, expected = getattr(pose_stack, name), topology[name]
            if (
                not isinstance(expected, torch.Tensor)
                or actual.device != expected.device
                or actual.dtype != expected.dtype
                or not torch.equal(actual, expected)
            ):
                raise ValueError(f"Prepared OptH snapshot topology differs: {name}")
        owners = [
            *(
                (rt, cls._residue_fields)
                for rt in pose_stack.packed_block_types.active_block_types
            ),
            (pose_stack.packed_block_types, cls._packed_fields),
        ]
        annotations = state["annotations"]
        if not isinstance(annotations, Sequence) or isinstance(
            annotations, (str, bytes)
        ):
            raise ValueError("Prepared OptH snapshot annotations are malformed")
        if len(owners) != len(annotations):
            raise ValueError("Prepared OptH snapshot annotations have different owners")
        for (owner, allowed), entry in zip(owners, annotations):
            if (
                not isinstance(entry, Sequence)
                or isinstance(entry, (str, bytes))
                or len(entry) != 2
            ):
                raise ValueError("Prepared OptH snapshot annotations are malformed")
            expected, values = entry
            if owner is not expected:
                raise ValueError(
                    "Prepared OptH snapshot annotations have different owners"
                )
            if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
                raise ValueError("Prepared OptH snapshot annotations are malformed")
            if any(
                not isinstance(pair, Sequence)
                or isinstance(pair, (str, bytes))
                or len(pair) != 2
                or pair[0] not in allowed
                for pair in values
            ):
                raise ValueError(
                    "Prepared OptH snapshot contains an unsupported annotation attribute"
                )
        cuda_devices = _cuda_devices(tuple(values for _, values in annotations))
        if any(device != pose_stack.device for device in cuda_devices):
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
            or pose_stack.device != self._device
        ):
            raise ValueError(
                "Prepared OptH requires its original topology, coordinate layout and device"
            )
        self._check_topology_versions()
        for name, tensor, _ in self._topology:
            if getattr(pose_stack, name) is not tensor:
                raise ValueError(f"Prepared OptH topology changed: {name}")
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
