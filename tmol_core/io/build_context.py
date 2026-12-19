"""Unified immutable structure-independent pose construction context."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

from tmol_core.runtime import backend_for_pose


@dataclass(frozen=True)
class PoseBuildContext:
    """Immutable chemistry & parameter context reusable across pose builds.

    Works identically for both PyTorch and JAX backends; lazy scoring/packing
    helpers resolve through the backend owning ``packed_block_types``.
    """

    parameter_database: Any
    packed_block_types: Any
    canonical_ordering: Any = None
    restype_set: Any = None
    fragment_definitions: tuple[Any, ...] = ()
    ligand_names: dict[str, str] = field(default_factory=dict)
    cut_covalent_partners: frozenset[str] = frozenset()

    def _pbt_backend_and_device(self):
        pbt = self.packed_block_types
        be = backend_for_pose(pbt)
        dev = getattr(pbt, "device", None)
        if dev is None:
            dev = be.device_of(pbt.n_atoms)
        return be, dev

    @cached_property
    def _packing_score_function(self) -> Any:
        be, dev = self._pbt_backend_and_device()
        return be.beta2016_score_function(param_db=self.parameter_database, device=dev)

    @cached_property
    def _opth_score_function(self) -> Any:
        be, dev = self._pbt_backend_and_device()
        return be.opth_score_function(self.parameter_database, device=dev)

    @cached_property
    def _dunbrack_sampler(self) -> Any:
        be, dev = self._pbt_backend_and_device()
        return be.dunbrack_sampler(self.parameter_database, device=dev)

    @cached_property
    def _na_sampler(self) -> Any:
        be, dev = self._pbt_backend_and_device()
        return be.na_sampler(self.parameter_database, device=dev)
