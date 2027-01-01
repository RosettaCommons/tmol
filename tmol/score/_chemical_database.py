import functools

import attr
import numpy
import pandas
import torch

from tmol.types._array import NDArray
from tmol.types._attrs import ValidateAttrs
from tmol.types._tensor import TensorGroup
from tmol.types._torch import Tensor
from tmol.utility import resolve_device
from tmol_core.chemical import ChemicalDatabase
from tmol_core.scoring.atom_types import (
    HYBRIDIZATION_NAMES,
    AcceptorHybridization,
    atom_type_lookup,
    atom_type_parameters,
    block_type_indices,
)

# Retain the historical pandas lookup on the public enum.
AcceptorHybridization._index = pandas.Index(HYBRIDIZATION_NAMES)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class AtomTypeParams(TensorGroup, ValidateAttrs):
    """Packed donor, acceptor, hydrogen, and hybridization atom-type flags."""

    is_acceptor: Tensor[bool][...]
    acceptor_hybridization: Tensor[torch.int32][...]
    is_donor: Tensor[bool][...]
    is_hydrogen: Tensor[bool][...]
    is_hydroxyl: Tensor[bool][...]
    is_polarh: Tensor[bool][...]


@attr.s(frozen=True, slots=True, auto_attribs=True)
class AtomTypeParamResolver(ValidateAttrs):
    """Per-atom-type parameter tables indexed by atom type name."""

    index: pandas.Index
    params: AtomTypeParams
    device: torch.device

    @functools.cached_property
    def _atom_name_lookup(self):
        return atom_type_lookup(self.index)

    def block_type_indices(self, block_type):
        """Resolve real atoms, keeping the low-level padding sentinel separate."""
        return block_type_indices(self.index, block_type, lookup=self._atom_name_lookup)

    def type_idx(self, atom_types: NDArray[object][...]) -> Tensor[torch.int64][...]:
        """Convert array of atom type names to parameter indices."""
        arr = (
            atom_types
            if isinstance(atom_types, numpy.ndarray)
            else numpy.array(atom_types, dtype=object)
        )
        idx = self.index.get_indexer(arr.ravel()).reshape(arr.shape)
        return torch.from_numpy(idx).to(self.device)

    @classmethod
    def from_database(cls, chemical_database: ChemicalDatabase, device: torch.device):
        """Initialize param resolver for all atom types in database."""
        return cls._from_atom_types(
            chemical_database.atom_types, resolve_device(device)
        )

    @classmethod
    @functools.lru_cache(maxsize=32)
    def _from_atom_types(cls, atom_types, device):
        names, values = atom_type_parameters(atom_types)
        params = AtomTypeParams(
            **{name: torch.from_numpy(val).to(device) for name, val in values.items()}
        )
        return cls(index=pandas.Index(names), params=params, device=device)
