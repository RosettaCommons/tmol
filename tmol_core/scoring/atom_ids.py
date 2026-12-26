"""Residue-specific, wildcard and cross-connection atom naming for native terms."""

from dataclasses import dataclass, fields

import numpy as np

from tmol_core.weak_identity_cache import WeakIdentityLRU
from . import _cached_or_build, _cached_or_build_many, _copy_record, _freeze_record

_BLOCK_ATOM_NAMES = WeakIdentityLRU(capacity=1024)
_PACKED_ATOM_IDS_CACHE = WeakIdentityLRU(capacity=16)


class AtomNames:
    def get_atom_unique_id_name(self, block_name: str, atom_name: str) -> str:
        return "UNIQUE_ID:" + block_name + ":" + atom_name

    def get_atom_wildcard_id_name(self, atom_name: str) -> str:
        return "WILDCARD_ID:" + atom_name

    def get_atom_cross_id_name(self, atom_name: str) -> str:
        return "CROSS_ID:" + atom_name

    def _create_uniq_and_wildcard_names_for_bt(self, block_type):
        names = [atom.name for atom in block_type.atoms]
        return (
            [self.get_atom_unique_id_name(block_type.base_name, n) for n in names],
            [self.get_atom_wildcard_id_name(n) for n in names],
            [self.get_atom_cross_id_name(n) for n in names],
        )


def _cached_block_atom_names(block_type):
    def build():
        prefix = "UNIQUE_ID:" + block_type.base_name + ":"
        names = tuple(atom.name for atom in block_type.atoms)
        return (
            tuple(prefix + name for name in names),
            tuple("WILDCARD_ID:" + name for name in names),
            tuple("CROSS_ID:" + name for name in names),
        )

    return _cached_or_build(_BLOCK_ATOM_NAMES, block_type, (), build)


@dataclass
class AtomIdData:
    atom_unique_ids: np.ndarray
    atom_wildcard_ids: np.ndarray
    atom_cross_ids: np.ndarray
    atom_unique_id_index: dict


_ATOM_ID_FIELDS = tuple(f.name for f in fields(AtomIdData))


def _build_packed_atom_ids(block_types, max_n_atoms):
    n_blocks = len(block_types)
    u_table = np.full((n_blocks, max_n_atoms), -1, dtype=np.int32)
    w_table = np.full((n_blocks, max_n_atoms), -1, dtype=np.int32)
    c_table = np.full((n_blocks, max_n_atoms), -1, dtype=np.int32)
    index: dict[str, int] = {}
    setdefault = index.setdefault
    for i, bt in enumerate(block_types):
        u_names, w_names, c_names = _cached_block_atom_names(bt)
        if n := len(u_names):
            u_table[i, :n] = [setdefault(name, len(index)) for name in u_names]
            w_table[i, :n] = [setdefault(name, len(index)) for name in w_names]
            c_table[i, :n] = [setdefault(name, len(index)) for name in c_names]
    return _freeze_record(AtomIdData(u_table, w_table, c_table, index), _ATOM_ID_FIELDS)


def packed_atom_ids(block_types, max_n_atoms=None):
    block_types = tuple(block_types)
    if max_n_atoms is None:
        max_n_atoms = max((bt.n_atoms for bt in block_types), default=0)
    data = (
        _cached_or_build_many(
            _PACKED_ATOM_IDS_CACHE,
            block_types,
            max_n_atoms,
            lambda: _build_packed_atom_ids(block_types, max_n_atoms),
        )
        if block_types
        else _build_packed_atom_ids(block_types, max_n_atoms)
    )
    return _copy_record(data, _ATOM_ID_FIELDS)
