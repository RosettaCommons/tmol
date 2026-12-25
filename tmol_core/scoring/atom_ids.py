"""Residue-specific, wildcard and cross-connection atom naming for native terms."""

from dataclasses import dataclass

import numpy as np

from tmol_core.weak_identity_cache import WeakIdentityLRU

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
            [
                self.get_atom_unique_id_name(block_type.base_name, name)
                for name in names
            ],
            [self.get_atom_wildcard_id_name(name) for name in names],
            [self.get_atom_cross_id_name(name) for name in names],
        )


def _cached_block_atom_names(block_type):
    def build():
        base = block_type.base_name
        prefix = "UNIQUE_ID:" + base + ":"
        names = tuple(atom.name for atom in block_type.atoms)
        return (
            tuple(prefix + name for name in names),
            tuple("WILDCARD_ID:" + name for name in names),
            tuple("CROSS_ID:" + name for name in names),
        )

    try:
        return _BLOCK_ATOM_NAMES.get_or_create(block_type, (), build)
    except TypeError:
        return build()


@dataclass
class AtomIdData:
    atom_unique_ids: np.ndarray
    atom_wildcard_ids: np.ndarray
    atom_cross_ids: np.ndarray
    atom_unique_id_index: dict


def _build_packed_atom_ids(block_types, max_n_atoms):
    n_blocks = len(block_types)
    u_table = np.full((n_blocks, max_n_atoms), -1, dtype=np.int32)
    w_table = np.full((n_blocks, max_n_atoms), -1, dtype=np.int32)
    c_table = np.full((n_blocks, max_n_atoms), -1, dtype=np.int32)
    index: dict[str, int] = {}
    setdefault = index.setdefault
    for i, bt in enumerate(block_types):
        u_names, w_names, c_names = _cached_block_atom_names(bt)
        n = len(u_names)
        if n:
            u_table[i, :n] = [setdefault(name, len(index)) for name in u_names]
            w_table[i, :n] = [setdefault(name, len(index)) for name in w_names]
            c_table[i, :n] = [setdefault(name, len(index)) for name in c_names]
    for arr in (u_table, w_table, c_table):
        arr.flags.writeable = False
    return AtomIdData(u_table, w_table, c_table, index)


def _copy_atom_id_data(data: AtomIdData) -> AtomIdData:
    return AtomIdData(
        data.atom_unique_ids.copy(),
        data.atom_wildcard_ids.copy(),
        data.atom_cross_ids.copy(),
        data.atom_unique_id_index.copy(),
    )


def packed_atom_ids(block_types, max_n_atoms=None):
    block_types = tuple(block_types)
    if max_n_atoms is None:
        max_n_atoms = max((bt.n_atoms for bt in block_types), default=0)
    if not block_types:
        return _copy_atom_id_data(_build_packed_atom_ids(block_types, max_n_atoms))
    try:
        cached = _PACKED_ATOM_IDS_CACHE.get_or_create_many(
            block_types,
            max_n_atoms,
            lambda: _build_packed_atom_ids(block_types, max_n_atoms),
        )
    except TypeError:
        return _copy_atom_id_data(_build_packed_atom_ids(block_types, max_n_atoms))
    return _copy_atom_id_data(cached)
