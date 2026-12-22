"""Shared host preparation for atom-pair scores on a radial layout."""

from types import MappingProxyType

import numpy as np

from tmol_core.array import check_int32
from tmol_core.scoring.channels import ScoreTerm


class AtomPairPreparation(ScoreTerm):
    """Framework-free tables for one atom-pair score.

    A layout lists its native operands. A term supplies palette tables computed
    once per residue palette, parameter sets that frontends expose and callers
    may edit, and tables derived from those sets. Frontends add the pose
    topology, convert arrays and cache them per palette and device.
    """

    # Native operands after the pose topology, in kernel order.
    operands: tuple = ()
    # Palette table name -> packed block type attribute that frontends publish.
    exports = MappingProxyType({})

    def setup_native(self, database):
        self.rosetta_typed = frozenset(database.scoring.genbonded.rosetta_typed)

    def parameter_settings(self) -> tuple:
        """Options that affect the derived parameter tables."""
        return ()

    def reach(self) -> float:
        raise NotImplementedError

    def validate_block(self, block) -> None:
        """Raise if this score cannot use a residue type's chemistry."""

    def palette_settings(self, pbt) -> tuple:
        """Palette cache-key settings beyond the database and residue types."""
        return ()

    def palette_tables(self, pbt) -> dict:
        """Host tables per palette. Names starting with "_" stay private."""
        raise NotImplementedError

    def tables(self, pbt, palette, derived):
        """All operands in kernel order; connection tables come from the palette."""
        named = dict(palette, n_conn=pbt.n_conn, conn_atoms=pbt.conn_atom, **derived)
        return tuple(named[name] for name in self.operands)


def palette_atom_types(pbt):
    """Packed atom-type indices in palette chemistry order, -1 past each residue."""
    host = pbt.host_data
    types = check_int32(host.atom_types, "atom type indices exceed int32").copy()
    n_atoms = np.asarray(host.n_atoms)
    types[np.arange(types.shape[1])[None, :] >= n_atoms[:, None]] = -1
    return types


def palette_type_rows(database_types, palette_types):
    """Row of each palette atom type, then padding, in a database-ordered table."""
    rows = {atom.name: i for i, atom in enumerate(database_types)}
    if rows.keys() != {atom.name for atom in palette_types}:
        raise ValueError("scoring database atom types differ from pose chemistry")
    return np.asarray(
        [rows[atom.name] for atom in palette_types] + [len(database_types)],
        dtype=np.int64,
    )
