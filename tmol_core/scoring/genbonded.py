"""Generic-bonded chemistry, parameter matching, and native input preparation.

All arrays are host NumPy arrays. Frontends own device transfer and annotation
lifetimes; this object owns lookup caches for exactly the supplied databases.
"""

import math
from functools import cached_property
from itertools import permutations
from typing import Any, List
import numpy

from tmol_core.scoring.channels import PalettePreparation
from tmol_core.chemical.restypes import BondType, RefinedResidueType
from tmol_core.chemical.constants import CONJUGATION_PREFIX, MAX_PATHS_FROM_CONNECTION
from tmol_core.scoring.dunbrack import (
    prepare_dunbrack_lookup,
    _libraries,
    _library_nchi,
)
from tmol_core.scoring.dunbrack_topology import dunbrack_scoring_table_indices
from tmol_core.database.genbonded import _bond_btidx
from tmol_core.scoring.hash_util import _make_hashtable_keys_values, _add_to_hashtable
from tmol_core.scoring.na_torsion import _scored_torsion_bonds
from tmol_core.scoring.torsion_ownership import _omega_connection

MAX_HIER_DEPTH = 5


def _linear_centers(block_type: RefinedResidueType) -> frozenset:
    """Acyclic two-coordinate atoms with a triple bond or two double bonds (the
    terminal alkyne of 7E9I A:101 J0C).

    Ring atoms are excluded: they cannot be linear, and aromatic rings may be
    written with every bond DOUBLE (MOL2 input: DUD ada ZINC02169852).
    """
    orders = {}
    for (a, b), order in block_type.bond_to_type.items():
        ring = block_type.bond_to_ringness.get((a, b), False)
        orders.setdefault(int(a), []).append(None if ring else int(order))
    # Cutting a ligand at or next to a triple bond leaves one neighbour
    # across a connection. The endpoint is still two-coordinate.
    for atom, order, ring in zip(
        block_type.ordered_connection_atoms,
        block_type.connection_bond_types,
        block_type.connection_bond_in_ring,
    ):
        orders.setdefault(int(atom), []).append(None if ring else int(order))
    return frozenset(
        a
        for a, o in orders.items()
        if len(o) == 2
        and None not in o
        and (BondType.TRIPLE in o or o.count(BondType.DOUBLE) == 2)
    )


_OFFSET_ANGLES = numpy.arange(-180.0, 180.0, 5.0) * (math.pi / 180.0)
_OFFSET_COS = tuple(1.0 + numpy.cos(k * _OFFSET_ANGLES) for k in (1, 2, 3, 4))


class GenBondedPalette(PalettePreparation):
    def applies(self, types, indices):
        rosetta = self.param_db.scoring.genbonded.rosetta_typed
        for i in numpy.unique(indices[indices >= 0]):
            block = types[i]
            if any(a.atom_type not in rosetta for a in block.atoms) or any(
                c.name.startswith(CONJUGATION_PREFIX) for c in block.connections
            ):
                return True
        return False

    def prepare_native(self, pbt):
        db = self.param_db
        prep = self._prepared(
            "resolver",
            lambda: GenBondedPreparation(
                db.chemical, db.scoring.genbonded, db.scoring.dun
            ),
        )
        packed = self._prepared(
            "packed",
            lambda: prep.prepare_packed(
                pbt.active_block_types, max_n_conn=pbt.max_n_conn
            ),
            *pbt.scoring_sources,
            settings=(pbt.max_n_conn,),
        )
        return (*packed, *self._prepared("inter_tables", prep.inter_tables))


class GenBondedPreparation:
    """Preparation scoped to one chemical and generic-bonded database pair."""

    def __init__(self, chemical_database, genbonded_database, dunbrack_database=None):
        self._dunbrack_database = dunbrack_database
        self.gen_database = genbonded_database
        self._type_to_idx = self.gen_database.make_type_to_idx()
        self._all_type_names = self.gen_database.all_type_names()
        self._torsion_params_cache = {}
        self._improper_params_cache = {}
        self._element_for_atom_type = {
            at.name: at.element for at in chemical_database.atom_types
        }

    @staticmethod
    def _calculate_offset(k1, k2, k3, k4):
        """Match Rosetta's GenTorsionParams::calculate_offset().

        If more than one of k1,k2,k3 is non-zero, scan energy at 5-degree
        intervals and return the negative of the minimum so the potential
        is zero at its lowest point. Only invoked when the database offset
        is zero (non-zero database offsets override this entirely).
        """
        nk_nonzero = sum(1 for k in (k1, k2, k3) if abs(k) > 1e-6)
        if nk_nonzero <= 1:
            return 0.0
        c1, c2, c3, c4 = _OFFSET_COS
        e = k1 * c1 + k2 * c2 + k3 * c3 + k4 * c4
        shift = 0.0
        if k1 < 0:
            shift += -2.0 * k1
        if k2 < 0:
            shift += -2.0 * k2
        if k3 < 0:
            shift += -2.0 * k3
        if k4 < 0:
            shift += -2.0 * k4
        return -float(e.min() + shift)

    def find_torsion_subgraphs(self, bonds: Any) -> numpy.ndarray:
        """Return list of (i, j, k, l) tuples for all proper torsions in *bonds*.

        Atoms are represented as local indices within the block.
        """
        torsions = []

        # Build adjacency map (bidirectional)
        bondmap = {}
        for a, b in bonds.tolist():
            bondmap.setdefault(a, set()).add(b)
            bondmap.setdefault(b, set()).add(a)

        for atom1, nbrs1 in bondmap.items():
            for atom2 in nbrs1:
                for atom3 in bondmap[atom2]:
                    if atom3 == atom1:
                        continue
                    for atom4 in bondmap[atom3]:
                        if atom4 == atom2 or atom1 >= atom4:
                            continue
                        torsions.append((atom1, atom2, atom3, atom4))

        return torsions

    def find_improper_subgraphs(self, bonds: Any) -> numpy.ndarray:
        """Return list of (center, n1, n2, n3) tuples for all improper torsions.

        An atom is an improper center if it has exactly 3 bonded neighbors.
        The three neighbor indices are returned in sorted (canonical) order.
        """
        # Build adjacency map (bidirectional)
        bondmap = {}
        for a, b in bonds.tolist():
            bondmap.setdefault(a, set()).add(b)
            bondmap.setdefault(b, set()).add(a)

        return [
            (center, *sorted(neighbors))
            for center, neighbors in bondmap.items()
            if len(neighbors) == 3
        ]

    def get_atom_chem_type(self, block_type: RefinedResidueType, atom_idx: int) -> str:
        """Return the generic lookup reference, independently of ownership."""
        atom = block_type.atoms[atom_idx]
        return atom.atom_type if atom.genbonded_type is None else atom.genbonded_type

    def _validate_generic_references(self, block_type):
        for atom in block_type.atoms:
            reference = atom.genbonded_type
            if reference is None:
                continue
            if (
                reference not in self.gen_database.atom_hierarchy
                or reference not in self._element_for_atom_type
                or self._element_for_atom_type[reference]
                != self._element_for_atom_type[atom.atom_type]
            ):
                raise ValueError(
                    f"{block_type.name} atom {atom.name}: invalid genbonded_type "
                    f"{reference!r} for atom type {atom.atom_type!r}"
                )

    def resolve_torsion_params(
        self, block_type: RefinedResidueType, torsions: Any
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """For each torsion tuple (i,j,k,l), look up its genbonded parameters.

        Returns (kept_torsions, params) where::

          kept_torsions : filtered list of (i,j,k,l) tuples that had a DB match
          params        : numpy float32 array of shape (N_kept, 5):
                          columns [k1, k2, k3, k4, offset]

        Skip fully Rosetta-typed axes and any rotation scored by a named
        torsion, even when a covalent attachment changes one atom's type.
        A dihedral through a linear centre is undefined.

        Torsions with no matching database entry are dropped from the output.
        The central bond (j,k) bond type is looked up from block_type.bond_to_type
        and passed to find_torsion_params for bond-aware matching.
        """
        kept = []
        rows = []
        cache = self._torsion_params_cache
        rosetta_typed = self.gen_database.rosetta_typed
        if all(atom.atom_type in rosetta_typed for atom in block_type.atoms):
            return [], numpy.zeros((0, 5), dtype=numpy.float32)
        claimed = self._claimed_local_bonds(block_type)
        linear = _linear_centers(block_type)

        for i, j, k, last in torsions:
            if (
                block_type.atoms[j].atom_type in rosetta_typed
                and block_type.atoms[k].atom_type in rosetta_typed
            ):
                continue
            if j in linear or k in linear or frozenset((j, k)) in claimed:
                continue

            t1 = self.get_atom_chem_type(block_type, i)
            t2 = self.get_atom_chem_type(block_type, j)
            t3 = self.get_atom_chem_type(block_type, k)
            t4 = self.get_atom_chem_type(block_type, last)
            bond_type_int = block_type.bond_to_type.get(
                (int(j), int(k)), int(BondType.SINGLE)
            )
            is_ring = block_type.bond_to_ringness.get((int(j), int(k)), False)

            # find_torsion_params tries both forward and reversed directions
            # internally and returns the most specific match.
            key = (t1, t2, t3, t4, bond_type_int, is_ring)
            try:
                entry = cache[key]
            except KeyError:
                entry = self.gen_database.find_torsion_params(*key)
                cache[key] = entry
            if entry is not None:
                kept.append((i, j, k, last))
                # Rosetta's calculate_offset() zeros the minimum when the
                # database offset is 0 and nk_nonzero(k1,k2,k3) > 1.
                # Non-zero database offsets override this entirely.
                offset = entry.offset
                if abs(offset) < 1e-6:
                    offset = self._calculate_offset(
                        entry.k1, entry.k2, entry.k3, entry.k4
                    )
                rows.append([entry.k1, entry.k2, entry.k3, entry.k4, offset])

        if rows:
            params = numpy.array(rows, dtype=numpy.float32)
        else:
            params = numpy.zeros((0, 5), dtype=numpy.float32)

        return kept, params

    def resolve_improper_params(
        self, block_type: RefinedResidueType, impropers: Any
    ) -> tuple[numpy.ndarray, numpy.ndarray]:
        """For each improper tuple (center, n1, n2, n3), look up parameters.

        Returns (kept_impropers, params) where:
          kept_impropers : filtered list of tuples that had a DB match
          params         : numpy float32 array of shape (N_kept, 2): [k, delta]

        Impropers with no matching database entry are dropped.

        A Rosetta-typed center belongs to the Rosetta terms even when it has
        an explicit generic lookup reference for neighboring interactions.
        """
        kept = []
        rows = []
        cache = self._improper_params_cache

        for quad in impropers:
            center, n1, n2, n3 = quad
            if block_type.atoms[center].atom_type in self.gen_database.rosetta_typed:
                continue
            tc = self.get_atom_chem_type(block_type, center)
            t1 = self.get_atom_chem_type(block_type, n1)
            t2 = self.get_atom_chem_type(block_type, n2)
            t3 = self.get_atom_chem_type(block_type, n3)

            key = (tc, t1, t2, t3)
            try:
                entry = cache[key]
            except KeyError:
                entry = self.gen_database.find_improper_params(*key)
                cache[key] = entry
            if entry is not None:
                kept.append(quad)
                rows.append([entry.k, entry.delta])

        if rows:
            params = numpy.array(rows, dtype=numpy.float32)
        else:
            params = numpy.zeros((0, 2), dtype=numpy.float32)

        return kept, params

    def atom_hierarchy_indices(self, atom_type: str) -> List[int]:
        """Return a list of up to MAX_HIER_DEPTH type indices for *atom_type*.

        The list goes from most specific to most generic.  Padded with -1 to
        reach MAX_HIER_DEPTH elements.
        """
        hierarchy = self.gen_database.hierarchy_for(atom_type)
        if len(hierarchy) > MAX_HIER_DEPTH:
            # Silently dropping the most generic levels makes a torsion that
            # only matches there score zero between blocks while scoring
            # normally within one. The kernels carry GB_MAX_HIER_DEPTH entries;
            # say so rather than truncate.
            raise ValueError(
                f"{atom_type}: generic-bonded hierarchy is {len(hierarchy)} deep, "
                f"but the scoring kernels carry {MAX_HIER_DEPTH}. Raise "
                "MAX_HIER_DEPTH and GB_MAX_HIER_DEPTH together, or shorten the "
                "chain in scoring/genbonded.yaml"
            )
        result = []
        for ht in hierarchy:
            idx = self._type_to_idx.get(ht, -1)
            result.append(idx)
        # Pad to MAX_HIER_DEPTH
        while len(result) < MAX_HIER_DEPTH:
            result.append(-1)
        return result

    def prepare_block(
        self, block_type: RefinedResidueType
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        # Validate once, before publishing any partially constructed annotation.
        self._validate_generic_references(block_type)

        # --- Proper torsions ---
        all_torsions = self.find_torsion_subgraphs(block_type.bond_indices)
        kept_torsions, torsion_params = self.resolve_torsion_params(
            block_type, all_torsions
        )

        # --- Improper torsions ---
        all_impropers = self.find_improper_subgraphs(block_type.bond_indices)
        kept_impropers, improper_params = self.resolve_improper_params(
            block_type, all_impropers
        )

        # --- Combine into single tagged tensor ---
        # Layout: Vec<Int,5>  = [tag, a0, a1, a2, a3]
        #           tag=0 -> proper torsion  (atoms: i,j,k,l)
        #           tag=1 -> improper torsion (atoms: center, n1, n2, n3)
        # Params: Vec<Real,5>
        #           proper:   [k1, k2, k3, k4, offset]
        #           improper: [k, delta, 0, 0, 0]
        combined_subgraphs = []
        combined_params = []

        for atoms, p in zip(kept_torsions, torsion_params):
            combined_subgraphs.append([0, *map(int, atoms)])
            combined_params.append(
                [float(p[0]), float(p[1]), float(p[2]), float(p[3]), float(p[4])]
            )

        for (c, n1, n2, n3), p in zip(kept_impropers, improper_params):
            combined_subgraphs.append([1, int(c), int(n1), int(n2), int(n3)])
            combined_params.append([float(p[0]), float(p[1]), 0.0, 0.0, 0.0])

        if combined_subgraphs:
            intra_subgraphs = numpy.asarray(combined_subgraphs, dtype=numpy.int32)
            intra_params = numpy.asarray(combined_params, dtype=numpy.float32)
        else:
            intra_subgraphs = numpy.zeros((0, 5), dtype=numpy.int32)
            intra_params = numpy.zeros((0, 5), dtype=numpy.float32)

        # --- Per-atom hierarchy index array ---
        # Shape: (n_atoms, MAX_HIER_DEPTH) – integer indices into all_type_names.
        # Allows the GPU kernel to walk the type hierarchy for inter-block
        # torsion lookups.
        n_atoms = len(block_type.atoms)
        hier_arr = numpy.full((n_atoms, MAX_HIER_DEPTH), -1, dtype=numpy.int32)
        for atom_idx in range(n_atoms):
            atype = self.get_atom_chem_type(block_type, atom_idx)
            hier_arr[atom_idx] = self.atom_hierarchy_indices(atype)

        return intra_subgraphs, intra_params, hier_arr

    @cached_property
    def _dunbrack_lookup(self):
        dun = self._dunbrack_database
        return prepare_dunbrack_lookup(dun), _library_nchi(_libraries(dun))

    def _claimed_local_bonds(self, block):
        """Exclude scored rotations, but allow extra chis used only for sampling."""
        bonds = set(_scored_torsion_bonds(block, self._element_for_atom_type))
        names = ["phi", "psi"] if block.rama_reference is not None else []
        if self._dunbrack_database is not None:
            lookup, counts = self._dunbrack_lookup
            table, _, _ = dunbrack_scoring_table_indices(block, lookup)
            if table >= 0:
                names.extend(f"chi{i}" for i in range(1, counts[table] + 1))
        for name in names:
            torsion = block.torsion_to_uaids.get(name)
            if torsion is not None:
                bonds.add(frozenset((torsion[1][0], torsion[2][0])))
        return bonds

    def _prepare_connection_torsions(self, block, is_rosetta, bins, excluded):
        """Fill one block's bond bins and exclusions for torsions crossing a link."""
        linear = _linear_centers(block)
        omega = _omega_connection(block)
        claimed = None
        all_rosetta = is_rosetta.all()
        for conn, paths in enumerate(block.atom_paths_from_conn):
            # A 2+2 torsion rotates about the link. Either end can exclude it.
            excluded[conn] = (
                conn == omega or block.ordered_connection_atoms[conn] in linear
            )
            bins[conn, 0] = _bond_btidx(
                int(block.connection_bond_types[conn]),
                bool(block.connection_bond_in_ring[conn]),
            )

            # In a 3+1 torsion the axis is local. A Cartesian row cannot name
            # a conjugate partner, but named torsions can still own the axis.
            conjugate = block.connections[conn].name.startswith(CONJUGATION_PREFIX)
            if all_rosetta and not conjugate:
                continue
            # Most standard residues only need the connection bin above.
            if claimed is None:
                claimed = self._claimed_local_bonds(block)
            for path, (a, b, c) in enumerate(paths):
                if c < 0 or (not conjugate and is_rosetta[a] and is_rosetta[b]):
                    continue
                if a in linear or b in linear or frozenset((a, b)) in claimed:
                    continue
                bond = (int(a), int(b))
                bins[conn, path + 1] = _bond_btidx(
                    block.bond_to_type[bond], block.bond_to_ringness[bond]
                )

    def prepare_packed(
        self, block_types: Any, block_values: Any = None, *, max_n_conn=0
    ) -> tuple[numpy.ndarray, ...]:
        """Pack native term arrays without attaching annotations to residues."""
        if block_values is None:
            block_values = [self.prepare_block(bt) for bt in block_types]
        n_block_types = len(block_types)

        # ------------------------------------------------------------------
        # 1. Aggregate intra-block subgraphs (proper + improper, combined).
        # ------------------------------------------------------------------
        total_intra = sum(values[0].shape[0] for values in block_values)
        # TPack does not like stride 0 — ensure at least 1 row.
        total_intra = max(total_intra, 1)

        intra_subgraphs = numpy.full((total_intra, 5), -1, dtype=numpy.int32)
        intra_params = numpy.zeros((total_intra, 5), dtype=numpy.float32)
        intra_offsets = []
        offset = 0
        for graphs, parameters, _hierarchy in block_values:
            intra_offsets.append(offset)
            n = graphs.shape[0]
            if n > 0:
                intra_subgraphs[offset : offset + n] = graphs
                intra_params[offset : offset + n] = parameters
            offset += n

        # ------------------------------------------------------------------
        # 2. Per-atom type hierarchy tensor.
        #
        # Shape: (n_block_types, max_atoms, MAX_HIER_DEPTH) int32.
        # Needed by the GPU kernel for inter-block hash-table lookup.
        # ------------------------------------------------------------------
        max_atoms = max(
            (values[2].shape[0] for values in block_values),
            default=0,
        )
        atom_hier = numpy.full(
            (n_block_types, max(max_atoms, 1), MAX_HIER_DEPTH), -1, dtype=numpy.int32
        )
        for bt_idx, values in enumerate(block_values):
            h = values[2]  # (n_atoms, MAX_HIER_DEPTH)
            n = h.shape[0]
            atom_hier[bt_idx, :n, :] = h

        # Physical atom types determine ownership independently of lookup types.
        rosetta_typed = self.gen_database.rosetta_typed
        atom_is_rosetta = numpy.zeros(
            (n_block_types, max(max_atoms, 1)), dtype=numpy.int32
        )
        for bt_idx, bt in enumerate(block_types):
            for atom_idx, atom in enumerate(bt.atoms):
                atom_is_rosetta[bt_idx, atom_idx] = atom.atom_type in rosetta_typed

        # Slot zero describes the connection; later slots describe each path's
        # local central bond for 3+1 torsions, including its ring membership.
        ports = max(
            1, max_n_conn, max((len(bt.connections) for bt in block_types), default=0)
        )
        conn_bond_bins = numpy.zeros(
            (n_block_types, ports, MAX_PATHS_FROM_CONNECTION + 1),
            dtype=numpy.int32,
        )
        # backbone_torsion claims the torsion across one connection by name, and
        # that bond can be mixed-typed, which atom types alone cannot detect.
        conn_scored_elsewhere = numpy.zeros((n_block_types, ports), dtype=numpy.int32)
        for bt_idx, bt in enumerate(block_types):
            if bt.connections:
                self._prepare_connection_torsions(
                    bt,
                    atom_is_rosetta[bt_idx, : len(bt.atoms)],
                    conn_bond_bins[bt_idx],
                    conn_scored_elsewhere[bt_idx],
                )

        source_atom_index = numpy.full(
            (n_block_types, max(max_atoms, 1)), -1, dtype=numpy.int32
        )
        source_by_base = {bt.name: bt for bt in block_types if bt.name == bt.base_name}
        block_type_index_by_name = {
            bt.name: bt_idx for bt_idx, bt in enumerate(block_types)
        }
        source_block_type_index = numpy.empty(n_block_types, dtype=numpy.int32)
        for bt_idx, bt in enumerate(block_types):
            if bt.is_ligand_fragment:
                source = source_by_base.get(bt.base_name, bt)
            else:
                source = bt
            source_block_type_index[bt_idx] = block_type_index_by_name[source.name]
            for atom_idx, atom in enumerate(bt.atoms):
                source_atom_index[bt_idx, atom_idx] = source.atom_to_idx.get(
                    atom.name, atom_idx
                )

        return (
            intra_subgraphs,
            numpy.asarray(intra_offsets, dtype=numpy.int32),
            intra_params,
            atom_hier,
            atom_is_rosetta,
            conn_bond_bins,
            conn_scored_elsewhere,
            source_atom_index,
            source_block_type_index,
        )

    def inter_tables(self) -> dict[str, Any]:
        """Database-wide tables, shared without retaining their database owner."""
        # The CPU index owns bond coverage, reversed matches, and precedence.
        # Values sorted by that priority let native lookup compare integer ranks.
        index = self.gen_database._torsion_index
        ranked = sorted(
            {
                (priority, entry)
                for bucket in index.values()
                for priority, _, entry in bucket
            },
            key=lambda row: row[0],
        )
        ranks = {}
        for rank, (_, entry) in enumerate(ranked):
            ranks.setdefault(entry, rank)
        keys = {}
        for types, bucket in index.items():
            encoded = tuple(self._type_to_idx[t] for t in types)
            for _, bins, entry in bucket:
                for bond_bin in bins:
                    key = (*encoded, bond_bin)
                    keys.setdefault(key, ranks[entry])
        SCALE = 2
        type_to_idx = self._type_to_idx
        hash_keys = numpy.full((max(len(keys) * SCALE, 2), 6), -1, dtype=numpy.int32)
        hash_values = numpy.zeros((max(len(ranked), 1), 5), dtype=numpy.float32)
        for rank, (_, entry) in enumerate(ranked):
            offset = entry.offset
            if abs(offset) < 1e-6:
                offset = self._calculate_offset(entry.k1, entry.k2, entry.k3, entry.k4)
            hash_values[rank] = (entry.k1, entry.k2, entry.k3, entry.k4, offset)
        for key, rank in keys.items():
            _add_to_hashtable(hash_keys, hash_values, rank, key, hash_values[rank])

        # Inter-block impropers are keyed by center type followed by an ordered
        # permutation of the three neighbor types. Store all six permutations;
        # the kernel can then use the same hierarchy walk as proper torsions
        # without special-casing unordered neighbors.
        n_improper_entries = len(self.gen_database.impropers) * 6
        if n_improper_entries:
            improper_hash_keys, improper_hash_values = _make_hashtable_keys_values(
                n_improper_entries, SCALE, key_len=5, value_len=5
            )
            improper_val_idx = 0
            for entry in self.gen_database.impropers:
                center, n1, n2, n3 = entry.atoms
                if any(
                    atom_type not in type_to_idx for atom_type in (center, n1, n2, n3)
                ):
                    continue
                for neighbors in permutations((n1, n2, n3)):
                    key = (
                        type_to_idx[center],
                        *(type_to_idx[neighbor] for neighbor in neighbors),
                    )
                    values = (entry.k, entry.delta, 0.0, 0.0, 0.0)
                    _add_to_hashtable(
                        improper_hash_keys,
                        improper_hash_values,
                        improper_val_idx,
                        key,
                        values,
                    )
                    improper_val_idx += 1
        else:
            improper_hash_keys = numpy.full((2, 5), -1, dtype=numpy.int32)
            improper_hash_values = numpy.zeros((1, 5), dtype=numpy.float32)

        return hash_keys, hash_values, improper_hash_keys, improper_hash_values
