"""Generic-bonded chemistry, parameter matching, and native input preparation.

All arrays are host NumPy arrays. Frontends own device transfer and annotation
lifetimes; this object owns lookup caches for exactly the supplied databases.
"""

import math
from functools import cached_property
from types import MappingProxyType
from typing import Any, List, NamedTuple
import numpy

from tmol_core.scoring._genbonded_inter import build_inter_tables
from tmol_core.scoring.atom_ids import AtomNames
from tmol_core.scoring.channels import (
    PalettePreparation,
    collect_method_defaults,
    uses_default_preparation,
)
from tmol_core.chemical.restypes import BondType, RefinedResidueType
from tmol_core.chemical.constants import CONJUGATION_PREFIX, MAX_PATHS_FROM_CONNECTION
from tmol_core.database.mirrored_dunbrack import (
    D_PREFIX,
    _PENDING_LOCK,
    _PENDING_MIRRORS,
)
from tmol_core.scoring.dunbrack import (
    _create_table_indices,
    prepare_dunbrack_lookup,
    _libraries,
    _library_nchi,
)
from tmol_core.scoring.dunbrack_topology import dunbrack_scoring_table_indices
from tmol_core.database.genbonded import _bond_btidx
from tmol_core.scoring.na_torsion import _scored_torsion_bonds
from tmol_core.scoring.torsion_ownership import (
    _omega_connection,
    proper_torsions,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU
from . import _cached_or_build, _cached_or_build_many, _freeze_array

MAX_HIER_DEPTH = 5

_GEN_TYPE_TO_IDX_CACHE = WeakIdentityLRU(capacity=16)
_GEN_CHEM_ELEMENT_CACHE = WeakIdentityLRU(capacity=16)
_GEN_DUNBRACK_LOOKUP_CACHE = WeakIdentityLRU(capacity=16)
_GEN_INTER_TABLES_CACHE = WeakIdentityLRU(capacity=16)
_GEN_PARAM_LOOKUP_CACHE = WeakIdentityLRU(capacity=16)
_GEN_BLOCK_PREP_CACHE = WeakIdentityLRU(capacity=1024)
_GEN_BLOCK_CONN_CACHE = WeakIdentityLRU(capacity=1024)
_GEN_PACKED_CACHE = WeakIdentityLRU(capacity=16)
_UNSET = object()


def _dunbrack_lookup_and_nchi(dun):
    """Build (table_indices, nchi) without materializing deferred D mirrors."""
    with _PENDING_LOCK:
        entry = _PENDING_MIRRORS.get(id(dun))
        if entry is not None and entry[0]() is dun:
            rot_req, semi_req = entry[1][0], entry[1][1]
            rot_base = object.__getattribute__(dun, "rotameric_libraries")
            semi_base = object.__getattribute__(dun, "semi_rotameric_libraries")
            rot_names = [lib.table_name for lib in rot_base]
            rot_nchi = [lib.rotameric_data.rotamers.shape[1] for lib in rot_base]
            if rot_req:
                for lib in rot_base:
                    if lib.table_name in rot_req:
                        rot_names.append(D_PREFIX + lib.table_name)
                        rot_nchi.append(lib.rotameric_data.rotamers.shape[1])
            semi_names = [lib.table_name for lib in semi_base]
            semi_nchi = [lib.rotameric_data.rotamers.shape[1] for lib in semi_base]
            if semi_req:
                for lib in semi_base:
                    if lib.table_name in semi_req:
                        semi_names.append(D_PREFIX + lib.table_name)
                        semi_nchi.append(lib.rotameric_data.rotamers.shape[1])
            return (
                _create_table_indices(
                    rot_names + semi_names, dun.dun_lookup, len(rot_names)
                ),
                numpy.asarray(rot_nchi + semi_nchi, dtype=numpy.int32),
            )
    return prepare_dunbrack_lookup(dun), _library_nchi(_libraries(dun))


def _linear_centers_from_bonds(block_type: RefinedResidueType) -> frozenset:
    n_atoms = block_type.n_atoms
    deg, dbl, trp = [0] * n_atoms, [0] * n_atoms, [0] * n_atoms
    in_ring = [False] * n_atoms
    ring_get = block_type.bond_to_ringness.get
    double_order, triple_order = int(BondType.DOUBLE), int(BondType.TRIPLE)

    def _record(atom: int, order: int, ring: bool) -> None:
        deg[atom] += 1
        if ring:
            in_ring[atom] = True
        elif order == double_order:
            dbl[atom] += 1
        elif order == triple_order:
            trp[atom] += 1

    for pair, order in block_type.bond_to_type.items():
        _record(pair[0], order, ring_get(pair, False))
    if len(block_type.ordered_connection_atoms):
        for atom, order, ring in zip(
            block_type.ordered_connection_atoms.tolist(),
            block_type.connection_bond_types.tolist(),
            block_type.connection_bond_in_ring.tolist(),
        ):
            _record(atom, order, ring)
    return frozenset(
        a
        for a in range(n_atoms)
        if deg[a] == 2 and not in_ring[a] and (trp[a] > 0 or dbl[a] == 2)
    )


def _linear_centers(block_type: RefinedResidueType) -> frozenset:
    """Acyclic two-coordinate atoms with a triple bond or two double bonds (the
    terminal alkyne of 7E9I A:101 J0C).

    Ring atoms are excluded: they cannot be linear, and aromatic rings may be
    written with every bond DOUBLE (MOL2 input: DUD ada ZINC02169852).
    """
    n_atoms = block_type.n_atoms
    if n_atoms == 0:
        return frozenset()
    ranges = getattr(block_type, "atom_all_bond_ranges", None)
    all_bonds = getattr(block_type, "all_bonds", None)
    if ranges is None or all_bonds is None:
        return _linear_centers_from_bonds(block_type)
    deg2 = [a for a in range(n_atoms) if ranges[a, 1] - ranges[a, 0] == 2]
    if not deg2:
        return frozenset()
    double_order, triple_order = int(BondType.DOUBLE), int(BondType.TRIPLE)
    bond_to_type = block_type.bond_to_type
    ring_get = block_type.bond_to_ringness.get
    conn_types = block_type.connection_bond_types
    conn_ring = block_type.connection_bond_in_ring
    linear = []
    for a in deg2:
        dbl = trp = 0
        in_ring = False
        for idx in range(int(ranges[a, 0]), int(ranges[a, 1])):
            other = int(all_bonds[idx, 1])
            if other >= 0:
                pair = (a, other)
                ring, order = ring_get(pair, False), bond_to_type[pair]
            else:
                cidx = int(all_bonds[idx, 2])
                ring, order = bool(conn_ring[cidx]), int(conn_types[cidx])
            if ring:
                in_ring = True
                break
            dbl += order == double_order
            trp += order == triple_order
        if not in_ring and (trp > 0 or dbl == 2):
            linear.append(a)
    return frozenset(linear)


_OFFSET_ANGLES = numpy.arange(-180.0, 180.0, 5.0) * (math.pi / 180.0)
_OFFSET_COS = tuple(1.0 + numpy.cos(k * _OFFSET_ANGLES) for k in (1, 2, 3, 4))


class GenBondedPackedData(NamedTuple):
    """Host arrays in native kernel order."""

    intra_subgraphs: numpy.ndarray
    intra_subgraph_offsets: numpy.ndarray
    intra_params: numpy.ndarray
    atom_type_hierarchy: numpy.ndarray
    atom_is_rosetta: numpy.ndarray
    connection_bond_bins: numpy.ndarray
    conn_scored_elsewhere: numpy.ndarray
    source_atom_index: numpy.ndarray
    source_block_type_index: numpy.ndarray


def _generic_block(block, rosetta_typed):
    return any(atom.atom_type not in rosetta_typed for atom in block.atoms)


def _has_conjugation(block):
    return any(c.name.startswith(CONJUGATION_PREFIX) for c in block.connections)


def has_generic_atoms(types, indices, rosetta_typed):
    """Generic atoms and covalent conjugates can own generic torsions."""
    return any(
        _generic_block(types[i], rosetta_typed) or _has_conjugation(types[i])
        for i in numpy.unique(indices[indices >= 0])
    )


def _neighbors(bonds):
    neighbors = {}
    for a, b in bonds.tolist():
        neighbors.setdefault(a, set()).add(b)
        neighbors.setdefault(b, set()).add(a)
    return neighbors


def _impropers(neighbors):
    return [
        (center, *sorted(adjacent))
        for center, adjacent in neighbors.items()
        if len(adjacent) == 3
    ]


class GenBondedPreparation(AtomNames, PalettePreparation):
    """Preparation scoped to one chemical and generic-bonded database pair."""

    # Without a gradient request, evaluate values only.
    value_only_without_gradient = True

    def applies(self, types, indices):
        return has_generic_atoms(types, indices, self.gen_database.rosetta_typed)

    def setup_native(self, database):
        GenBondedPreparation.__init__(
            self, database.chemical, database.scoring.genbonded, database.scoring.dun
        )

    def prepare_native(self, pbt):
        packed = self._prepared(
            "packed",
            lambda: self.prepare_packed(
                pbt.active_block_types, max_n_conn=pbt.max_n_conn
            ),
            *pbt.scoring_sources,
            settings=(pbt.max_n_conn,),
        )
        return (*packed, *self._prepared("inter_tables", self.inter_tables))

    def _uses_default_preparation(self) -> bool:
        return uses_default_preparation(
            self,
            GenBondedPreparation,
            _GEN_DEFAULTS,
            allowed_instance_override=("_dunbrack_lookup", "_stock_dunbrack_lookup"),
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        for key in ("_type_to_idx", "_element_for_atom_type"):
            val = state.get(key)
            if isinstance(val, MappingProxyType):
                state[key] = dict(val)
        stock_dun = state.pop("_stock_dunbrack_lookup", _UNSET)
        if state.get("_dunbrack_lookup", _UNSET) is stock_dun:
            state.pop("_dunbrack_lookup", None)
        return state

    def __setstate__(self, state):
        for key in ("_type_to_idx", "_element_for_atom_type"):
            val = state.get(key)
            if isinstance(val, dict):
                state[key] = MappingProxyType(val)
        self.__dict__.update(state)

    def __init__(self, chemical_database, genbonded_database, dunbrack_database=None):
        self._dunbrack_database = dunbrack_database
        self.gen_database = genbonded_database
        self._type_to_idx = _cached_or_build(
            _GEN_TYPE_TO_IDX_CACHE,
            genbonded_database,
            (),
            lambda: MappingProxyType(genbonded_database.make_type_to_idx()),
        )
        self._all_type_names = list(self._type_to_idx)
        if self._uses_default_preparation():
            self._torsion_params_cache, self._improper_params_cache = _cached_or_build(
                _GEN_PARAM_LOOKUP_CACHE, genbonded_database, (), lambda: ({}, {})
            )
        else:
            self._torsion_params_cache = {}
            self._improper_params_cache = {}
        self._element_for_atom_type = _cached_or_build(
            _GEN_CHEM_ELEMENT_CACHE,
            chemical_database,
            (),
            lambda: MappingProxyType(
                {at.name: at.element for at in chemical_database.atom_types}
            ),
        )

    @staticmethod
    def _calculate_offset(k1, k2, k3, k4):
        """Match Rosetta's GenTorsionParams::calculate_offset().

        If more than one of k1,k2,k3 is non-zero, scan energy at 5-degree
        intervals and return the negative of the minimum so the potential
        is zero at its lowest point. Only invoked when the database offset
        is zero (non-zero database offsets override this entirely).
        """
        if sum(abs(k) > 1e-6 for k in (k1, k2, k3)) <= 1:
            return 0.0
        c1, c2, c3, c4 = _OFFSET_COS
        e = k1 * c1 + k2 * c2 + k3 * c3 + k4 * c4
        shift = 0.0
        for k in (k1, k2, k3, k4):
            if k < 0:
                shift += -2.0 * k
        return -float(e.min() + shift)

    def _torsion_row(self, entry):
        """Use the same minimum-energy offset for intra- and inter-block torsions."""
        terms = entry.k1, entry.k2, entry.k3, entry.k4
        offset = entry.offset
        if abs(offset) < 1e-6:
            offset = self._calculate_offset(*terms)
        return (*terms, offset)

    def find_torsion_subgraphs(
        self, bonds: numpy.ndarray
    ) -> list[tuple[int, int, int, int]]:
        """Return each four-atom path once, in local atom indices."""
        return proper_torsions(_neighbors(bonds))

    def find_improper_subgraphs(
        self, bonds: numpy.ndarray
    ) -> list[tuple[int, int, int, int]]:
        """Return each center followed by its three neighbors in index order."""
        return _impropers(_neighbors(bonds))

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
    ) -> tuple[list, numpy.ndarray]:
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
                rows.append(self._torsion_row(entry))

        return kept, numpy.asarray(rows, dtype=numpy.float32).reshape(-1, 5)

    def resolve_improper_params(
        self, block_type: RefinedResidueType, impropers: Any
    ) -> tuple[list, numpy.ndarray]:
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

        return kept, numpy.asarray(rows, dtype=numpy.float32).reshape(-1, 2)

    def _atom_hierarchy_tuple(self, atom_type: str) -> tuple[int, ...]:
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
        return tuple(self._type_to_idx.get(ht, -1) for ht in hierarchy) + (-1,) * (
            MAX_HIER_DEPTH - len(hierarchy)
        )

    def atom_hierarchy_indices(self, atom_type: str) -> List[int]:
        """Return a list of up to MAX_HIER_DEPTH type indices for *atom_type*.

        The list goes from most specific to most generic.  Padded with -1 to
        reach MAX_HIER_DEPTH elements.
        """
        return list(self._atom_hierarchy_tuple(atom_type))

    def _compute_prepare_block(
        self,
        block_type: RefinedResidueType,
        *,
        use_default: bool | None = None,
        hier_cache: dict[str, tuple[int, ...]] | None = None,
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        self._validate_generic_references(block_type)
        atoms = block_type.atoms
        n_atoms = len(atoms)
        if self._uses_default_preparation() if use_default is None else use_default:
            cache = {} if hier_cache is None else hier_cache
            types = [
                a.atom_type if a.genbonded_type is None else a.genbonded_type
                for a in atoms
            ]
            for t in types:
                if t not in cache:
                    cache[t] = self._atom_hierarchy_tuple(t)
            hierarchy = (
                numpy.asarray([cache[t] for t in types], dtype=numpy.int32)
                if n_atoms
                else numpy.empty((0, MAX_HIER_DEPTH), dtype=numpy.int32)
            )
        else:
            hierarchy = numpy.empty((n_atoms, MAX_HIER_DEPTH), dtype=numpy.int32)
            for i in range(n_atoms):
                hierarchy[i] = self.atom_hierarchy_indices(
                    self.get_atom_chem_type(block_type, i)
                )

        # Canonical blocks still supply the hierarchy for mixed connections.
        if not _generic_block(block_type, self.gen_database.rosetta_typed):
            return (
                numpy.empty((0, 5), dtype=numpy.int32),
                numpy.empty((0, 5), dtype=numpy.float32),
                hierarchy,
            )
        neighbors = _neighbors(block_type.bond_indices)
        proper, proper_params = self.resolve_torsion_params(
            block_type, proper_torsions(neighbors)
        )
        improper, improper_params = self.resolve_improper_params(
            block_type, _impropers(neighbors)
        )

        # Tag 0 stores a proper torsion (k1..k4, offset). Tag 1 stores
        # a center and its three neighbors with parameters (k, delta).
        n = len(proper)
        shape = (n + len(improper), 5)
        graphs = numpy.empty(shape, dtype=numpy.int32)
        graphs[:n, 0] = 0
        graphs[n:, 0] = 1
        if n:
            graphs[:n, 1:] = proper
        if improper:
            graphs[n:, 1:] = improper
        params = numpy.zeros(shape, dtype=numpy.float32)
        params[:n] = proper_params
        params[n:, :2] = improper_params
        return graphs, params, hierarchy

    def prepare_block(
        self, block_type: RefinedResidueType
    ) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray]:
        """Pack tagged local torsions and the lookup hierarchy for inter-block bonds."""
        if not self._uses_default_preparation():
            return self._compute_prepare_block(block_type)
        return tuple(arr.copy() for arr in self._frozen_block(block_type))

    def _block_cache_key(self, block, uses_elements, uses_dun, references=()):
        owners = (block, self.gen_database)
        if not uses_elements:
            return owners, ()
        elements = self._element_for_atom_type
        elem_sig = tuple(elements.get(a.atom_type) for a in block.atoms)
        has_dun = uses_dun and self._dunbrack_database is not None
        if has_dun:
            owners += (self._dunbrack_database,)
        return owners, (elem_sig, *references, has_dun)

    def _frozen_block(
        self, block, hier_cache: dict[str, tuple[int, ...]] | None = None
    ):
        generic = _generic_block(block, self.gen_database.rosetta_typed)
        elements = self._element_for_atom_type
        refs = tuple(
            (a.genbonded_type, elements.get(a.genbonded_type))
            for a in block.atoms
            if a.genbonded_type is not None
        )
        owners, extra = self._block_cache_key(block, generic or refs, generic, (refs,))
        return _cached_or_build_many(
            _GEN_BLOCK_PREP_CACHE,
            owners,
            extra,
            lambda: tuple(
                map(
                    _freeze_array,
                    self._compute_prepare_block(
                        block, use_default=True, hier_cache=hier_cache
                    ),
                )
            ),
        )

    @cached_property
    def _dunbrack_lookup(self):
        dun = self._dunbrack_database
        val = _cached_or_build(
            _GEN_DUNBRACK_LOOKUP_CACHE,
            dun,
            (),
            lambda: _dunbrack_lookup_and_nchi(dun),
        )
        self._stock_dunbrack_lookup = val
        return val

    def _claimed_local_bonds(self, block):
        """Exclude scored rotations, but allow extra chis used only for sampling."""
        bonds = set(_scored_torsion_bonds(block, self._element_for_atom_type))
        names = ["phi", "psi"] if block.rama_reference is not None else []
        polymer = block.properties.polymer
        if (
            self._dunbrack_database is not None
            and polymer.is_polymer
            and polymer.backbone_type == "alpha_aa"
        ):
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
        omega = _omega_connection(block)
        claimed = None
        all_rosetta = bool(is_rosetta.all())
        conn_atoms = block.ordered_connection_atoms.tolist()
        conn_types = block.connection_bond_types.tolist()
        conn_rings = block.connection_bond_in_ring.tolist()
        conns = block.connections
        has_conj = any(c.name.startswith(CONJUGATION_PREFIX) for c in conns)
        ranges = getattr(block, "atom_all_bond_ranges", None)
        if (
            all_rosetta
            and not has_conj
            and ranges is not None
            and all(ranges[a, 1] - ranges[a, 0] != 2 for a in conn_atoms)
        ):
            linear: frozenset = frozenset()
        else:
            linear = _linear_centers(block)

        is_rosetta_list = is_rosetta.tolist() if not all_rosetta else None
        for conn, (conn_atom, ctype, cring) in enumerate(
            zip(conn_atoms, conn_types, conn_rings)
        ):
            # A 2+2 torsion rotates about the link. Either end can exclude it.
            excluded[conn] = conn == omega or conn_atom in linear
            bins[conn, 0] = _bond_btidx(ctype, bool(cring))

            # In a 3+1 torsion the axis is local. A Cartesian row cannot name
            # a conjugate partner, but named torsions can still own the axis.
            conjugate = conns[conn].name.startswith(CONJUGATION_PREFIX)
            if all_rosetta and not conjugate:
                continue
            # Most standard residues only need the connection bin above.
            if claimed is None:
                claimed = self._claimed_local_bonds(block)
            bond_to_type = block.bond_to_type
            bond_to_ringness = block.bond_to_ringness
            for path, (a, b, c) in enumerate(block.atom_paths_from_conn[conn].tolist()):
                if c < 0 or (
                    not conjugate
                    and (all_rosetta or (is_rosetta_list[a] and is_rosetta_list[b]))
                ):
                    continue
                if a in linear or b in linear or frozenset((a, b)) in claimed:
                    continue
                bond = (a, b)
                bins[conn, path + 1] = _bond_btidx(
                    bond_to_type[bond], bond_to_ringness[bond]
                )

    def _block_conn_data(
        self, block: RefinedResidueType, *, use_default: bool | None = None
    ):
        rosetta_typed = self.gen_database.rosetta_typed
        is_generic = _generic_block(block, rosetta_typed)
        has_conj = bool(block.connections) and _has_conjugation(block)
        needs_claimed = bool(block.connections) and (is_generic or has_conj)

        def _build():
            is_rosetta = numpy.asarray(
                [atom.atom_type in rosetta_typed for atom in block.atoms],
                dtype=numpy.int32,
            )
            n_conn = len(block.connections)
            if n_conn:
                bins = numpy.zeros(
                    (n_conn, MAX_PATHS_FROM_CONNECTION + 1), dtype=numpy.int32
                )
                excluded = numpy.zeros((n_conn,), dtype=numpy.int32)
                self._prepare_connection_torsions(block, is_rosetta, bins, excluded)
                return tuple(map(_freeze_array, (is_rosetta, bins, excluded)))
            return _freeze_array(is_rosetta), None, None

        if not (
            self._uses_default_preparation() if use_default is None else use_default
        ):
            return _build()
        owners, extra = self._block_cache_key(block, needs_claimed, needs_claimed)
        return _cached_or_build_many(_GEN_BLOCK_CONN_CACHE, owners, extra, _build)

    def _build_packed(
        self, block_types: tuple, block_values: Any = None, *, max_n_conn=0
    ) -> GenBondedPackedData:
        """Pack native term arrays without attaching annotations to residues."""
        use_conn_cache = self._uses_default_preparation()
        if block_values is None:
            # Packing copies the rows into new buffers; only public block results need writable copies.
            if use_conn_cache:
                hier_cache: dict[str, tuple[int, ...]] = {}
                block_values = [
                    self._frozen_block(bt, hier_cache) for bt in block_types
                ]
            else:
                block_values = [self.prepare_block(bt) for bt in block_types]
        count = len(block_types)
        if len(block_values) != count:
            raise ValueError("Expected one generic bonded annotation per block type")
        # Native views require nonzero strides even for an empty table.
        rows = max(1, sum(len(graphs) for graphs, _, _ in block_values))
        width = max(1, max((len(h) for _, _, h in block_values), default=0))
        ports = max(
            1, max_n_conn, max((len(bt.connections) for bt in block_types), default=0)
        )
        intra_subgraphs = numpy.full((rows, 5), -1, dtype=numpy.int32)
        intra_offsets = numpy.empty(count, dtype=numpy.int32)
        intra_params = numpy.zeros((rows, 5), dtype=numpy.float32)
        atom_hier = numpy.full((count, width, MAX_HIER_DEPTH), -1, dtype=numpy.int32)
        atom_is_rosetta = numpy.zeros((count, width), dtype=numpy.int32)
        # Slot zero is the connection. Each later slot describes a local axis.
        conn_bond_bins = numpy.zeros(
            (count, ports, MAX_PATHS_FROM_CONNECTION + 1), dtype=numpy.int32
        )
        conn_scored_elsewhere = numpy.zeros((count, ports), dtype=numpy.int32)
        source_atom_index = numpy.full((count, width), -1, dtype=numpy.int32)
        source_block_type_index = numpy.empty(count, dtype=numpy.int32)

        rosetta_typed = self.gen_database.rosetta_typed
        by_name = {bt.name: i for i, bt in enumerate(block_types)}
        bases = {bt.name: bt for bt in block_types if bt.name == bt.base_name}
        arange_cache = numpy.arange(width, dtype=numpy.int32)
        offset = 0
        for i, (bt, values) in enumerate(zip(block_types, block_values, strict=True)):
            graphs, parameters, hierarchy = values
            intra_offsets[i] = offset
            if len(graphs):
                stop = offset + len(graphs)
                intra_subgraphs[offset:stop] = graphs
                intra_params[offset:stop] = parameters
                offset = stop
            atom_hier[i, : len(hierarchy)] = hierarchy

            # Fragments retain the atom indices of their unsplit residue.
            source = bases.get(bt.base_name, bt) if bt.is_ligand_fragment else bt
            source_block_type_index[i] = by_name[source.name]
            n_atoms = len(bt.atoms)
            if source is bt:
                source_atom_index[i, :n_atoms] = arange_cache[:n_atoms]
            else:
                for j, atom in enumerate(bt.atoms):
                    source_atom_index[i, j] = source.atom_to_idx.get(atom.name, j)
            if use_conn_cache:
                is_rosetta_bt, bins_bt, excluded_bt = self._block_conn_data(
                    bt, use_default=True
                )
                atom_is_rosetta[i, :n_atoms] = is_rosetta_bt
                if bins_bt is not None:
                    n_conn = len(bins_bt)
                    conn_bond_bins[i, :n_conn] = bins_bt
                    conn_scored_elsewhere[i, :n_conn] = excluded_bt
            else:
                # Physical types determine ownership independently of lookup types.
                for j, atom in enumerate(bt.atoms):
                    atom_is_rosetta[i, j] = atom.atom_type in rosetta_typed
                if bt.connections:
                    self._prepare_connection_torsions(
                        bt,
                        atom_is_rosetta[i, :n_atoms],
                        conn_bond_bins[i],
                        conn_scored_elsewhere[i],
                    )

        return GenBondedPackedData(
            intra_subgraphs,
            intra_offsets,
            intra_params,
            atom_hier,
            atom_is_rosetta,
            conn_bond_bins,
            conn_scored_elsewhere,
            source_atom_index,
            source_block_type_index,
        )

    def prepare_packed(
        self, block_types: Any, block_values: Any = None, *, max_n_conn=0
    ) -> GenBondedPackedData:
        """Pack native term arrays without attaching annotations to residues."""
        block_types = tuple(block_types)
        if block_values is None and block_types and self._uses_default_preparation():
            databases = (
                (self.gen_database,)
                if self._dunbrack_database is None
                else (self.gen_database, self._dunbrack_database)
            )
            owners = (*databases, *block_types)
            elem_map = self._element_for_atom_type
            used_types = sorted(
                {
                    t
                    for bt in block_types
                    for a in bt.atoms
                    for t in (a.atom_type, a.genbonded_type)
                    if t is not None
                }
            )
            elem_sig = tuple((t, elem_map.get(t)) for t in used_types)
            extra = (int(max_n_conn), self._dunbrack_database is not None, elem_sig)

            def _build_frozen():
                packed = self._build_packed(block_types, max_n_conn=max_n_conn)
                for arr in packed:
                    _freeze_array(arr)
                return packed

            cached = _cached_or_build_many(
                _GEN_PACKED_CACHE, owners, extra, _build_frozen
            )
            return GenBondedPackedData(*(arr.copy() for arr in cached))
        return self._build_packed(
            block_types, block_values=block_values, max_n_conn=max_n_conn
        )

    def _build_inter_tables(self) -> tuple[numpy.ndarray, ...]:
        """Build and freeze database-wide inter-block lookup tables."""
        tables = build_inter_tables(
            self.gen_database, self._type_to_idx, self._torsion_row
        )
        return tuple(_freeze_array(arr) for arr in tables)

    def inter_tables(self) -> tuple[numpy.ndarray, ...]:
        """Database-wide tables, shared without retaining their database owner."""
        cached = (
            _cached_or_build(
                _GEN_INTER_TABLES_CACHE,
                self.gen_database,
                (),
                self._build_inter_tables,
            )
            if self._uses_default_preparation()
            else self._build_inter_tables()
        )
        return tuple(arr.copy() for arr in cached)


_GEN_DEFAULTS = collect_method_defaults(AtomNames, GenBondedPreparation)
