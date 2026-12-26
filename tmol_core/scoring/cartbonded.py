"""Complete Cartesian-bonded chemistry and parameter preparation for native kernels.

Host arrays preserve mature atom namespaces, exact variant overrides, scoped
reference aliases, explicit connection-owned parameters and improper ownership.
Only a frontend owns annotation lifetime and device transfer.
"""

import logging
import types
from itertools import permutations, product
from types import SimpleNamespace
from typing import Any, Generic, Mapping, TypeVar

import attrs
import numpy

from tmol_core.scoring.channels import (
    PalettePreparation,
    collect_method_defaults,
    uses_default_preparation,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

from .torsion_ownership import proper_torsions, rosetta_atom_mask
from .atom_ids import AtomNames, packed_atom_ids
from .cartbonded_connections import _compile_connection_parameters

logger = logging.getLogger(__name__)
CROSS_RES_PREFIX = "+"

_CART_DB_IMPROPER_ROOTS = WeakIdentityLRU(capacity=32)
_CART_RES_PARAMS_CACHE = WeakIdentityLRU(capacity=1024)
_CART_BLOCK_SUBGRAPHS_CACHE = WeakIdentityLRU(capacity=1024)
_CART_BLOCK_RESOLVED_CACHE = WeakIdentityLRU(capacity=1024)
_CART_PACKED_CACHE = WeakIdentityLRU(capacity=16)


def _freeze_array(arr: numpy.ndarray) -> numpy.ndarray:
    arr.flags.writeable = False
    return arr


def _copy_cart_packed(data: "CartBondedPackedData") -> "CartBondedPackedData":
    return CartBondedPackedData(
        is_fragment=data.is_fragment.copy(),
        cartbonded_subgraphs=data.cartbonded_subgraphs.copy(),
        cartbonded_subgraph_offsets=data.cartbonded_subgraph_offsets.copy(),
        cartbonded_subgraph_type_counts=data.cartbonded_subgraph_type_counts.copy(),
        cartbonded_subgraph_type_offsets=data.cartbonded_subgraph_type_offsets.copy(),
        cartbonded_subgraph_param_indices=data.cartbonded_subgraph_param_indices.copy(),
        cartbonded_max_subgraphs_per_block=data.cartbonded_max_subgraphs_per_block,
        cartbonded_atom_unique_id_index=data.cartbonded_atom_unique_id_index.copy(),
        atom_unique_ids=data.atom_unique_ids.copy(),
        atom_wildcard_ids=data.atom_wildcard_ids.copy(),
        atom_cross_ids=data.atom_cross_ids.copy(),
        cartbonded_params_hash_keys=data.cartbonded_params_hash_keys.copy(),
        cartbonded_params_hash_values=data.cartbonded_params_hash_values.copy(),
        connection_hash_keys=data.connection_hash_keys.copy(),
        connection_spans=data.connection_spans.copy(),
        connection_paths=data.connection_paths.copy(),
        atom_is_rosetta=data.atom_is_rosetta.copy(),
        rosetta_typed=data.rosetta_typed,
    )


def _insert_generic_hash_key(
    key_w_str: tuple[str, ...],
    cur_val: int,
    get_id: Any,
    table_size: int,
    occupied: list[bool],
    keys_rows: list[tuple[int, int, int, int, int]],
    param_key_to_index: dict[tuple[int, ...], int],
    *,
    need_int_key_map: bool,
    padded_key: Any = None,
) -> None:
    key = tuple(map(get_id, key_w_str))
    h = 0x1234
    for k in key:
        h = (k ^ h) * 3141 % table_size
    while occupied[h]:
        h = (h + 1) % table_size
    occupied[h] = True
    padded = key + (-1,) * (4 - len(key_w_str))
    keys_rows[h] = (*padded, cur_val)
    if need_int_key_map:
        param_key_to_index[padded if padded_key is None else padded_key(key)] = cur_val


def _build_cartbonded_hashtable(
    named_params: dict,
    atom_id_index: dict[str, int],
    *,
    need_int_key_map: bool,
    padded_key: Any = None,
):
    """Build hash_keys and hash_values bit-identical to _add_to_hashtable."""
    n_params = len(named_params)
    total_size = max(n_params, 1)
    table_size = total_size * 2
    keys_rows = [(-1, -1, -1, -1, -1)] * table_size
    occupied = [False] * table_size
    val_rows = [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)] * total_size
    str_key_to_index: dict[tuple[str, ...], int] = {}
    param_key_to_index: dict[tuple[int, ...], int] = {}

    get_id = atom_id_index.__getitem__
    for cur_val, (key_w_str, value) in enumerate(named_params.items()):
        str_key_to_index[key_w_str] = cur_val
        klen = len(key_w_str)
        if padded_key is not None or klen not in (2, 3, 4):
            _insert_generic_hash_key(
                key_w_str,
                cur_val,
                get_id,
                table_size,
                occupied,
                keys_rows,
                param_key_to_index,
                need_int_key_map=need_int_key_map,
                padded_key=padded_key,
            )
        elif klen == 4:
            k0 = get_id(key_w_str[0])
            k1 = get_id(key_w_str[1])
            k2 = get_id(key_w_str[2])
            k3 = get_id(key_w_str[3])
            h = (
                (((((0x1234 ^ k0) * 3141 % table_size) ^ k1) * 3141 % table_size) ^ k2)
                * 3141
                % table_size
            )
            h = (k3 ^ h) * 3141 % table_size
            while occupied[h]:
                h = (h + 1) % table_size
            occupied[h] = True
            keys_rows[h] = (k0, k1, k2, k3, cur_val)
            if need_int_key_map:
                param_key_to_index[(k0, k1, k2, k3)] = cur_val
        elif klen == 3:
            k0 = get_id(key_w_str[0])
            k1 = get_id(key_w_str[1])
            k2 = get_id(key_w_str[2])
            h = (
                ((((0x1234 ^ k0) * 3141 % table_size) ^ k1) * 3141 % table_size ^ k2)
                * 3141
                % table_size
            )
            while occupied[h]:
                h = (h + 1) % table_size
            occupied[h] = True
            keys_rows[h] = (k0, k1, k2, -1, cur_val)
            if need_int_key_map:
                param_key_to_index[(k0, k1, k2, -1)] = cur_val
        else:
            k0 = get_id(key_w_str[0])
            k1 = get_id(key_w_str[1])
            h = (((0x1234 ^ k0) * 3141 % table_size) ^ k1) * 3141 % table_size
            while occupied[h]:
                h = (h + 1) % table_size
            occupied[h] = True
            keys_rows[h] = (k0, k1, -1, -1, cur_val)
            if need_int_key_map:
                param_key_to_index[(k0, k1, -1, -1)] = cur_val

        vlen = len(value)
        if vlen == 7:
            val_rows[cur_val] = tuple(value)
        else:
            val_rows[cur_val] = (*value, *(0.0,) * (7 - vlen))

    hash_keys = numpy.asarray(keys_rows, dtype=numpy.int32)
    hash_values = numpy.asarray(val_rows, dtype=numpy.float32)
    return hash_keys, hash_values, str_key_to_index, param_key_to_index


@attrs.define(auto_attribs=True, slots=True, frozen=True)
class CartBondedBlockAnnotations:
    cartbonded_subgraphs: numpy.ndarray
    cartbonded_subgraph_type_counts: numpy.ndarray
    cartbonded_subgraph_type_offsets: numpy.ndarray
    cartbonded_params: dict


_Array = TypeVar("_Array")


@attrs.define(auto_attribs=True, slots=True, frozen=True)
class CartBondedPackedData(Generic[_Array]):
    """One host or device record. Only native_arrays defines kernel order."""

    is_fragment: _Array
    cartbonded_subgraphs: _Array
    cartbonded_subgraph_offsets: _Array
    cartbonded_subgraph_type_counts: _Array
    cartbonded_subgraph_type_offsets: _Array
    cartbonded_subgraph_param_indices: _Array
    cartbonded_max_subgraphs_per_block: int
    cartbonded_atom_unique_id_index: dict
    atom_unique_ids: _Array
    atom_wildcard_ids: _Array
    atom_cross_ids: _Array
    cartbonded_params_hash_keys: _Array
    cartbonded_params_hash_values: _Array
    connection_hash_keys: _Array
    connection_spans: _Array
    connection_paths: _Array
    atom_is_rosetta: _Array
    rosetta_typed: frozenset

    def native_arrays(self):
        return (
            self.atom_unique_ids,
            self.atom_wildcard_ids,
            self.atom_is_rosetta,
            self.is_fragment,
            self.atom_cross_ids,
            self.connection_hash_keys,
            self.connection_spans,
            self.connection_paths,
            self.cartbonded_params_hash_keys,
            self.cartbonded_params_hash_values,
            self.cartbonded_subgraphs,
            self.cartbonded_subgraph_offsets,
            self.cartbonded_subgraph_type_counts,
            self.cartbonded_subgraph_type_offsets,
            self.cartbonded_subgraph_param_indices,
        )


def _winning_subgraph_key(
    a: int,
    b: int,
    c: int,
    d: int,
    u_names: tuple,
    w_names: tuple,
    cartbonded_params: dict,
    wildcard_params: dict,
):
    if d != -1:
        atoms = (a, b, c, d)
    elif c != -1:
        atoms = (a, b, c)
    elif b != -1:
        atoms = (a, b)
    elif a != -1:
        atoms = (a,)
    else:
        return None
    for names, params in ((u_names, cartbonded_params), (w_names, wildcard_params)):
        if not params:
            continue
        fwd = tuple(names[i] for i in atoms)
        if fwd in params:
            return fwd
        if len(atoms) > 1:
            rev = fwd[::-1]
            if rev in params:
                return rev
    return None


def _parse_prefixed_param_keys(
    params: dict, prefix: str
) -> dict[str, tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]]:
    """Strip a common atom-ID prefix and bucket keys by their first atom name."""
    plen = len(prefix)
    buckets: dict[str, list[tuple[tuple[str, ...], tuple[str, ...]]]] = {}
    for key in params:
        if not key:
            continue
        names = []
        valid = True
        for atom_id in key:
            if not atom_id.startswith(prefix):
                valid = False
                break
            names.append(atom_id[plen:])
        if valid:
            t = tuple(names)
            buckets.setdefault(t[0], []).append((t, key))
    return {first: tuple(entries) for first, entries in buckets.items()}


def _insert_param_lookup(
    lookup: dict[tuple[int, int, int, int], tuple[str, ...]],
    parsed_by_first: dict[str, tuple[tuple[tuple[str, ...], tuple[str, ...]], ...]],
    atom_to_idx: Mapping[str, int],
) -> None:
    """Populate 4-tuple atom-index lookup with forward keys taking priority over reverse."""
    if not parsed_by_first or not atom_to_idx:
        return
    fwd_entries: list[tuple[tuple[int, int, int, int], tuple[str, ...]]] = []
    a2i_get = atom_to_idx.get
    if len(atom_to_idx) < len(parsed_by_first):
        pairs = (
            (i0, bucket)
            for first, i0 in atom_to_idx.items()
            if (bucket := parsed_by_first.get(first)) is not None
        )
    else:
        pairs = (
            (i0, bucket)
            for first, bucket in parsed_by_first.items()
            if (i0 := a2i_get(first)) is not None
        )
    for i0, bucket in pairs:
        for names, orig_key in bucket:
            n = len(names)
            if n == 4:
                i1 = a2i_get(names[1])
                if i1 is None:
                    continue
                i2 = a2i_get(names[2])
                if i2 is None:
                    continue
                i3 = a2i_get(names[3])
                if i3 is None:
                    continue
                lookup[(i3, i2, i1, i0)] = orig_key
                fwd_entries.append(((i0, i1, i2, i3), orig_key))
            elif n == 3:
                i1 = a2i_get(names[1])
                if i1 is None:
                    continue
                i2 = a2i_get(names[2])
                if i2 is None:
                    continue
                lookup[(i2, i1, i0, -1)] = orig_key
                fwd_entries.append(((i0, i1, i2, -1), orig_key))
            elif n == 2:
                i1 = a2i_get(names[1])
                if i1 is None:
                    continue
                lookup[(i1, i0, -1, -1)] = orig_key
                fwd_entries.append(((i0, i1, -1, -1), orig_key))
            elif n == 1:
                fwd_entries.append(((i0, -1, -1, -1), orig_key))
    for fwd_key, orig_key in fwd_entries:
        lookup[fwd_key] = orig_key


_ATOM_FIELD_NAMES = ("atm1", "atm2", "atm3", "atm4")
_PARAM_FIELD_NAMES = ("type", "x0", "K", "k1", "k2", "k3", "phi1", "phi2", "phi3")
_MISSING = object()


class CartBondedPreparation(AtomNames, PalettePreparation):
    def setup_native(self, database):
        db = database.scoring
        CartBondedPreparation.__init__(self, db.cartbonded, db.genbonded.rosetta_typed)

    def prepare_native(self, pbt):
        packed = self._prepared(
            "packed",
            lambda: self.prepare_packed(pbt.active_block_types),
            *pbt.scoring_sources,
        )
        return packed.native_arrays()

    def __init__(self, cart_database, rosetta_typed):
        self.cart_database = cart_database
        self.rosetta_typed = frozenset(rosetta_typed)

        def _build_improper_roots():
            return frozenset(
                imp.atm3.lstrip(CROSS_RES_PREFIX)
                for params in cart_database.residue_params.values()
                for imp in params.improper_parameters
            )

        try:
            self.improper_roots = _CART_DB_IMPROPER_ROOTS.get_or_create(
                cart_database, (), _build_improper_roots
            )
        except TypeError:
            self.improper_roots = _build_improper_roots()
        self.hash = cart_database.hash

    def _uses_default_preparation(self) -> bool:
        return uses_default_preparation(self, CartBondedPreparation, _CART_DEFAULTS)

    def find_subgraphs(self, bonds: Any, block_type: Any) -> Any:
        bondmap = {}
        for a, b in bonds.tolist():
            bondmap.setdefault(a, set()).add(b)

        lengths = [
            (atom1, atom2, -1, -1)
            for atom1, nbrs1 in bondmap.items()
            for atom2 in nbrs1
            if atom1 < atom2
        ]
        angles = [
            (atom1, atom2, atom3, -1)
            for atom1, nbrs1 in bondmap.items()
            for atom2 in nbrs1
            for atom3 in bondmap[atom2]
            if atom1 < atom3
        ]
        torsions = proper_torsions(bondmap)
        # Use atom order so separate writers produce identical parameter tables.
        improper = [
            (atom1, atom2, center, atom4)
            for name, center in block_type.atom_to_idx.items()
            if name in self.improper_roots
            for atom1, atom2, atom4 in permutations(bondmap.get(center, ()), 3)
        ]
        return (lengths, angles, torsions, improper)

    def get_raw_params_for_res(self, res: str) -> Any:
        if res in self.cart_database.residue_params:
            return (
                self.cart_database.residue_params[res].length_parameters
                + self.cart_database.residue_params[res].angle_parameters
                + self.cart_database.residue_params[res].torsion_parameters
                + self.cart_database.residue_params[res].improper_parameters
                + self.cart_database.residue_params[res].hxltorsion_parameters
            )
        return []

    def get_formatted_atoms_and_params(self, raw_params: Any) -> dict[str, Any]:
        atoms = [
            val
            for f in _ATOM_FIELD_NAMES
            if (val := getattr(raw_params, f, _MISSING)) is not _MISSING
        ]
        params = [
            val
            for f in _PARAM_FIELD_NAMES
            if (val := getattr(raw_params, f, _MISSING)) is not _MISSING
        ]
        return atoms, params

    def _build_params_for_res(self, res: str) -> dict[Any, list[Any]]:
        params_by_atom_unique_id = {}

        # Fetch the raw params from the DB
        all_params = self.get_raw_params_for_res(res)

        # res "wildcard" matches by atom name in any residue type; a leading '+'
        # marks an atom across a residue connection. The two axes are independent.
        is_wildcard = res == "wildcard"

        for param in all_params:
            # Format the raw param
            atoms, params = self.get_formatted_atoms_and_params(param)

            for i, atom in enumerate(atoms):
                if atom.startswith(CROSS_RES_PREFIX):
                    atoms[i] = self.get_atom_cross_id_name(
                        atom[len(CROSS_RES_PREFIX) :]
                    )
                elif is_wildcard:
                    atoms[i] = self.get_atom_wildcard_id_name(atom)
                else:
                    atoms[i] = self.get_atom_unique_id_name(res, atom)

            key = tuple(atoms)

            params_by_atom_unique_id[key] = params
        return params_by_atom_unique_id

    def _frozen_params_for_res(self, res: str) -> types.MappingProxyType:
        cart_res = self.cart_database.residue_params.get(res)
        if cart_res is None:
            return types.MappingProxyType({})

        def _build_frozen():
            raw = self._build_params_for_res(res)
            return types.MappingProxyType({k: tuple(v) for k, v in raw.items()})

        try:
            return _CART_RES_PARAMS_CACHE.get_or_create(cart_res, res, _build_frozen)
        except TypeError:
            return _build_frozen()

    def get_params_for_res(self, res: str) -> dict[str, Any]:
        if self._uses_default_preparation():
            frozen = self._frozen_params_for_res(res)
            return {k: list(v) for k, v in frozen.items()}
        return self._build_params_for_res(res)

    _warned_unparameterized = set()

    @classmethod
    def _warn_unparameterized(cls, block_type, lengths):
        """Warn once per type whose own bonds have no rows, as HIS_POS had; HOH (the
        readers drop water) and bonds to virtual atoms are exempt."""
        virtual = {
            i
            for i, atom in enumerate(block_type.atoms)
            if atom.atom_type == "Vrt" or atom.name in block_type.properties.virtual
        }
        if block_type.base_name in cls._warned_unparameterized | {"HOH"} or all(
            {a, b} & virtual for a, b, _, _ in lengths
        ):
            return
        cls._warned_unparameterized.add(block_type.base_name)
        logger.warning(
            "cart_bonded has no parameters for %s or its variants (first seen: %s): "
            "their bond lengths and angles are unrestrained",
            block_type.base_name,
            block_type.name,
        )

    def _parameter_name(self, block_type):
        if block_type.is_ligand_fragment:
            records = self.cart_database.residue_params
            # Fragment preparations carry the source ligand's complete
            # CartRes. Equal records must share its namespace so paths across
            # a cut still resolve to the original ligand parameters. This
            # also covers separately deserialized copies of those records.
            if records.get(block_type.name) == records.get(block_type.base_name):
                return block_type.base_name
        return (
            block_type.name
            if block_type.name in self.cart_database.residue_params
            else block_type.base_name
        )

    def _cartbonded_atom_ids(self, packed_block_types, id_index):
        """Reuse ordinary IDs unless an exact variant needs its own namespace."""
        ids = packed_block_types.atom_unique_ids
        overrides = [
            (i, bt)
            for i, bt in enumerate(packed_block_types.active_block_types)
            if self._parameter_name(bt) != bt.base_name
        ]
        if not overrides:
            return ids
        array = ids.copy()
        for i, bt in overrides:
            for j, atom in enumerate(bt.atoms):
                name = self.get_atom_unique_id_name(bt.name, atom.name)
                array[i, j] = id_index.setdefault(name, len(id_index))
        return array

    @staticmethod
    def _padded_param_key(key):
        return key + (-1,) * (4 - len(key))

    def _precompute_subgraph_param_indices(
        self,
        packed_block_types,
        subgraph_offsets,
        total_subgraphs,
        param_key_to_index,
        atom_unique_ids,
        atom_wildcard_ids,
        block_annotations,
    ):
        """Resolve invariant intra-block parameter searches once during setup."""
        # Scoped reference IDs, not the block types' own: param_key_to_index is
        # keyed on the scoped IDs and the kernel is handed the same table.
        param_indices = numpy.full(total_subgraphs, -1, dtype=numpy.int32)
        get = param_key_to_index.get

        for block_type_index, block_params in enumerate(block_annotations):
            block_offset = subgraph_offsets[block_type_index]
            unique_ids = atom_unique_ids[block_type_index].tolist()
            wildcard_ids = atom_wildcard_ids[block_type_index].tolist()
            subgraphs = numpy.asarray(
                block_params.cartbonded_subgraphs, dtype=numpy.int32
            ).tolist()
            out = [-1] * len(subgraphs)
            for local_index, (a, b, c, d) in enumerate(subgraphs):
                if d != -1:
                    found = get(
                        (unique_ids[a], unique_ids[b], unique_ids[c], unique_ids[d]), -1
                    )
                    if found == -1:
                        found = get(
                            (
                                unique_ids[d],
                                unique_ids[c],
                                unique_ids[b],
                                unique_ids[a],
                            ),
                            -1,
                        )
                    if found == -1:
                        found = get(
                            (
                                wildcard_ids[a],
                                wildcard_ids[b],
                                wildcard_ids[c],
                                wildcard_ids[d],
                            ),
                            -1,
                        )
                    if found == -1:
                        found = get(
                            (
                                wildcard_ids[d],
                                wildcard_ids[c],
                                wildcard_ids[b],
                                wildcard_ids[a],
                            ),
                            -1,
                        )
                elif c != -1:
                    found = get((unique_ids[a], unique_ids[b], unique_ids[c], -1), -1)
                    if found == -1:
                        found = get(
                            (unique_ids[c], unique_ids[b], unique_ids[a], -1), -1
                        )
                    if found == -1:
                        found = get(
                            (wildcard_ids[a], wildcard_ids[b], wildcard_ids[c], -1), -1
                        )
                    if found == -1:
                        found = get(
                            (wildcard_ids[c], wildcard_ids[b], wildcard_ids[a], -1), -1
                        )
                elif b != -1:
                    found = get((unique_ids[a], unique_ids[b], -1, -1), -1)
                    if found == -1:
                        found = get((unique_ids[b], unique_ids[a], -1, -1), -1)
                    if found == -1:
                        found = get((wildcard_ids[a], wildcard_ids[b], -1, -1), -1)
                    if found == -1:
                        found = get((wildcard_ids[b], wildcard_ids[a], -1, -1), -1)
                elif a != -1:
                    found = get((unique_ids[a], -1, -1, -1), -1)
                    if found == -1:
                        found = get((wildcard_ids[a], -1, -1, -1), -1)
                else:
                    continue
                out[local_index] = found
            if out:
                param_indices[block_offset : block_offset + len(out)] = out
        return param_indices

    def _reference_params(self, pbt, atom_ids, params):
        """Compile name fallbacks once, scoped to the actual block type.

        Keep native lookup unchanged: renamed atoms use private IDs with
        exact-name rows first and borrowed chemical-role rows second.
        Unrelated blocks never acquire that alias; ordinary types reuse their
        existing IDs and allocate no additional table.
        """
        changed = [
            (i, bt)
            for i, bt in enumerate(pbt.active_block_types)
            if any(atom.cartbonded_reference for atom in bt.atoms)
        ]
        originals = (pbt.atom_wildcard_ids, pbt.atom_cross_ids)
        if not changed:
            return originals
        tables = []
        for prefix, original in zip(("WILDCARD_ID:", "CROSS_ID:"), originals):
            rows = [
                (key, value)
                for key, value in params.items()
                if any(atom.startswith(prefix) for atom in key)
            ]
            ids = original.copy()
            for i, bt in changed:
                exact, borrowed = {}, {}
                for j, atom in enumerate(bt.atoms):
                    name = prefix + atom.name
                    if atom.cartbonded_reference:
                        scoped = prefix + f"{bt.name}:{atom.name}"
                        ids[i, j] = atom_ids.setdefault(scoped, len(atom_ids))
                    else:
                        scoped = name
                    exact[name] = (scoped,)
                    reference = prefix + (atom.cartbonded_reference or atom.name)
                    borrowed.setdefault(reference, []).append(scoped)
                # Exact supplied rows win regardless of parameter ordering.
                for names in (exact, borrowed):
                    for key, value in rows:
                        choices = [
                            names.get(atom, ()) if atom.startswith(prefix) else (atom,)
                            for atom in key
                        ]
                        for mapped in product(*choices):
                            params.setdefault(mapped, value)
            tables.append(ids)
        return tuple(tables)

    def _block_subgraphs_data(
        self, block_type: Any, *, use_default: bool | None = None
    ):
        active_roots = frozenset(
            self.improper_roots.intersection(block_type.atom_to_idx)
        )

        def _build():
            lengths, angles, torsions, improper = self.find_subgraphs(
                block_type.bond_indices, block_type
            )
            cart_subgraphs = _freeze_array(
                numpy.asarray(
                    lengths + angles + torsions + improper, dtype=numpy.int32
                ).reshape(-1, 4)
            )
            cart_subgraph_type_counts = _freeze_array(
                numpy.array([len(lengths), len(angles), len(torsions) + len(improper)])
            )
            cart_subgraph_type_offsets = _freeze_array(
                numpy.array(
                    [
                        0,
                        cart_subgraph_type_counts[0],
                        cart_subgraph_type_counts[0] + cart_subgraph_type_counts[1],
                    ]
                )
            )
            return (
                cart_subgraphs,
                cart_subgraph_type_counts,
                cart_subgraph_type_offsets,
            )

        if self._uses_default_preparation() if use_default is None else use_default:
            try:
                return _CART_BLOCK_SUBGRAPHS_CACHE.get_or_create(
                    block_type, active_roots, _build
                )
            except TypeError:
                return _build()
        return _build()

    def _resolved_block_winning_keys(
        self,
        block_type: Any,
        parameter_name: str,
        subgraphs: numpy.ndarray,
        cartbonded_params: dict,
        wildcard_params: dict,
        *,
        use_default: bool | None = None,
        parsed_cart_keys: dict | None = None,
        parsed_wildcard_keys: dict | None = None,
    ):
        active_roots = frozenset(
            self.improper_roots.intersection(block_type.atom_to_idx)
        )
        cart_res = self.cart_database.residue_params.get(parameter_name)
        wildcard_res = self.cart_database.residue_params.get("wildcard")

        def _build():
            if not cartbonded_params and not wildcard_params:
                return (
                    _freeze_array(numpy.empty(0, dtype=numpy.int32)),
                    (),
                )
            lookup: dict[tuple[int, int, int, int], tuple[str, ...]] = {}
            atom_to_idx = block_type.atom_to_idx
            if wildcard_params:
                w_parsed = (
                    parsed_wildcard_keys
                    if parsed_wildcard_keys is not None
                    else _parse_prefixed_param_keys(wildcard_params, "WILDCARD_ID:")
                )
                _insert_param_lookup(lookup, w_parsed, atom_to_idx)
            if cartbonded_params:
                u_parsed = (
                    parsed_cart_keys
                    if parsed_cart_keys is not None
                    else _parse_prefixed_param_keys(
                        cartbonded_params, "UNIQUE_ID:" + parameter_name + ":"
                    )
                )
                _insert_param_lookup(lookup, u_parsed, atom_to_idx)
            if not lookup or len(subgraphs) == 0:
                return (
                    _freeze_array(numpy.empty(0, dtype=numpy.int32)),
                    (),
                )
            lookup_get = lookup.get
            matched_indices = []
            matched_keys = []
            for local_index, sg in enumerate(
                zip(
                    subgraphs[:, 0].tolist(),
                    subgraphs[:, 1].tolist(),
                    subgraphs[:, 2].tolist(),
                    subgraphs[:, 3].tolist(),
                )
            ):
                win = lookup_get(sg)
                if win is not None:
                    matched_indices.append(local_index)
                    matched_keys.append(win)
            return (
                _freeze_array(numpy.asarray(matched_indices, dtype=numpy.int32)),
                tuple(matched_keys),
            )

        owners = [block_type]
        if cart_res is not None:
            owners.append(cart_res)
        if wildcard_res is not None:
            owners.append(wildcard_res)
        extra = (
            parameter_name,
            active_roots,
            cart_res is not None,
            wildcard_res is not None,
        )
        if not (
            self._uses_default_preparation() if use_default is None else use_default
        ):
            return _build()
        try:
            return _CART_BLOCK_RESOLVED_CACHE.get_or_create_many(owners, extra, _build)
        except TypeError:
            return _build()

    def prepare_block(self, block_type: Any) -> CartBondedBlockAnnotations:
        # Get the subgraphs for this block type
        (
            cart_subgraphs,
            cart_subgraph_type_counts,
            cart_subgraph_type_offsets,
        ) = self._block_subgraphs_data(block_type)

        # Fetch the params from the database, updating the atom id store if necessary
        # An exact patched name replaces this residue's complete CartRes.
        # Keep its atom namespace separate so the unpatched type, other
        # variants and other score terms can retain their existing parameters.
        parameter_name = self._parameter_name(block_type)
        cartbonded_params = self.get_params_for_res(parameter_name)
        if parameter_name not in self.cart_database.residue_params:
            n_lengths = int(cart_subgraph_type_counts[0])
            self._warn_unparameterized(block_type, cart_subgraphs[:n_lengths].tolist())
        cb_block_ann = CartBondedBlockAnnotations(
            cartbonded_subgraphs=cart_subgraphs.copy(),
            cartbonded_subgraph_type_counts=cart_subgraph_type_counts.copy(),
            cartbonded_subgraph_type_offsets=cart_subgraph_type_offsets.copy(),
            cartbonded_params=cartbonded_params,
        )
        return cb_block_ann

    def _resolve_fast_subgraph_param_indices(
        self,
        block_types,
        block_annotations,
        packed_block_types,
        subgraph_offsets,
        total_subgraphs,
        named_params,
        cbet_atom_unique_id_index,
        str_key_to_index,
        param_key_to_index,
        atom_unique_ids,
        atom_wildcard_ids,
        wildcard_dict,
    ):
        subgraph_param_indices = numpy.full(total_subgraphs, -1, dtype=numpy.int32)
        lookup_param_idx = str_key_to_index.__getitem__
        parsed_wildcard = (
            _parse_prefixed_param_keys(wildcard_dict, "WILDCARD_ID:")
            if wildcard_dict
            else {}
        )
        parsed_cart_cache: dict[str, dict] = {}
        for block_type_index, (bt, block_params) in enumerate(
            zip(block_types, block_annotations)
        ):
            parameter_name = self._parameter_name(bt)
            block_offset = int(subgraph_offsets[block_type_index])
            if parameter_name == "wildcard":
                if not param_key_to_index:
                    _, _, _, param_key_to_index = _build_cartbonded_hashtable(
                        named_params,
                        cbet_atom_unique_id_index,
                        need_int_key_map=True,
                    )
                single = self._precompute_subgraph_param_indices(
                    packed_block_types,
                    numpy.array([0], dtype=numpy.int32),
                    block_params.cartbonded_subgraphs.shape[0],
                    param_key_to_index,
                    atom_unique_ids[block_type_index : block_type_index + 1],
                    atom_wildcard_ids[block_type_index : block_type_index + 1],
                    [block_params],
                )
                subgraph_param_indices[block_offset : block_offset + len(single)] = (
                    single
                )
                continue
            parsed_cart = parsed_cart_cache.get(parameter_name)
            if parsed_cart is None:
                parsed_cart = (
                    _parse_prefixed_param_keys(
                        block_params.cartbonded_params,
                        "UNIQUE_ID:" + parameter_name + ":",
                    )
                    if block_params.cartbonded_params
                    else {}
                )
                parsed_cart_cache[parameter_name] = parsed_cart
            matched_indices, matched_keys = self._resolved_block_winning_keys(
                bt,
                parameter_name,
                block_params.cartbonded_subgraphs,
                block_params.cartbonded_params,
                wildcard_dict,
                use_default=True,
                parsed_cart_keys=parsed_cart,
                parsed_wildcard_keys=parsed_wildcard,
            )
            if len(matched_keys):
                subgraph_param_indices[block_offset + matched_indices] = numpy.fromiter(
                    map(lookup_param_idx, matched_keys),
                    dtype=numpy.int32,
                    count=len(matched_keys),
                )
        return subgraph_param_indices

    def _build_packed(
        self,
        block_types: tuple,
        block_annotations: Any = None,
        *,
        atom_ids: Any = None,
    ) -> CartBondedPackedData:
        ids = atom_ids if atom_ids is not None else packed_atom_ids(block_types)
        packed_block_types = SimpleNamespace(
            active_block_types=block_types, **vars(ids)
        )
        use_default = self._uses_default_preparation()
        use_fast_resolved = (
            block_annotations is None and atom_ids is None and use_default
        )
        if block_annotations is None:
            if use_default:
                block_annotations = []
                for bt in block_types:
                    (
                        cart_subgraphs,
                        cart_subgraph_type_counts,
                        cart_subgraph_type_offsets,
                    ) = self._block_subgraphs_data(bt, use_default=True)
                    parameter_name = self._parameter_name(bt)
                    cartbonded_params = self._frozen_params_for_res(parameter_name)
                    if parameter_name not in self.cart_database.residue_params:
                        n_lengths = int(cart_subgraph_type_counts[0])
                        self._warn_unparameterized(
                            bt, cart_subgraphs[:n_lengths].tolist()
                        )
                    block_annotations.append(
                        CartBondedBlockAnnotations(
                            cartbonded_subgraphs=cart_subgraphs,
                            cartbonded_subgraph_type_counts=cart_subgraph_type_counts,
                            cartbonded_subgraph_type_offsets=cart_subgraph_type_offsets,
                            cartbonded_params=cartbonded_params,
                        )
                    )
            else:
                block_annotations = [self.prepare_block(bt) for bt in block_types]
        # Aggregate the subgraphs and collect metadata
        total_subgraphs = sum(
            annotation.cartbonded_subgraphs.shape[0] for annotation in block_annotations
        )
        subgraphs = numpy.full((total_subgraphs, 4), -1, dtype=numpy.int32)
        subgraph_offsets = []
        subgraph_type_counts = []
        subgraph_type_offsets = []
        offset = 0
        max_subgraphs_per_block = 0
        for bt_params in block_annotations:
            subgraph_offsets.append(offset)
            n_subgraphs = bt_params.cartbonded_subgraphs.shape[0]
            subgraph_type_counts.append(bt_params.cartbonded_subgraph_type_counts)
            subgraph_type_offsets.append(bt_params.cartbonded_subgraph_type_offsets)
            subgraphs[offset : offset + n_subgraphs] = bt_params.cartbonded_subgraphs
            offset += n_subgraphs

            max_subgraphs_per_block = max(
                max_subgraphs_per_block, offset - subgraph_offsets[-1]
            )
        subgraph_offsets = numpy.asarray(subgraph_offsets, dtype=numpy.int32)
        subgraph_type_counts = numpy.asarray(subgraph_type_counts, dtype=numpy.int32)
        subgraph_type_offsets = numpy.asarray(subgraph_type_offsets, dtype=numpy.int32)

        # Aggregate the params
        # we will be adding new "wildcard" atom ids, so we will copy the
        # atom_unique_id_index annotation
        cbet_atom_unique_id_index = packed_block_types.atom_unique_id_index.copy()
        atom_unique_ids = self._cartbonded_atom_ids(
            packed_block_types, cbet_atom_unique_id_index
        )

        # get the params not associated with any specific residue
        wildcard_dict = (
            self._frozen_params_for_res("wildcard")
            if use_default
            else self.get_params_for_res("wildcard")
        )
        wildcard_params = wildcard_dict.items()

        # we have perhaps created new atom ids for this "wildcard" residue name,
        # so we must expand our set of unique atom ids.
        for key, _ in wildcard_params:
            for at in key:
                if at not in cbet_atom_unique_id_index:
                    cbet_atom_unique_id_index[at] = len(cbet_atom_unique_id_index)

        # Collect each parameter key once. Residue variants with the same base
        # name share cached parameter dictionaries, and hash lookup uses the
        # first inserted value for duplicate keys.
        seen_dicts = set()
        unique_param_dicts = []
        for annotation in block_annotations:
            params_dict = annotation.cartbonded_params
            dict_id = id(params_dict)
            if dict_id not in seen_dicts:
                seen_dicts.add(dict_id)
                unique_param_dicts.append(params_dict)

        named_params = {}
        for params_dict in unique_param_dicts:
            for key_w_str, value in params_dict.items():
                for at in key_w_str:
                    if at not in cbet_atom_unique_id_index:
                        cbet_atom_unique_id_index[at] = len(cbet_atom_unique_id_index)
                named_params.setdefault(key_w_str, value)

        for key_w_str, value in wildcard_params:
            named_params.setdefault(key_w_str, value)
        atom_wildcard_ids, atom_cross_ids = self._reference_params(
            packed_block_types, cbet_atom_unique_id_index, named_params
        )
        has_ref_blocks = atom_wildcard_ids is not packed_block_types.atom_wildcard_ids
        need_int_key_map = (not use_fast_resolved) or has_ref_blocks
        hash_keys, hash_values, str_key_to_index, param_key_to_index = (
            _build_cartbonded_hashtable(
                named_params,
                cbet_atom_unique_id_index,
                need_int_key_map=need_int_key_map,
                padded_key=None if use_default else self._padded_param_key,
            )
        )

        # Intra-block topology and atom naming are fixed for a packed block
        # type. Resolve the exact/reversed/wildcard parameter search once here
        # instead of repeating four hash probes in every scoring invocation.
        if use_fast_resolved and not has_ref_blocks:
            subgraph_param_indices = self._resolve_fast_subgraph_param_indices(
                block_types,
                block_annotations,
                packed_block_types,
                subgraph_offsets,
                total_subgraphs,
                named_params,
                cbet_atom_unique_id_index,
                str_key_to_index,
                param_key_to_index,
                atom_unique_ids,
                atom_wildcard_ids,
                wildcard_dict,
            )
        else:
            subgraph_param_indices = self._precompute_subgraph_param_indices(
                packed_block_types,
                subgraph_offsets,
                total_subgraphs,
                param_key_to_index,
                atom_unique_ids,
                atom_wildcard_ids,
                block_annotations,
            )

        connection_keys, connection_spans, connection_paths, connection_values = (
            _compile_connection_parameters(
                self.cart_database.connection_params,
                packed_block_types,
                len(hash_values),
            )
        )
        if len(connection_values):
            hash_values = numpy.concatenate((hash_values, connection_values), axis=0)
        return CartBondedPackedData(
            is_fragment=numpy.asarray(
                [bt.is_ligand_fragment for bt in block_types], dtype=numpy.int32
            ),
            cartbonded_subgraphs=subgraphs,
            cartbonded_subgraph_offsets=subgraph_offsets,
            cartbonded_subgraph_type_counts=subgraph_type_counts,
            cartbonded_subgraph_type_offsets=subgraph_type_offsets,
            cartbonded_subgraph_param_indices=subgraph_param_indices,
            cartbonded_max_subgraphs_per_block=max_subgraphs_per_block,
            cartbonded_atom_unique_id_index=cbet_atom_unique_id_index,
            atom_unique_ids=atom_unique_ids,
            atom_wildcard_ids=atom_wildcard_ids,
            atom_cross_ids=atom_cross_ids,
            cartbonded_params_hash_keys=hash_keys,
            cartbonded_params_hash_values=hash_values,
            connection_hash_keys=connection_keys,
            connection_spans=connection_spans,
            connection_paths=connection_paths,
            atom_is_rosetta=self.ownership_mask(block_types),
            rosetta_typed=self.rosetta_typed,
        )

    def prepare_packed(
        self,
        block_types: Any,
        block_annotations: Any = None,
        *,
        atom_ids: Any = None,
    ) -> CartBondedPackedData:
        block_types = tuple(block_types)
        if (
            block_annotations is None
            and atom_ids is None
            and block_types
            and self._uses_default_preparation()
        ):

            def _build_frozen():
                packed = self._build_packed(block_types)
                for field_name in (
                    "is_fragment",
                    "cartbonded_subgraphs",
                    "cartbonded_subgraph_offsets",
                    "cartbonded_subgraph_type_counts",
                    "cartbonded_subgraph_type_offsets",
                    "cartbonded_subgraph_param_indices",
                    "atom_unique_ids",
                    "atom_wildcard_ids",
                    "atom_cross_ids",
                    "cartbonded_params_hash_keys",
                    "cartbonded_params_hash_values",
                    "connection_hash_keys",
                    "connection_spans",
                    "connection_paths",
                    "atom_is_rosetta",
                ):
                    _freeze_array(getattr(packed, field_name))
                return packed

            try:
                cached = _CART_PACKED_CACHE.get_or_create_many(
                    (self.cart_database, *block_types),
                    (self.rosetta_typed, frozenset(self.improper_roots)),
                    _build_frozen,
                )
                return _copy_cart_packed(cached)
            except TypeError:
                pass
        return self._build_packed(
            block_types, block_annotations=block_annotations, atom_ids=atom_ids
        )

    def ownership_mask(self, block_types: Any) -> numpy.ndarray:
        return rosetta_atom_mask(block_types, self.rosetta_typed)


_CART_DEFAULTS = collect_method_defaults(AtomNames, CartBondedPreparation)
