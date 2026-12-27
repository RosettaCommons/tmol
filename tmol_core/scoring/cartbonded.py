"""Complete Cartesian-bonded chemistry and parameter preparation for native kernels.

Host arrays preserve mature atom namespaces, exact variant overrides, scoped
reference aliases, explicit connection-owned parameters and improper ownership.
Only a frontend owns annotation lifetime and device transfer.
"""

import array
import logging
import types
from itertools import chain, permutations, product
from types import SimpleNamespace
from typing import Any, Generic, TypeVar

import attrs
import numpy

from tmol_core.array import exclusive_cumsum
from tmol_core.scoring.channels import (
    PalettePreparation,
    collect_method_defaults,
    uses_default_preparation,
)
from tmol_core.weak_identity_cache import WeakIdentityLRU

from . import (
    _cached_or_build,
    _cached_or_build_many,
    _copy_record,
    _freeze_array,
    _freeze_record,
)
from .hash_util import _hash_fun
from .torsion_ownership import proper_torsions, rosetta_atom_mask
from .atom_ids import AtomNames, packed_atom_ids
from .cartbonded_connections import _compile_connection_parameters

logger = logging.getLogger(__name__)
CROSS_RES_PREFIX = "+"

_CART_DB_IMPROPER_ROOTS = WeakIdentityLRU(capacity=32)
_CART_RES_PARAMS_CACHE = WeakIdentityLRU(capacity=1024)
_CART_BLOCK_SUBGRAPHS_CACHE = WeakIdentityLRU(capacity=1024)
_CART_PACKED_CACHE = WeakIdentityLRU(capacity=16)


def _build_cartbonded_hashtable(
    named_params: dict,
    atom_id_index: dict[str, int],
    *,
    need_int_key_map: bool,
    need_str_key_map: bool = True,
    padded_key: Any = None,
):
    """Build hash_keys and hash_values bit-identical to _add_to_hashtable."""
    total_size = max(len(named_params), 1)
    table_size = total_size * 2
    str_key_to_index: dict[tuple[str, ...], int] = {}
    param_key_to_index: dict[tuple[int, ...], int] = {}
    get_id = atom_id_index.__getitem__
    pads = ((), (-1,), (-1, -1), (-1, -1, -1))

    if all(len(key) <= 4 for key in named_params):
        kbuf = array.array("i", [-1]) * (table_size * 5)
        vbuf = array.array("f", [0.0]) * (total_size * 7)
        for cur_val, (key_w_str, value) in enumerate(named_params.items()):
            if need_str_key_map:
                str_key_to_index[key_w_str] = cur_val
            key = tuple(map(get_id, key_w_str))
            h = 0x1234
            for kv in key:
                h = (kv ^ h) * 3141 % table_size
            base = h * 5
            while kbuf[base + 4] != -1:
                h = 0 if h + 1 == table_size else h + 1
                base = h * 5
            for idx_k, kv in enumerate(key):
                kbuf[base + idx_k] = kv
            kbuf[base + 4] = cur_val
            if need_int_key_map:
                param_key_to_index[
                    key + pads[4 - len(key)] if padded_key is None else padded_key(key)
                ] = cur_val
            vbase = cur_val * 7
            for idx_v, vv in enumerate(value):
                vbuf[vbase + idx_v] = vv

        hash_keys = (
            numpy.frombuffer(kbuf, dtype=numpy.int32).reshape(table_size, 5).copy()
        )
        hash_values = (
            numpy.frombuffer(vbuf, dtype=numpy.float32).reshape(total_size, 7).copy()
        )
        return hash_keys, hash_values, str_key_to_index, param_key_to_index

    keys_rows = [(-1, -1, -1, -1, -1)] * table_size
    val_rows = [(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)] * total_size
    for cur_val, (key_w_str, value) in enumerate(named_params.items()):
        if need_str_key_map:
            str_key_to_index[key_w_str] = cur_val
        key = tuple(map(get_id, key_w_str))
        padded = key + (pads[4 - len(key)] if len(key) <= 4 else ())
        h = _hash_fun(key, table_size)
        while keys_rows[h][-1] != -1:
            h = (h + 1) % table_size
        keys_rows[h] = (*padded, cur_val)
        if need_int_key_map:
            param_key_to_index[padded if padded_key is None else padded_key(key)] = (
                cur_val
            )
        val_rows[cur_val] = (
            tuple(value) if len(value) == 7 else (*value, *(0.0,) * (7 - len(value)))
        )
    return (
        numpy.asarray(keys_rows, dtype=numpy.int32),
        numpy.asarray(val_rows, dtype=numpy.float32),
        str_key_to_index,
        param_key_to_index,
    )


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


_CART_PACKED_FIELDS = tuple(f.name for f in attrs.fields(CartBondedPackedData))


def _local_param_keys(params, prefix):
    """Index block-local paths by atom name. Exact orientation wins over reverse."""
    lookup = {}
    for key in params:
        if not 1 <= len(key) <= 4 or not all(atom.startswith(prefix) for atom in key):
            continue
        path = tuple(atom[len(prefix) :] for atom in key)
        pad = (None,) * (4 - len(path))
        lookup[path + pad] = key
        lookup.setdefault(path[::-1] + pad, key)
    return lookup


_ATOM_FIELD_NAMES = ("atm1", "atm2", "atm3", "atm4")
_PARAM_FIELD_NAMES = ("type", "x0", "K", "k1", "k2", "k3", "phi1", "phi2", "phi3")
_MISSING = object()


def _present_fields(record, fields):
    return [
        value
        for field in fields
        if (value := getattr(record, field, _MISSING)) is not _MISSING
    ]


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

        self.improper_roots = _cached_or_build(
            _CART_DB_IMPROPER_ROOTS, cart_database, (), _build_improper_roots
        )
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
            record = self.cart_database.residue_params[res]
            return (
                record.length_parameters
                + record.angle_parameters
                + record.torsion_parameters
                + record.improper_parameters
                + record.hxltorsion_parameters
            )
        return []

    def get_formatted_atoms_and_params(self, raw_params: Any) -> dict[str, Any]:
        return (
            _present_fields(raw_params, _ATOM_FIELD_NAMES),
            _present_fields(raw_params, _PARAM_FIELD_NAMES),
        )

    def _build_params_for_res(self, res: str) -> dict[Any, list[Any]]:
        result = {}
        # Stock parameter keys repeat the same atom names in many paths.
        names = {} if self._uses_default_preparation() else None
        for param in self.get_raw_params_for_res(res):
            atoms, params = self.get_formatted_atoms_and_params(param)
            for i, atom in enumerate(atoms):
                cache_name = names is not None and type(atom) is str
                if cache_name and atom in names:
                    atoms[i] = names[atom]
                    continue
                if atom.startswith(CROSS_RES_PREFIX):
                    atoms[i] = self.get_atom_cross_id_name(
                        atom[len(CROSS_RES_PREFIX) :]
                    )
                elif res == "wildcard":
                    atoms[i] = self.get_atom_wildcard_id_name(atom)
                else:
                    atoms[i] = self.get_atom_unique_id_name(res, atom)
                if cache_name:
                    names[atom] = atoms[i]
            result[tuple(atoms)] = params
        return result

    def _frozen_params_for_res(self, res: str) -> types.MappingProxyType:
        cart_res = self.cart_database.residue_params.get(res)
        if cart_res is None:
            return types.MappingProxyType({})

        def _build_frozen():
            prefix = "WILDCARD_ID:" if res == "wildcard" else f"UNIQUE_ID:{res}:"
            names: dict[str, str] = {}

            def _map(atom: str) -> str:
                mapped = names.get(atom)
                if mapped is not None:
                    return mapped
                mapped = (
                    "CROSS_ID:" + atom[len(CROSS_RES_PREFIX) :]
                    if atom.startswith(CROSS_RES_PREFIX)
                    else prefix + atom
                )
                names[atom] = mapped
                return mapped

            result: dict[tuple[str, ...], tuple[Any, ...]] = {}
            for p in cart_res.length_parameters:
                result[(_map(p.atm1), _map(p.atm2))] = (p.type, p.x0, p.K)
            for p in cart_res.angle_parameters:
                result[(_map(p.atm1), _map(p.atm2), _map(p.atm3))] = (
                    p.type,
                    p.x0,
                    p.K,
                )
            for p in chain(
                cart_res.torsion_parameters,
                cart_res.improper_parameters,
                cart_res.hxltorsion_parameters,
            ):
                result[(_map(p.atm1), _map(p.atm2), _map(p.atm3), _map(p.atm4))] = (
                    p.type,
                    p.k1,
                    p.k2,
                    p.k3,
                    p.phi1,
                    p.phi2,
                    p.phi3,
                )
            return types.MappingProxyType(result)

        return _cached_or_build(_CART_RES_PARAMS_CACHE, cart_res, res, _build_frozen)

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
                atoms = [a, b, c, d]
                while atoms and atoms[-1] == -1:
                    atoms.pop()
                if not atoms:
                    continue
                pad = (-1,) * (4 - len(atoms))
                for ids in (unique_ids, wildcard_ids):
                    forward = tuple(map(ids.__getitem__, atoms))
                    found = get(forward + pad, -1)
                    if found == -1 and len(atoms) > 1:
                        found = get(forward[::-1] + pad, -1)
                    if found != -1:
                        break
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
            rows = lengths + angles + torsions + improper
            if use_default:
                # Stock find_subgraphs returns four integers per row.
                graphs = numpy.fromiter(
                    chain.from_iterable(rows), numpy.int32, 4 * len(rows)
                ).reshape(-1, 4)
            else:
                graphs = numpy.asarray(rows, dtype=numpy.int32).reshape(-1, 4)
            counts = numpy.array(
                [len(lengths), len(angles), len(torsions) + len(improper)]
            )
            return tuple(map(_freeze_array, (graphs, counts, exclusive_cumsum(counts))))

        if self._uses_default_preparation() if use_default is None else use_default:
            return _cached_or_build(
                _CART_BLOCK_SUBGRAPHS_CACHE, block_type, active_roots, _build
            )
        return _build()

    def _prepare_block_annotation(
        self, block_type: Any, *, frozen: bool = False
    ) -> CartBondedBlockAnnotations:
        graphs, counts, offsets = (
            self._block_subgraphs_data(block_type, use_default=True)
            if frozen
            else self._block_subgraphs_data(block_type)
        )
        # An exact patched name replaces this residue's complete CartRes.
        # Keep its atom namespace separate so the unpatched type, other
        # variants and other score terms can retain their existing parameters.
        parameter_name = self._parameter_name(block_type)
        cartbonded_params = (
            self._frozen_params_for_res(parameter_name)
            if frozen
            else self.get_params_for_res(parameter_name)
        )
        if parameter_name not in self.cart_database.residue_params:
            self._warn_unparameterized(block_type, graphs[: int(counts[0])].tolist())
        arrays = (graphs, counts, offsets)
        if not frozen:
            arrays = tuple(array.copy() for array in arrays)
        return CartBondedBlockAnnotations(*arrays, cartbonded_params)

    def prepare_block(self, block_type: Any) -> CartBondedBlockAnnotations:
        return self._prepare_block_annotation(block_type, frozen=False)

    @staticmethod
    def _pack4(ids: numpy.ndarray) -> numpy.ndarray:
        return (
            ((ids[:, 0] + 1).astype(numpy.uint64) << 48)
            | ((ids[:, 1] + 1).astype(numpy.uint64) << 32)
            | ((ids[:, 2] + 1).astype(numpy.uint64) << 16)
            | (ids[:, 3] + 1).astype(numpy.uint64)
        )

    @staticmethod
    def _resolve_fast_subgraph_param_indices(
        subgraphs: numpy.ndarray,
        sizes: numpy.ndarray,
        atom_unique_ids: numpy.ndarray,
        atom_wildcard_ids: numpy.ndarray,
        hash_keys: numpy.ndarray,
    ) -> numpy.ndarray:
        n_sub = len(subgraphs)
        if n_sub == 0:
            return numpy.empty(0, dtype=numpy.int32)
        valid = hash_keys[:, 4] >= 0
        if not numpy.any(valid):
            return numpy.full(n_sub, -1, dtype=numpy.int32)
        rows = hash_keys[valid]
        vals = rows[:, 4]
        fwd = CartBondedPreparation._pack4(rows)
        k0 = (rows[:, 0] + 1).astype(numpy.uint64)
        k1 = (rows[:, 1] + 1).astype(numpy.uint64)
        k2 = (rows[:, 2] + 1).astype(numpy.uint64)
        k3 = (rows[:, 3] + 1).astype(numpy.uint64)
        is4, is3 = k3 != 0, (k3 == 0) & (k2 != 0)
        has_rev = is4 | is3 | (k1 != 0)
        rev = (
            (numpy.where(is4, k3, numpy.where(is3, k2, k1)) << 48)
            | (numpy.where(is4, k2, numpy.where(is3, k1, k0)) << 32)
            | (numpy.where(is4, k1, numpy.where(is3, k0, 0)) << 16)
            | numpy.where(is4, k0, 0)
        )[has_rev]
        rev_vals = vals[has_rev]

        fwd_order = numpy.argsort(fwd)
        t_k, t_v = fwd[fwd_order], vals[fwd_order]
        pos = numpy.searchsorted(t_k, rev)
        in_fwd = (pos < len(t_k)) & (t_k[numpy.minimum(pos, len(t_k) - 1)] == rev)
        if not numpy.all(in_fwd):
            all_k = numpy.concatenate((t_k, rev[~in_fwd]))
            all_v = numpy.concatenate((t_v, rev_vals[~in_fwd]))
            order = numpy.argsort(all_k, kind="mergesort")
            t_k, t_v = all_k[order], all_v[order]

        block_for_sub = numpy.repeat(numpy.arange(len(sizes), dtype=numpy.int32), sizes)
        pad_col = numpy.full((len(sizes), 1), -1, dtype=numpy.int32)
        n_t = len(t_k)
        q_u = CartBondedPreparation._pack4(
            numpy.concatenate((atom_unique_ids, pad_col), axis=1)[
                block_for_sub[:, None], subgraphs
            ]
        )
        idx = numpy.searchsorted(t_k, q_u)
        idx_c = numpy.minimum(idx, n_t - 1)
        hit = (idx < n_t) & (t_k[idx_c] == q_u)
        spi = numpy.full(n_sub, -1, dtype=numpy.int32)
        spi[hit] = t_v[idx_c[hit]]

        miss = numpy.flatnonzero(~hit)
        if len(miss):
            q_w = CartBondedPreparation._pack4(
                numpy.concatenate((atom_wildcard_ids, pad_col), axis=1)[
                    block_for_sub[miss, None], subgraphs[miss]
                ]
            )
            idx_w = numpy.searchsorted(t_k, q_w)
            idx_wc = numpy.minimum(idx_w, n_t - 1)
            hit_w = (idx_w < n_t) & (t_k[idx_wc] == q_w)
            if numpy.any(hit_w):
                spi[miss[hit_w]] = t_v[idx_wc[hit_w]]
        return spi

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
        if block_annotations is None:
            if use_default:
                topo_cache: dict[tuple, tuple] = {}
                improper_roots = self.improper_roots
                records = self.cart_database.residue_params
                block_annotations = []
                for bt in block_types:
                    centers = tuple(
                        idx
                        for name, idx in bt.atom_to_idx.items()
                        if name in improper_roots
                    )
                    tk = (
                        bt.bond_indices.shape,
                        bt.bond_indices.dtype,
                        bt.bond_indices.tobytes(),
                        centers,
                    )
                    sg = topo_cache.get(tk)
                    if sg is None:
                        sg = self._block_subgraphs_data(bt, use_default=True)
                        topo_cache[tk] = sg
                    parameter_name = self._parameter_name(bt)
                    cartbonded_params = self._frozen_params_for_res(parameter_name)
                    if parameter_name not in records:
                        self._warn_unparameterized(bt, sg[0][: int(sg[1][0])].tolist())
                    block_annotations.append(
                        CartBondedBlockAnnotations(*sg, cartbonded_params)
                    )
            else:
                block_annotations = [self.prepare_block(bt) for bt in block_types]
        graphs = [ann.cartbonded_subgraphs for ann in block_annotations]
        sizes = numpy.asarray([len(g) for g in graphs], dtype=numpy.int32)
        subgraph_offsets = exclusive_cumsum(sizes)
        subgraphs = (
            numpy.concatenate(graphs, dtype=numpy.int32, casting="unsafe")
            if graphs
            else numpy.empty((0, 4), dtype=numpy.int32)
        )
        subgraph_type_counts = numpy.asarray(
            [ann.cartbonded_subgraph_type_counts for ann in block_annotations],
            dtype=numpy.int32,
        )
        subgraph_type_offsets = numpy.asarray(
            [ann.cartbonded_subgraph_type_offsets for ann in block_annotations],
            dtype=numpy.int32,
        )

        cbet_atom_unique_id_index = packed_block_types.atom_unique_id_index.copy()
        atom_unique_ids = self._cartbonded_atom_ids(
            packed_block_types, cbet_atom_unique_id_index
        )

        wildcard_dict = (
            self._frozen_params_for_res("wildcard")
            if use_default
            else self.get_params_for_res("wildcard")
        )
        # Preserve the two insertion orders: wildcard atoms receive IDs first,
        # but residue-specific parameters precede wildcard rows in the native table.
        unique_dicts = {
            id(a.cartbonded_params): a.cartbonded_params for a in block_annotations
        }
        named_params = {}
        for params in unique_dicts.values():
            for key, value in params.items():
                named_params.setdefault(key, value)
        for key in chain(wildcard_dict, named_params):
            for atom in key:
                if atom not in cbet_atom_unique_id_index:
                    cbet_atom_unique_id_index[atom] = len(cbet_atom_unique_id_index)
        for key, value in wildcard_dict.items():
            named_params.setdefault(key, value)
        atom_wildcard_ids, atom_cross_ids = self._reference_params(
            packed_block_types, cbet_atom_unique_id_index, named_params
        )
        index_vals = cbet_atom_unique_id_index.values()
        ids_fit_u16 = (
            (not index_vals or (min(index_vals) >= 0 and max(index_vals) <= 65534))
            and (
                atom_unique_ids.size == 0
                or (
                    int(atom_unique_ids.min()) >= -1
                    and int(atom_unique_ids.max()) <= 65534
                )
            )
            and (
                atom_wildcard_ids.size == 0
                or (
                    int(atom_wildcard_ids.min()) >= -1
                    and int(atom_wildcard_ids.max()) <= 65534
                )
            )
        )
        use_vectorized_spi = (
            use_default
            and ids_fit_u16
            and subgraphs.ndim == 2
            and subgraphs.shape[1] == 4
            and all(len(key) <= 4 for key in named_params)
        )
        hash_keys, hash_values, _, param_key_to_index = _build_cartbonded_hashtable(
            named_params,
            cbet_atom_unique_id_index,
            need_int_key_map=not use_vectorized_spi,
            need_str_key_map=False,
            padded_key=None if use_default else self._padded_param_key,
        )

        # Intra-block topology and atom naming are fixed for a packed block
        # type. Resolve the exact/reversed/wildcard parameter search once here
        # instead of repeating four hash probes in every scoring invocation.
        if use_vectorized_spi:
            subgraph_param_indices = self._resolve_fast_subgraph_param_indices(
                subgraphs,
                sizes,
                atom_unique_ids,
                atom_wildcard_ids,
                hash_keys,
            )
        else:
            subgraph_param_indices = self._precompute_subgraph_param_indices(
                packed_block_types,
                subgraph_offsets,
                len(subgraphs),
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
            cartbonded_max_subgraphs_per_block=int(sizes.max(initial=0)),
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
                return _freeze_record(
                    self._build_packed(block_types), _CART_PACKED_FIELDS
                )

            cached = _cached_or_build_many(
                _CART_PACKED_CACHE,
                (self.cart_database, *block_types),
                (self.rosetta_typed, frozenset(self.improper_roots)),
                _build_frozen,
            )
            return _copy_record(cached, _CART_PACKED_FIELDS)
        return self._build_packed(
            block_types, block_annotations=block_annotations, atom_ids=atom_ids
        )

    def ownership_mask(self, block_types: Any) -> numpy.ndarray:
        return rosetta_atom_mask(block_types, self.rosetta_typed)


_CART_DEFAULTS = collect_method_defaults(AtomNames, CartBondedPreparation)
