"""Framework-neutral packed residue-type palette backed by ``tmol_core.runtime``."""

from collections.abc import Sequence
from functools import cached_property
import sys
from typing import Any, ClassVar, Protocol, Self

import attrs
import numpy

from tmol_core.chemical.packed import PackedBlockTypesData, PackedBlockTypesDeviceMixin
from tmol_core.chemical.restypes import (
    RefinedResidueType,
    ResidueTypeSet,
    _cached_refined_from_raw_batch,
    cached_refined_from_raw,
)
from tmol_core.runtime import (
    Array,
    Backend,
    Device,
    backend_for_array,
    backend_name_for_object,
    get_runtime,
    register_pytree_class,
)

MAX_N_CONN = 12


class _ResidueIndex(Protocol):
    """The pandas.Index operation used to look up residue names."""

    def get_indexer(self, target: list[str], /) -> numpy.ndarray:
        """Return positions in target order, with -1 for absent names."""
        ...


@attrs.frozen(eq=False)
class _ResidueContext:
    """Keep array-valued collections and indexes comparable by identity in JAX."""

    value: Any

    @classmethod
    def wrap(cls, value: Any) -> Self | None:
        return value if value is None or isinstance(value, cls) else cls(value)


# attrs uses these input types in the public PackedBlockTypes constructor.
def _wrap_set(value: ResidueTypeSet | None) -> _ResidueContext | None:
    return _ResidueContext.wrap(value)


def _wrap_index(value: _ResidueIndex | None) -> _ResidueContext | None:
    return _ResidueContext.wrap(value)


def _upload_packed_arrays(
    b: Backend, arrays: dict[str, numpy.ndarray], dev: Device
) -> dict[str, Array]:
    """Transfer same-dtype NumPy tables in one device upload per dtype."""
    if b.device_kind(dev) == "cpu":
        return {name: b.from_numpy(arr, device=dev) for name, arr in arrays.items()}
    groups: dict[numpy.dtype, list[tuple[str, numpy.ndarray]]] = {}
    for name, arr in arrays.items():
        np_arr = numpy.asarray(arr, order="C")
        groups.setdefault(np_arr.dtype, []).append((name, np_arr))
    result: dict[str, Array] = {}
    for dt, items in groups.items():
        if len(items) == 1:
            name, arr = items[0]
            result[name] = b.from_numpy(arr, device=dev)
            continue
        total = sum(arr.size for _, arr in items)
        if total == 0:
            for name, arr in items:
                result[name] = b.from_numpy(arr, device=dev)
            continue
        buf = numpy.empty(total, dtype=dt)
        slices: list[tuple[str, int, int, tuple[int, ...]]] = []
        offset = 0
        for name, arr in items:
            end = offset + arr.size
            if arr.size:
                buf[offset:end] = arr.ravel()
            slices.append((name, offset, end, arr.shape))
            offset = end
        dev_buf = b.from_numpy(buf, device=dev)
        views = [dev_buf[start:end].reshape(shape) for _, start, end, shape in slices]
        if b.is_mutable:
            torch_mod = sys.modules.get("torch") if b.name == "torch" else None
            if torch_mod is not None and hasattr(torch_mod, "_foreach_copy_"):
                dsts = [
                    torch_mod.empty(shape, dtype=dev_buf.dtype, device=dev)
                    for _, _, _, shape in slices
                ]
                torch_mod._foreach_copy_(dsts, views)
            else:
                dsts = [b.clone(v) for v in views]
        else:
            dsts = views
        for (name, _, _, _), out in zip(slices, dsts):
            result[name] = out
    return result


class _HostArray:
    """Non-data cached descriptor materializing a host topology array on device."""

    def __set_name__(self, owner: type, name: str) -> None:
        self.name = name

    def __get__(self, obj: Any, objtype: type | None = None) -> Any:
        if obj is None:
            return self
        val = obj._backend().from_numpy(
            getattr(obj._ensure_host_data(), self.name), device=obj.device
        )
        obj.__dict__[self.name] = val
        return val


_ARRAY_FIELDS = (
    "n_atoms",
    "atom_is_real",
    "atom_is_hydrogen",
    "atom_downstream_of_conn",
    "atom_paths_from_conn",
    "n_torsions",
    "torsion_is_real",
    "torsion_uaids",
    "is_torsion_mc",
    "n_mc_torsions",
    "mc_torsion_is_real",
    "mc_torsions",
    "n_sc_torsions",
    "sc_torsion_is_real",
    "sc_torsions",
    "which_mcsc_torsions",
    "n_bonds",
    "bond_is_real",
    "bond_indices",
    "n_conn",
    "conn_is_real",
    "conn_atom",
    "down_conn_inds",
    "up_conn_inds",
    "polymeric_conn_inds",
    "default_jump_connection_atom_inds",
)
_META_FIELDS = (
    "chem_db",
    "active_block_types",
    "max_n_atoms",
    "max_n_torsions",
    "max_n_bonds",
    "max_n_conn",
)


@attrs.define(slots=False)
class PackedBlockTypes(PackedBlockTypesDeviceMixin):
    """Ordered palette of refined residue types and their device arrays."""

    _default_backend: ClassVar[str | None] = None

    chem_db: Any
    _restype_context: _ResidueContext | None = attrs.field(
        alias="restype_set", converter=_wrap_set, repr=False
    )
    active_block_types: Sequence[RefinedResidueType]
    _restype_index: _ResidueContext | None = attrs.field(
        alias="restype_index", converter=_wrap_index, repr=False
    )
    max_n_atoms: int
    n_atoms: Array
    atom_is_real: Array
    atom_is_hydrogen: Array
    atom_downstream_of_conn: Array
    atom_paths_from_conn: Array
    max_n_torsions: int
    n_torsions: Array
    torsion_is_real: Array
    torsion_uaids: Array
    is_torsion_mc: Array
    n_mc_torsions: Array
    mc_torsion_is_real: Array
    mc_torsions: Array
    n_sc_torsions: Array
    sc_torsion_is_real: Array
    sc_torsions: Array
    which_mcsc_torsions: Array
    max_n_bonds: int
    n_bonds: Array
    bond_is_real: Array
    bond_indices: Array
    max_n_conn: int
    n_conn: Array
    conn_is_real: Array
    conn_atom: Array
    down_conn_inds: Array
    up_conn_inds: Array
    polymeric_conn_inds: Array
    default_jump_connection_atom_inds: Array
    device: Device | None = attrs.field(default=None, kw_only=True)
    _host_data: Any = attrs.field(
        default=None, alias="_host_data", kw_only=True, repr=False
    )

    def __attrs_post_init__(self) -> None:
        self.active_block_types = tuple(self.active_block_types)
        self.device = self._backend().same_device(
            ("device", self.device), ("n_atoms", self.n_atoms)
        )

    def _backend(self) -> Backend:
        return get_runtime(
            backend_name_for_object(self.n_atoms) or self._default_backend
        )

    @classmethod
    def _class_backend(cls, hint: Any = None) -> Backend:
        return get_runtime(backend_name_for_object(hint) or cls._default_backend)

    n_types = property(lambda self: len(self.active_block_types))
    conn_atoms = property(lambda self: self.conn_atom)

    @property
    def restype_set(self) -> ResidueTypeSet:
        if self._restype_context is None:
            self._restype_context = _ResidueContext(
                ResidueTypeSet.from_database(self.chem_db)
            )
        return self._restype_context.value

    @cached_property
    def restype_index(self) -> _ResidueIndex:
        """Caller-supplied lookup or a pandas.Index built on first use."""
        if self._restype_index is not None:
            return self._restype_index.value
        import pandas

        return pandas.Index([rt.name for rt in self.active_block_types])

    def _ensure_host_data(self) -> PackedBlockTypesData:
        if self._host_data is None:
            self._host_data = PackedBlockTypesData.from_restypes(
                self.chem_db,
                self.active_block_types,
                min_n_conn=2 if self._backend().name == "jax" else 1,
            )
        return self._host_data

    @property
    def host_data(self) -> PackedBlockTypesData:
        """Lazily materialized NumPy host geometry and connectivity tables."""
        return self._ensure_host_data()

    atom_names = cached_property(lambda self: self._ensure_host_data().atom_names)
    atom_types = _HostArray()
    atom_elements = _HostArray()
    atom_is_backbone = _HostArray()
    ideal_coords = _HostArray()
    intrares_path_distance = _HostArray()

    @property
    def scoring_sources(self) -> tuple[Any, ...]:
        """Stable weak-identity sources for palette-scoped scoring annotations."""
        types = self.active_block_types
        if not isinstance(types, tuple):
            return tuple(types)
        ctx = getattr(self, "_scoring_context", None)
        if ctx is None or ctx.value is not types:
            ctx = self._scoring_context = _ResidueContext(types)
        return (ctx,)

    def to(self, device: Device) -> Self:
        """Move the packed arrays without rebuilding the palette or its index."""
        b = self._backend()
        dev = b.resolve_device(device)
        if dev == self.device:
            return self
        return attrs.evolve(
            self,
            device=dev,
            **{name: b.to_device(getattr(self, name), dev) for name in _ARRAY_FIELDS},
        )

    @classmethod
    def from_restype_list(
        cls,
        chem_db: Any,
        restype_set: ResidueTypeSet | None,
        active_block_types: Sequence[RefinedResidueType],
        *,
        device: Device | None = None,
    ) -> Self:
        """Pack residue types in the given order, independent of later list edits."""
        limit = MAX_N_CONN
        overfull = [
            f"{bt.name} ({len(bt.connections)})"
            for bt in active_block_types
            if len(bt.connections) > limit
        ]
        if overfull:
            raise ValueError(
                f"Residue types exceed the {limit} connections the scoring kernels hold per block: {', '.join(overfull)}"
            )
        if not active_block_types:
            raise ValueError("Cannot pack an empty residue-type palette")
        b = cls._class_backend(device)
        dev = b.resolve_device(device)
        is_jax = b.name == "jax"
        host = PackedBlockTypesData.from_restypes(
            chem_db, active_block_types, min_n_conn=2 if is_jax else 1
        )
        raw: dict[str, numpy.ndarray] = {}
        for name in _ARRAY_FIELDS:
            arr = getattr(host, name)
            if is_jax and name == "atom_is_hydrogen":
                arr = numpy.asarray(arr, dtype=bool)
            elif is_jax and name == "bond_indices":
                arr = numpy.where(host.bond_is_real[..., None], arr, 0)
            raw[name] = arr
        values = _upload_packed_arrays(b, raw, dev)
        return cls(
            chem_db=chem_db,
            restype_set=restype_set,
            active_block_types=host.active_block_types,
            restype_index=None,
            max_n_atoms=host.max_n_atoms,
            max_n_bonds=host.max_n_bonds,
            max_n_conn=host.max_n_conn,
            max_n_torsions=host.max_n_torsions,
            device=dev,
            _host_data=host,
            **values,
        )

    @classmethod
    def from_restypes(
        cls,
        chem_db: Any,
        active_types: Sequence[RefinedResidueType],
        *,
        device: Device | None = None,
    ) -> Self:
        return cls.from_restype_list(chem_db, None, tuple(active_types), device=device)

    @classmethod
    def default(
        cls, chem_db: Any | None = None, *, device: Device | None = None
    ) -> Self:
        """Build a palette from the supplied chemistry or the frontend's default."""
        from tmol_core.io.canonical_ordering import only_coordinates_a_metal

        if chem_db is None:
            chem_db = cls._class_backend(device).default_param_db().chemical
        # Contexts need the full set, including metal-only types outside the
        # default palette. Refine each residue once for both views, preserving
        # already-refined inputs verbatim.
        raw_residues = chem_db.residues
        if any(isinstance(r, RefinedResidueType) for r in raw_residues):
            refined = [
                r if isinstance(r, RefinedResidueType) else cached_refined_from_raw(r)
                for r in raw_residues
            ]
        else:
            refined = _cached_refined_from_raw_batch(raw_residues)
        restypes = ResidueTypeSet.from_restype_list(chem_db, refined)
        active = tuple(
            r for r in restypes.residue_types if not only_coordinates_a_metal(r)
        )
        return cls.from_restype_list(chem_db, restypes, active, device=device)

    @classmethod
    def _backend_and_device(
        cls, device: Device | None, array: Any
    ) -> tuple[Backend, Device]:
        b = cls._class_backend(
            device if device is not None else getattr(array, "device", None)
        )
        return b, b.same_device(("device", device), ("n_atoms", array))

    @classmethod
    def determine_real_atoms(
        cls, max_n_atoms: int, n_atoms: Array, *, device: Device | None = None
    ) -> Array:
        b, dev = cls._backend_and_device(device, n_atoms)
        return (
            b.arange(max_n_atoms, dtype=b.dtype("int32"), device=dev)[None, :]
            < n_atoms[:, None]
        )

    @classmethod
    def determine_h_atoms(
        cls,
        chem_db: Any,
        max_n_atoms: int,
        n_atoms: Array,
        active_block_types: Sequence[Any],
        *,
        device: Device | None = None,
    ) -> Array:
        b, dev = cls._backend_and_device(device, n_atoms)
        return b.from_numpy(
            PackedBlockTypesData.determine_h_atoms(
                chem_db, max_n_atoms, b.to_numpy(n_atoms), active_block_types
            ),
            device=dev,
            dtype=b.dtype("int32"),
        )

    @classmethod
    def _to_device(cls, value: Any, device: Device) -> Any:
        b = cls._class_backend(device)
        dev = b.resolve_device(device)
        return (
            tuple(b.from_numpy(a, device=dev) for a in value)
            if isinstance(value, tuple)
            else b.from_numpy(value, device=dev)
        )

    @classmethod
    def _to_numpy(cls, value: Any) -> numpy.ndarray:
        return backend_for_array(value).to_numpy(value)

    @cached_property
    def _name_to_ind(self):
        # Keep ordinary lookups independent of pandas. Explicit indexes and
        # ambiguous names need the original Index.get_indexer semantics.
        if self._restype_index is not None:
            return None
        index = {rt.name: i for i, rt in enumerate(self.active_block_types)}
        return index if len(index) == self.n_types else None

    def inds_for_restypes(self, res_types: Sequence[Any]) -> numpy.ndarray:
        """Look up each name in the packed index, returning -1 for absent types."""
        by_name = self._name_to_ind
        if by_name is None:
            return self.restype_index.get_indexer([rt.name for rt in res_types])
        return numpy.array(
            [by_name.get(rt.name, -1) for rt in res_types], dtype=numpy.int64
        )

    def cpu(self) -> Self:
        """Transfer palette arrays to CPU while preserving chemistry context."""
        b = self._backend()
        cpu_dev = b.resolve_device("cpu")

        def to_cpu(v):
            if b.is_array(v):
                return b.to_device(v, cpu_dev)
            return v.cpu() if hasattr(v, "cpu") else v

        new_inst = attrs.evolve(
            self,
            device=cpu_dev,
            **{
                f.alias: to_cpu(getattr(self, f.name))
                for f in attrs.fields(type(self))
                if f.name != "device"
            },
        )
        for k, v in self.__dict__.items():
            if k not in new_inst.__dict__ and not k.endswith("_host_cache"):
                setattr(new_inst, k, to_cpu(v))
        return new_inst


register_pytree_class(
    PackedBlockTypes,
    lambda p: (
        tuple(getattr(p, k) for k in _ARRAY_FIELDS),
        (
            type(p),
            p._restype_context,
            p._restype_index,
            *(getattr(p, k) for k in _META_FIELDS),
        ),
    ),
    lambda aux, leaves: aux[0](
        restype_set=aux[1],
        restype_index=aux[2],
        **dict(zip(_META_FIELDS, aux[3:])),
        **dict(zip(_ARRAY_FIELDS, leaves)),
    ),
)


def _store_host_cache(
    pbt: PackedBlockTypes,
    name: str,
    host: numpy.ndarray,
    source: Array,
    b: Backend,
) -> None:
    ver = b.array_version(source)
    if ver is None:
        return
    setattr(pbt, f"_{name}_host_cache", (host, source, ver))


def _cached_host_array(
    pbt: PackedBlockTypes, name: str, b: Backend
) -> numpy.ndarray | None:
    cached = getattr(pbt, f"_{name}_host_cache", None)
    if cached is None:
        return None
    host, source, ver = cached
    current = getattr(pbt, name, None)
    if current is not source:
        return None
    cur_ver = b.array_version(current)
    if cur_ver is None or cur_ver != ver:
        return None
    return host


def _annotate_once(
    pbt: PackedBlockTypes, name: str, build: Any, dtype_name: str
) -> None:
    if hasattr(pbt, name):
        return
    b = backend_for_array(pbt.n_atoms)
    dt = b.idx_dtype if dtype_name == "idx" else b.dtype(dtype_name)
    host = numpy.asarray(build(b))
    dev_arr = b.from_numpy(host, device=pbt.device, dtype=dt)
    setattr(pbt, name, dev_arr)
    _store_host_cache(pbt, name, host, dev_arr, b)


def _annotate_packed_block_types_w_dslf_conn_inds(pbt: PackedBlockTypes) -> None:
    _annotate_once(
        pbt,
        "canonical_dslf_conn_ind",
        lambda _b: numpy.array(
            [bt.connection_to_cidx.get("dslf", -1) for bt in pbt.active_block_types],
            dtype=numpy.int64,
        ),
        "idx",
    )


def _annotate_packed_block_types_w_kinematic_conns(pbt: PackedBlockTypes) -> None:
    _annotate_once(
        pbt,
        "kinematic_conn",
        lambda _b: PackedBlockTypesData.join_kinematic_connections(
            pbt.active_block_types, pbt.max_n_conn
        ),
        "bool",
    )


def _annotate_packed_block_types_w_conjugation_conns(pbt: PackedBlockTypes) -> None:
    if hasattr(pbt, "conjugation_conn"):
        return
    from tmol_core.pack.conjugated import conjugation_connections

    b = backend_for_array(pbt.n_atoms)
    if not hasattr(pbt, "kinematic_conn"):
        kin_host = numpy.asarray(
            PackedBlockTypesData.join_kinematic_connections(
                pbt.active_block_types, pbt.max_n_conn
            ),
            dtype=bool,
        )
        conj_host = numpy.asarray(
            conjugation_connections(pbt.active_block_types, kin_host),
            dtype=bool,
        )
        uploaded = _upload_packed_arrays(
            b,
            {"kinematic_conn": kin_host, "conjugation_conn": conj_host},
            pbt.device,
        )
        pbt.kinematic_conn = uploaded["kinematic_conn"]
        pbt.conjugation_conn = uploaded["conjugation_conn"]
        _store_host_cache(pbt, "kinematic_conn", kin_host, pbt.kinematic_conn, b)
        _store_host_cache(pbt, "conjugation_conn", conj_host, pbt.conjugation_conn, b)
        return

    kin_host = _cached_host_array(pbt, "kinematic_conn", b)
    if kin_host is None:
        kin_host = numpy.asarray(b.to_numpy(pbt.kinematic_conn), dtype=bool)
        _store_host_cache(pbt, "kinematic_conn", kin_host, pbt.kinematic_conn, b)
    _annotate_once(
        pbt,
        "conjugation_conn",
        lambda _b: conjugation_connections(pbt.active_block_types, kin_host),
        "bool",
    )
