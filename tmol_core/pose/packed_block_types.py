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
        return {k: b.from_numpy(a, device=dev) for k, a in arrays.items()}
    groups: dict[numpy.dtype, list[tuple[str, numpy.ndarray]]] = {}
    for k, a in arrays.items():
        c = numpy.asarray(a, order="C")
        groups.setdefault(c.dtype, []).append((k, c))
    result: dict[str, Array] = {}
    t = sys.modules.get("torch") if b.is_mutable and b.name == "torch" else None
    has_foreach = t is not None and hasattr(t, "_foreach_copy_")
    for dt, items in groups.items():
        if len(items) == 1 or not any(a.size for _, a in items):
            result.update((k, b.from_numpy(a, device=dev)) for k, a in items)
            continue
        buf = b.from_numpy(
            numpy.concatenate([a.ravel() for _, a in items], dtype=dt), device=dev
        )
        off = 0
        views = [buf[off : (off := off + a.size)].reshape(a.shape) for _, a in items]
        if has_foreach:
            dsts = [t.empty(a.shape, dtype=buf.dtype, device=dev) for _, a in items]
            t._foreach_copy_(dsts, views)
        else:
            dsts = [b.clone(v) for v in views] if b.is_mutable else views
        result.update(zip((k for k, _ in items), dsts))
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


_META_FIELDS = (
    "chem_db active_block_types max_n_atoms max_n_torsions max_n_bonds max_n_conn"
).split()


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
        return self._class_backend(self.n_atoms)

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
            min_c = 2 if self._backend().name == "jax" else 1
            self._host_data = PackedBlockTypesData.from_restypes(
                self.chem_db, self.active_block_types, min_n_conn=min_c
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
        if overfull := [
            f"{bt.name} ({len(bt.connections)})"
            for bt in active_block_types
            if len(bt.connections) > MAX_N_CONN
        ]:
            raise ValueError(
                f"Residue types exceed the {MAX_N_CONN} connections the scoring kernels hold per block: {', '.join(overfull)}"
            )
        if not active_block_types:
            raise ValueError("Cannot pack an empty residue-type palette")
        b = cls._class_backend(device)
        dev, is_jax = b.resolve_device(device), b.name == "jax"
        host = PackedBlockTypesData.from_restypes(
            chem_db, active_block_types, min_n_conn=2 if is_jax else 1
        )
        raw = {name: getattr(host, name) for name in _ARRAY_FIELDS}
        if is_jax:
            raw["atom_is_hydrogen"] = numpy.asarray(host.atom_is_hydrogen, dtype=bool)
            raw["bond_indices"] = numpy.where(
                host.bond_is_real[..., None], host.bond_indices, 0
            )
        return cls(
            chem_db=chem_db,
            restype_set=restype_set,
            restype_index=None,
            device=dev,
            _host_data=host,
            **{k: getattr(host, k) for k in _META_FIELDS[1:]},
            **_upload_packed_arrays(b, raw, dev),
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
        raw = chem_db.residues
        if any(isinstance(r, RefinedResidueType) for r in raw):
            refined = [
                r if isinstance(r, RefinedResidueType) else cached_refined_from_raw(r)
                for r in raw
            ]
        else:
            refined = _cached_refined_from_raw_batch(raw)
        rts = ResidueTypeSet.from_restype_list(chem_db, refined)
        active = tuple(r for r in rts.residue_types if not only_coordinates_a_metal(r))
        return cls.from_restype_list(chem_db, rts, active, device=device)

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
        idx = b.arange(max_n_atoms, dtype=b.dtype("int32"), device=dev)
        return idx[None, :] < n_atoms[:, None]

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
        host = PackedBlockTypesData.determine_h_atoms(
            chem_db, max_n_atoms, b.to_numpy(n_atoms), active_block_types
        )
        return b.from_numpy(host, device=dev, dtype=b.dtype("int32"))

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
        # Keep ordinary lookups independent of pandas; preserve explicit/duplicate Index semantics.
        if self._restype_index is not None:
            return None
        index = {rt.name: i for i, rt in enumerate(self.active_block_types)}
        return index if len(index) == self.n_types else None

    def inds_for_restypes(self, res_types: Sequence[Any]) -> numpy.ndarray:
        """Look up each name in the packed index, returning -1 for absent types."""
        if (by_name := self._name_to_ind) is None:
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

        fields = {
            f.alias: to_cpu(getattr(self, f.name))
            for f in attrs.fields(type(self))
            if f.name != "device"
        }
        new_inst = attrs.evolve(self, device=cpu_dev, **fields)
        for k, v in self.__dict__.items():
            if k not in new_inst.__dict__ and not k.endswith("_host_cache"):
                setattr(new_inst, k, to_cpu(v))
        return new_inst


# Public fields other than metadata and device are array leaves in constructor order.
_ARRAY_FIELDS = tuple(
    f.name
    for f in attrs.fields(PackedBlockTypes)
    if not f.name.startswith("_") and f.name != "device" and f.name not in _META_FIELDS
)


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
    if (ver := b.array_version(source)) is not None:
        setattr(pbt, f"_{name}_host_cache", (host, source, ver))


def _cached_host_array(
    pbt: PackedBlockTypes, name: str, b: Backend
) -> numpy.ndarray | None:
    cached = getattr(pbt, f"_{name}_host_cache", None)
    if cached is None or (cur := getattr(pbt, name, None)) is not cached[1]:
        return None
    cur_ver = b.array_version(cur)
    return cached[0] if cur_ver is not None and cur_ver == cached[2] else None


def _host_annotation(pbt, name, b, *, dtype=None):
    if (host := _cached_host_array(pbt, name, b)) is None:
        source = getattr(pbt, name)
        host = b.to_numpy(source)
        if dtype is not None:
            host = numpy.asarray(host, dtype=dtype)
        _store_host_cache(pbt, name, host, source, b)
    return host


def _annotate_once(
    pbt: PackedBlockTypes, name: str, build: Any, dtype_name: str
) -> None:
    if hasattr(pbt, name):
        return
    b = backend_for_array(pbt.n_atoms)
    dt = b.idx_dtype if dtype_name == "idx" else b.dtype(dtype_name)
    host = numpy.asarray(build())
    dev_arr = b.from_numpy(host, device=pbt.device, dtype=dt)
    setattr(pbt, name, dev_arr)
    _store_host_cache(pbt, name, host, dev_arr, b)


def _annotate_packed_block_types_w_dslf_conn_inds(pbt: PackedBlockTypes) -> None:
    _annotate_once(
        pbt,
        "canonical_dslf_conn_ind",
        lambda: numpy.array(
            [bt.connection_to_cidx.get("dslf", -1) for bt in pbt.active_block_types],
            dtype=numpy.int64,
        ),
        "idx",
    )


def _kinematic_host(pbt: PackedBlockTypes) -> numpy.ndarray:
    return numpy.asarray(
        PackedBlockTypesData.join_kinematic_connections(
            pbt.active_block_types, pbt.max_n_conn
        ),
        bool,
    )


def _annotate_packed_block_types_w_kinematic_conns(pbt: PackedBlockTypes) -> None:
    _annotate_once(pbt, "kinematic_conn", lambda: _kinematic_host(pbt), "bool")


def _annotate_packed_block_types_w_conjugation_conns(pbt: PackedBlockTypes) -> None:
    if hasattr(pbt, "conjugation_conn"):
        return
    from tmol_core.pack.conjugated import conjugation_connections

    b, has_kin = backend_for_array(pbt.n_atoms), hasattr(pbt, "kinematic_conn")
    kin = (
        _host_annotation(pbt, "kinematic_conn", b, dtype=bool)
        if has_kin
        else _kinematic_host(pbt)
    )
    arrays = {
        "conjugation_conn": numpy.asarray(
            conjugation_connections(pbt.active_block_types, kin), bool
        )
    }
    if not has_kin:
        arrays["kinematic_conn"] = kin
    for name, arr in _upload_packed_arrays(b, arrays, pbt.device).items():
        setattr(pbt, name, arr)
        _store_host_cache(pbt, name, arrays[name], arr, b)
