"""Mirror-image rotamer libraries for the D-amino acids.

A D residue's rotamer statistics are its L counterpart's read at negated
backbone and sidechain torsions. Mirroring the libraries -- rather than the
packed tensors the scoring kernels read -- means the existing packing code
builds offsets and indices for D libraries using the same layout as L ones.
Explicit reflection metadata lets sampling choose ordering cells in the source
grid and lets spline fitting choose the reflected chi-mean branch.

Under phi,psi,chi -> -phi,-psi,-chi:

* the probability, mean and deviation tables are read at the reflected
  backbone bin,
* chi means negate while deviations do not, and
* a rotamer well swaps with its mirror, which for a chi with n wells is
  n + 1 - well.

Rows keep their positions. Every lookup that matters is built from the well
labels, and the one positional lookup -- the block of rows belonging to a
semirotameric residue's rotamer -- indexes those rows in order, so relabeling
in place leaves both correct.
"""

from functools import lru_cache
from math import prod
from threading import RLock
import weakref

import attr
import numpy as np

# a d library is named for the l library it mirrors
D_PREFIX = "d"

# Pending deferred mirror builds keyed by object id, cleaned up on GC.
_PENDING_MIRRORS: dict[int, tuple[weakref.ref, list]] = {}
_PENDING_LOCK = RLock()


def _register_pending_mirrors(
    library,
    rot_required: set[str],
    semi_required: set[str],
    mirror_rotameric,
    mirror_semi,
) -> None:
    obj_id = id(library)

    def _cleanup(ref, key=obj_id):
        with _PENDING_LOCK:
            entry = _PENDING_MIRRORS.get(key)
            if entry is not None and entry[0] is ref:
                _PENDING_MIRRORS.pop(key, None)

    ref = weakref.ref(library, _cleanup)
    with _PENDING_LOCK:
        _PENDING_MIRRORS[obj_id] = (
            ref,
            [rot_required, semi_required, mirror_rotameric, mirror_semi],
        )


def _materialize_pending_field(library, field_name: str) -> None:
    obj_id = id(library)
    if obj_id not in _PENDING_MIRRORS:
        return
    with _PENDING_LOCK:
        entry = _PENDING_MIRRORS.get(obj_id)
        if entry is None or entry[0]() is not library:
            return
        spec = entry[1]
        idx = 0 if field_name == "rotameric_libraries" else 1
        req = spec[idx]
        if req:
            base = object.__getattribute__(library, field_name)
            mirror_fn = spec[idx + 2]
            object.__setattr__(
                library,
                field_name,
                (*base, *(mirror_fn(lib) for lib in base if lib.table_name in req)),
            )
            spec[idx] = None
        if not spec[0] and not spec[1]:
            _PENDING_MIRRORS.pop(obj_id, None)


class _LazyMirroredLibraryMixin:
    """Materialize deferred D-amino-acid mirror libraries on first access."""

    __slots__ = ()

    def __getattribute__(self, name: str):
        if name in ("rotameric_libraries", "semi_rotameric_libraries"):
            _materialize_pending_field(self, name)
        return object.__getattribute__(self, name)


def _d_table_name(table_name: str) -> str:
    return D_PREFIX + table_name


def _wells_per_chi(data) -> np.ndarray:
    """How many wells each chi is binned into.

    Taken from the alias table as well as the rotamer table: a library need not
    define every combination, and the aliases redirect the undefined ones, so
    they can name wells the rotamer table never shows. Proline is the case that
    matters -- its rotamer table uses two wells of chi1 and one each of chi2
    and chi3, while its aliases use three of each.
    """
    counts = data.rotamers.max(axis=0)
    alias = data.rotamer_alias
    if alias.size:
        n_chi = data.rotamers.shape[1]
        counts = np.maximum(
            counts,
            np.maximum(
                alias[:, :n_chi].max(axis=0),
                alias[:, n_chi:].max(axis=0),
            ),
        )
    return counts


def _mirror_wells(wells: np.ndarray, n_per_column: np.ndarray) -> np.ndarray:
    """Relabel rotamer wells with their mirror images."""
    if wells.size == 0:
        return wells.copy()
    return n_per_column[None, :] + 1 - wells


@lru_cache(maxsize=32)
def _flat_reflection(shape, offsets):
    """Map reflected grid coordinates to flat row-major indices."""
    indices = np.zeros((), dtype=np.intp)
    for size, offset in zip(shape, offsets):
        indices = indices[..., None] * size + (offset - np.arange(size)) % size
    return indices.ravel()


def _reflect(table: np.ndarray, dims, start, step, *, contiguous=False) -> np.ndarray:
    """Permute reflected points onto the grid from ``_reflected_grid_start``.

    Point k moves to (c - k) modulo the number of bins, where c is the nearest
    integer to -2*start/step. Changing the target origin to -start-c*step
    preserves the exact reflected coordinates even for nonaligned grids.
    """
    if not dims:
        return table.copy()
    axes = tuple(d % table.ndim for d in dims)
    first, stop = axes[0], axes[-1] + 1
    consecutive = axes == tuple(range(first, stop))
    shape = table.shape[first:stop]
    if (
        len(axes) > 1
        and consecutive
        and table.flags.c_contiguous
        and len(axes) == len(start) == len(step)
        and 0 < prod(shape) <= 65536
    ):
        offsets = tuple(round(-2.0 * float(s) / float(d)) for s, d in zip(start, step))
        indices = _flat_reflection(shape, offsets)
        flat = table.reshape((*table.shape[:first], indices.size, *table.shape[stop:]))
        if contiguous:  # Torch consumes a C-contiguous host array.
            return flat.take(indices, axis=first).reshape(table.shape)
        # NumPy's advanced indexing preserves the original result strides and owner.
        return flat[(slice(None),) * first + (indices.reshape(shape),)]
    perms = tuple(
        (round(-2 * float(s) / float(d)) - np.arange(table.shape[a])) % table.shape[a]
        for a, s, d in zip(axes, start, step)
    )
    if len(axes) == 1:
        return table.take(perms[0], axis=first)
    if consecutive:
        return table[(slice(None),) * first + np.ix_(*perms)]
    for axis, perm in zip(axes, perms):
        table = table.take(perm, axis=axis)
    return table


def _reflected_grid_start(start, step):
    """Choose the exact reflected origin nearest the original origin."""
    return -start - round(-2.0 * start / step) * step


def _backbone_dims(data):
    """(dims, starts, steps) of the backbone axes of the probability table."""
    n_bb = data.backbone_dihedral_start.shape[0]
    return (
        tuple(range(1, n_bb + 1)),
        [float(v) for v in data.backbone_dihedral_start],
        [float(v) for v in data.backbone_dihedral_step],
    )


def _mirror_record(source, **changes):
    """Preserve read-only library storage when reflection allocates new arrays."""
    for name, value in changes.items():
        original = getattr(source, name)
        if (
            isinstance(original, np.ndarray)
            and not original.flags.writeable
            and value is not None
        ):
            value.setflags(write=False)
    return attr.evolve(source, **changes)


def _mirror_rotameric_data(data, *, contiguous=False):
    dims, start, step = _backbone_dims(data)
    target_start = [_reflected_grid_start(s, d) for s, d in zip(start, step)]
    # The default aligned grids retain the same tensor and physical origin.
    target_start = (
        data.backbone_dihedral_start
        if target_start == start
        else np.asarray(target_start, dtype=data.backbone_dihedral_start.dtype)
    )
    was_mirrored = getattr(data, "backbone_is_mirrored", False)
    # the rotamer table and its aliases share one count per chi, or an alias
    #    will redirect onto a well tuple that no row carries
    counts = _wells_per_chi(data)
    alias = data.rotamer_alias
    n_chi = data.rotamers.shape[1]

    def reflect(table, axes=dims):
        return _reflect(table, axes, start, step, contiguous=contiguous)

    rotamer_means = reflect(data.rotamer_means)
    # NumPy unary minus produces owned storage with native byte order.
    out = rotamer_means if contiguous and rotamer_means.dtype.isnative else None
    rotamer_means = np.negative(rotamer_means, out=out)
    return _mirror_record(
        data,
        backbone_is_mirrored=not was_mirrored,
        backbone_dihedral_start=target_start,
        backbone_source_start=None if was_mirrored else data.backbone_dihedral_start,
        rotamers=_mirror_wells(data.rotamers, counts),
        rotamer_probabilities=reflect(data.rotamer_probabilities),
        rotamer_means=rotamer_means,
        rotamer_stdvs=reflect(data.rotamer_stdvs),
        # entries name rows, which keep their positions; only the backbone bin
        #    they are read from reflects
        prob_sorted_rot_inds=reflect(
            data.prob_sorted_rot_inds, tuple(d - 1 for d in dims)
        ),
        rotamer_alias=(
            np.concatenate(
                (
                    _mirror_wells(alias[:, :n_chi], counts),
                    _mirror_wells(alias[:, n_chi:], counts),
                ),
                axis=1,
            )
            if alias.size
            else alias.copy()
        ),
    )


def _mirror_rotameric_library(library, *, contiguous=False):
    return attr.evolve(
        library,
        table_name=_d_table_name(library.table_name),
        rotameric_data=_mirror_rotameric_data(
            library.rotameric_data, contiguous=contiguous
        ),
    )


def _mirror_semi_rotameric_library(library, *, contiguous=False):
    data = library.rotameric_data
    dims, start, step = _backbone_dims(data)
    # the non-rotameric chi is the trailing axis and negates with the rest
    nonrot = _reflect(
        library.nonrotameric_chi_probabilities,
        (*dims, library.nonrotameric_chi_probabilities.ndim - 1),
        [*start, library.non_rot_chi_start],
        [*step, library.non_rot_chi_step],
        contiguous=contiguous,
    )
    chi_rotamers = library.rotameric_chi_rotamers
    return _mirror_record(
        library,
        table_name=_d_table_name(library.table_name),
        rotameric_data=_mirror_rotameric_data(data, contiguous=contiguous),
        non_rot_chi_start=_reflected_grid_start(
            library.non_rot_chi_start, library.non_rot_chi_step
        ),
        rotameric_chi_rotamers=_mirror_wells(chi_rotamers, chi_rotamers.max(axis=0)),
        nonrotameric_chi_probabilities=nonrot,
        # a well spanning [left, right] spans [-right, -left] mirrored
        rotamer_boundaries=-np.flip(library.rotamer_boundaries, axis=1),
    )


def _with_mirrored_libraries(
    library,
    d_residue_names,
    *,
    mirror_rotameric=_mirror_rotameric_library,
    mirror_semi=_mirror_semi_rotameric_library,
):
    """Append only required mirrored libraries and their missing lookup rows.

    ``d_residue_names`` maps an L residue name to the name of the D residue
    type that mirrors it; a residue whose L form has no rotamer library keeps
    none, as glycine and alanine do. Existing target mappings are authoritative.
    A generated table name must be free: an explicit lookup can reuse an
    existing table without guessing its provenance from a name prefix.
    """
    if not d_residue_names:
        return library

    tables = {}
    for lib in (*library.rotameric_libraries, *library.semi_rotameric_libraries):
        if lib.table_name in tables:
            raise ValueError(f"Duplicate Dunbrack table name: {lib.table_name}")
        tables[lib.table_name] = lib
    existing = {}
    for row in library.dun_lookup:
        if row.residue_name in existing:
            raise ValueError(f"Duplicate Dunbrack residue mapping: {row.residue_name}")
        existing[row.residue_name] = row.dun_table_name

    lookup = list(library.dun_lookup)
    required = set()
    added = {}
    for mapping in library.dun_lookup:
        d_name = d_residue_names.get(mapping.residue_name)
        if d_name is None or d_name in existing:
            continue
        source = mapping.dun_table_name
        target = _d_table_name(source)
        if d_name in added:
            if added[d_name] != target:
                raise ValueError(
                    f"Conflicting mirrored libraries requested for {d_name}"
                )
            continue
        if source not in tables:
            raise ValueError(f"Missing source Dunbrack table: {source}")
        if target in tables:
            raise ValueError(
                f"Mirrored Dunbrack table name collision: {target}; "
                f"provide an explicit mapping for {d_name} to reuse a table"
            )
        required.add(source)
        added[d_name] = target
        lookup.append(attr.evolve(mapping, dun_table_name=target, residue_name=d_name))

    if not added:
        return library

    rot, semi = library.rotameric_libraries, library.semi_rotameric_libraries

    def needed(base):
        return (lib for lib in base if lib.table_name in required)

    if isinstance(library, _LazyMirroredLibraryMixin):
        result = attr.evolve(library, dun_lookup=tuple(lookup))
        _register_pending_mirrors(
            result,
            {lib.table_name for lib in needed(rot)},
            {lib.table_name for lib in needed(semi)},
            mirror_rotameric,
            mirror_semi,
        )
        return result

    return attr.evolve(
        library,
        dun_lookup=tuple(lookup),
        rotameric_libraries=(*rot, *(mirror_rotameric(lib) for lib in needed(rot))),
        semi_rotameric_libraries=(*semi, *(mirror_semi(lib) for lib in needed(semi))),
    )
