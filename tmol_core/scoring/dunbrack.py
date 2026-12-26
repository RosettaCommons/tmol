"""Shared Dunbrack scoring and sampling table preparation.

Inputs are structural records containing NumPy arrays. The fitting callback
accepts a sequence of rank-2 or rank-3 float32 tables and returns coefficients
from the canonical native periodic spline prefilter. Framework adapters own
only storage conversion and the native binding.
"""

import itertools
from types import SimpleNamespace
import attr
import numpy

from tmol_core.array import check_int32, exclusive_cumsum

DUNBRACK_SAMPLING_TABLE_ARGUMENTS = (
    "rotameric_prob_tables",
    "rotprob_table_sizes",
    "rotprob_table_strides",
    "rotameric_mean_tables",
    "rotameric_sdev_tables",
    "rotmean_table_sizes",
    "rotmean_table_strides",
    "rotameric_meansdev_tableset_offsets",
    "rotameric_bb_start",
    "rotameric_bb_step",
    "rotameric_bb_periodicity",
    "rotameric_bb_source_start",
    "rotameric_bb_is_mirrored",
    "semirotameric_tables",
    "semirot_table_sizes",
    "semirot_table_strides",
    "semirot_start",
    "semirot_step",
    "semirot_periodicity",
    "rotameric_rotind2tableind",
    "semirotameric_rotind2tableind",
    "all_chi_rotind2tableind",
    "all_chi_rotind2tableind_offsets",
    "n_rotamers_for_tableset",
    "n_rotamers_for_tableset_offsets",
    "sorted_rotamer_2_rotamer",
    "nchi_for_table_set",
    "rotwells",
)


@attr.s(auto_attribs=True, frozen=True, slots=True)
class DunbrackTableData:
    scoring_db: dict
    scoring_db_aux: dict
    sampling_db: dict
    all_table_indices: dict
    rotameric_table_indices: dict
    semirotameric_table_indices: dict

    @property
    def block_parameters(self):
        """Small host metadata needed after the spline tables move to a device."""
        return (
            (
                self.all_table_indices,
                self.rotameric_table_indices,
                self.semirotameric_table_indices,
            ),
            self.scoring_db_aux,
        )

    def freeze_arrays(self):
        for tables in (self.scoring_db, self.scoring_db_aux, self.sampling_db):
            if tables is not None:
                for value in tables.values():
                    if isinstance(value, numpy.ndarray):
                        value.setflags(write=False)
        return self


def _concatenate_padded(arrays):
    shape = [max(a.shape[i] for a in arrays) for i in range(arrays[0].ndim)]
    shape[0] = sum(a.shape[0] for a in arrays)
    result = numpy.zeros(shape, dtype=arrays[0].dtype)
    offset = 0
    for array in arrays:
        result[
            (
                slice(offset, offset + array.shape[0]),
                *(slice(0, s) for s in array.shape[1:]),
            )
        ] = array
        offset += array.shape[0]
    return result


def _negative_log_probabilities(probabilities):
    """Round the log once to the table dtype before fitting spline coefficients.

    Float32 vector log implementations can differ by an ulp. Amplification by
    the spline prefilter makes that difference visible even in double scoring.
    Evaluate in double, then retain the library's original storage precision.
    """
    # Only the logarithm needs a floor. The sampler must see the original zeros.
    safe = probabilities.astype(numpy.float64)
    safe[safe == 0] = 1e-6
    return -numpy.log(safe, out=safe).astype(probabilities.dtype)


def dunbrack_sampling_tables(scoring, aux, extra):
    """Combine shared scoring arrays with the sampling-only tables in native order."""
    fields = dict(
        scoring,
        **extra,
        rotameric_meansdev_tableset_offsets=aux["rotameric_meansdev_tableset_offsets"],
        n_rotamers_for_tableset_offsets=aux["rotameric_prob_tableset_offsets"],
        nchi_for_table_set=aux["nchi_for_table_set"],
    )
    return {name: fields[name] for name in DUNBRACK_SAMPLING_TABLE_ARGUMENTS}


def _select_libraries(database, table_indices):
    # Check the whole source before filtering, including aliases outside the pose.
    prepare_dunbrack_lookup(database)
    libs = _libraries(database)
    if any(i < 0 or i >= len(libs) for i in table_indices):
        raise ValueError("Dunbrack library selection is out of range")
    names = {libs[i].table_name for i in table_indices}
    return SimpleNamespace(
        rotameric_libraries=tuple(
            x for x in database.rotameric_libraries if x.table_name in names
        ),
        semi_rotameric_libraries=tuple(
            x for x in database.semi_rotameric_libraries if x.table_name in names
        ),
        dun_lookup=tuple(r for r in database.dun_lookup if r.dun_table_name in names),
    )


def prepare_dunbrack_tables(
    database, fit_coefficients, *, include_sampling=True, table_indices=None
):
    """Prepare scoring, optional sampling, topology and validated lookup tables."""
    if table_indices is not None:
        database = _select_libraries(database, table_indices)
    return _DunbrackBuilder(fit_coefficients).prepare(
        database, include_sampling=include_sampling
    )


def prepare_dunbrack_sampling_extra(database, fit_coefficients):
    """Prepare only the sampling-specific tables omitted when include_sampling=False."""
    return _DunbrackBuilder(fit_coefficients).prepare_sampling_extra(database)


def prepare_dunbrack_lookup(database):
    """Validate residue lookups without fitting or reading library payloads.

    Accept the same source library as :func:`prepare_dunbrack_tables`. Return
    all-library, rotameric and semirotameric indices in the original library
    order, including custom aliases and mirrored libraries.
    """
    return _create_table_indices(
        [lib.table_name for lib in _libraries(database)],
        database.dun_lookup,
        len(database.rotameric_libraries),
    )


def _libraries(database):
    return list(
        itertools.chain(database.rotameric_libraries, database.semi_rotameric_libraries)
    )


def _library_nchi(libraries):
    return numpy.asarray(
        [lib.rotameric_data.rotamers.shape[1] for lib in libraries],
        dtype=numpy.int32,
    )


def _library_rotamer_counts(libraries):
    return numpy.asarray(
        [lib.rotameric_data.rotamer_probabilities.shape[0] for lib in libraries],
        dtype=numpy.int32,
    )


def _create_table_indices(all_table_names, dun_lookup, n_rotameric):
    """Validate declared references once, then derive family-local indices."""
    indices = {name: i for i, name in enumerate(all_table_names)}
    if len(indices) != len(all_table_names):
        raise ValueError("Dunbrack table names must be unique across families")
    names = [row.residue_name for row in dun_lookup]
    if len(set(names)) != len(names):
        raise ValueError("Dunbrack residue lookup names must be unique")
    missing = {
        row.residue_name: row.dun_table_name
        for row in dun_lookup
        if row.dun_table_name not in indices
    }
    if missing:
        raise ValueError(f"Dunbrack lookup references missing tables: {missing}")
    all_tables = {row.residue_name: indices[row.dun_table_name] for row in dun_lookup}
    return (
        all_tables,
        {name: i if i < n_rotameric else -1 for name, i in all_tables.items()},
        {
            name: i - n_rotameric if i >= n_rotameric else -1
            for name, i in all_tables.items()
        },
    )


class _DunbrackBuilder:
    def __init__(self, fit_coefficients):
        self.fit_coefficients = fit_coefficients

    def _pack_coefficients(self, tables, ndim=2):
        if not tables:
            metadata = numpy.empty((0, ndim), dtype=numpy.int64)
            return (
                numpy.empty((0,) * (ndim + 1), dtype=numpy.float32),
                metadata,
                metadata,
            )
        coefficients = self.fit_coefficients(tables)
        shape = [max(a.shape[i] for a in coefficients) for i in range(ndim)]
        result = numpy.zeros((len(coefficients), *shape), dtype=coefficients[0].dtype)
        for i, array in enumerate(coefficients):
            result[(i, *(slice(0, s) for s in array.shape))] = array
        sizes = numpy.asarray([a.shape for a in coefficients], dtype=numpy.int64)
        strides = numpy.tile(
            numpy.asarray(result.strides[1:]) // result.itemsize, (len(coefficients), 1)
        )
        return result, sizes, strides

    def prepare(self, dun_database, *, include_sampling=True):
        all_rotlibs = _libraries(dun_database)
        (
            all_table_indices,
            rotameric_table_indices,
            semirotameric_table_indices,
        ) = prepare_dunbrack_lookup(dun_database)
        nchi_for_table_set = _library_nchi(all_rotlibs)

        prob_table_nrots = _library_rotamer_counts(all_rotlibs)
        prob_table_offsets = exclusive_cumsum(prob_table_nrots)
        nlp_coeffs, pc_sizes, pc_strides = self._pack_coefficients(
            [
                table
                for lib in all_rotlibs
                for table in _negative_log_probabilities(
                    lib.rotameric_data.rotamer_probabilities
                )
            ]
        )

        rotameric_mean_offsets = exclusive_cumsum(
            numpy.asarray(
                [
                    r.rotameric_data.rotamer_means.shape[0]
                    * r.rotameric_data.rotamer_means.shape[3]
                    for r in all_rotlibs
                ],
                dtype=numpy.int32,
            )
        )
        mean_coeffs, mc_sizes, mc_strides = self._calculate_rot_mean_coeffs(all_rotlibs)
        sdev_coeffs, _, _ = self._pack_chi_tables(all_rotlibs, "rotamer_stdvs")
        rot_bb_start, rot_bb_step, rot_bb_per = self._create_rot_periodicities(
            all_rotlibs
        )
        rot_ri2ti, semirot_ri2ti, allchi_ri2ti = self._create_rotind2tableinds(
            dun_database
        )
        rotameric_chi_ri2ti_offsets = exclusive_cumsum(
            numpy.asarray(
                [
                    3 ** r.rotameric_data.rotamers.shape[1]
                    for r in dun_database.rotameric_libraries
                ]
                + [
                    3 ** r.rotameric_chi_rotamers.shape[1]
                    for r in dun_database.semi_rotameric_libraries
                ],
                dtype=numpy.int32,
            )
        )
        sr_coeffs, sr_sizes, sr_strides = self._pack_coefficients(
            [
                table
                for lib in dun_database.semi_rotameric_libraries
                for table in _negative_log_probabilities(
                    lib.nonrotameric_chi_probabilities
                )
            ],
            ndim=3,
        )
        sr_start, sr_step, sr_periodicity = self._create_semirot_periodicity(
            dun_database,
            rot_bb_start[len(dun_database.rotameric_libraries) :],
            rot_bb_step[len(dun_database.rotameric_libraries) :],
        )
        sr_tableset_offsets = exclusive_cumsum(
            numpy.asarray(
                [
                    r.nonrotameric_chi_probabilities.shape[0]
                    for r in dun_database.semi_rotameric_libraries
                ],
                dtype=numpy.int32,
            )
        )

        scoring_db = dict(
            rotameric_neglnprob_tables=nlp_coeffs,
            rotprob_table_sizes=pc_sizes,
            rotprob_table_strides=pc_strides,
            rotameric_mean_tables=mean_coeffs,
            rotameric_sdev_tables=sdev_coeffs,
            rotmean_table_sizes=mc_sizes,
            rotmean_table_strides=mc_strides,
            rotameric_bb_start=rot_bb_start,
            rotameric_bb_step=rot_bb_step,
            rotameric_bb_periodicity=rot_bb_per,
            rotameric_rotind2tableind=rot_ri2ti,
            semirotameric_rotind2tableind=semirot_ri2ti,
            semirotameric_tables=sr_coeffs,
            semirot_table_sizes=sr_sizes,
            semirot_table_strides=sr_strides,
            semirot_start=sr_start,
            semirot_step=sr_step,
            semirot_periodicity=sr_periodicity,
        )
        scoring_db_aux = dict(
            rotameric_prob_tableset_offsets=prob_table_offsets,
            rotameric_meansdev_tableset_offsets=rotameric_mean_offsets,
            nchi_for_table_set=nchi_for_table_set,
            rotameric_chi_ri2ti_offsets=rotameric_chi_ri2ti_offsets,
            semirotameric_tableset_offsets=sr_tableset_offsets,
        )

        sampling_db = None
        if include_sampling:
            extra = self._sampling_extra(
                dun_database,
                all_rotlibs,
                prob_table_nrots,
                rot_bb_start,
                allchi_ri2ti,
            )
            sampling_db = dunbrack_sampling_tables(scoring_db, scoring_db_aux, extra)

        return DunbrackTableData(
            scoring_db=scoring_db,
            scoring_db_aux=scoring_db_aux,
            sampling_db=sampling_db,
            all_table_indices=all_table_indices,
            rotameric_table_indices=rotameric_table_indices,
            semirotameric_table_indices=semirotameric_table_indices,
        )

    def prepare_sampling_extra(self, dun_database):
        all_rotlibs = _libraries(dun_database)
        rot_bb_start, _, _ = self._create_rot_periodicities(all_rotlibs)
        _, _, allchi_ri2ti = self._create_rotind2tableinds(dun_database)
        return self._sampling_extra(
            dun_database,
            all_rotlibs,
            _library_rotamer_counts(all_rotlibs),
            rot_bb_start,
            allchi_ri2ti,
        )

    def _sampling_extra(
        self,
        dun_database,
        all_rotlibs,
        prob_table_nrots,
        rot_bb_start,
        allchi_ri2ti,
    ):
        probabilities = [
            table
            for lib in all_rotlibs
            for table in lib.rotameric_data.rotamer_probabilities
        ]
        p_coeffs, _, _ = self._pack_coefficients(probabilities)
        return dict(
            rotameric_prob_tables=p_coeffs,
            n_rotamers_for_tableset=prob_table_nrots.astype(numpy.int64),
            sorted_rotamer_2_rotamer=self.create_sorted_rot_2_rot(all_rotlibs),
            rotameric_bb_source_start=self._create_rot_source_starts(
                all_rotlibs, rot_bb_start
            ),
            rotameric_bb_is_mirrored=numpy.asarray(
                [
                    getattr(lib.rotameric_data, "backbone_is_mirrored", False)
                    for lib in all_rotlibs
                ],
                dtype=numpy.bool_,
            ),
            all_chi_rotind2tableind=allchi_ri2ti,
            all_chi_rotind2tableind_offsets=exclusive_cumsum(
                numpy.asarray(
                    [
                        3 ** r.rotameric_data.rotamers.shape[1]
                        for r in dun_database.rotameric_libraries
                    ]
                    + [
                        r.rotameric_data.rotamers.shape[0]
                        for r in dun_database.semi_rotameric_libraries
                    ],
                    dtype=numpy.int32,
                )
            ),
            rotwells=self.create_rotamer_well_table(all_rotlibs),
        )

    def _pack_chi_tables(self, all_rotlibs, attr_name, *, wrap_means=False):
        tables = []
        deg2rad = numpy.pi / 180
        for rotlib in all_rotlibs:
            data = rotlib.rotameric_data
            # Transpose (n_rot, h, w, n_chi) -> (n_rot, n_chi, h, w) with copy=True
            # so n_chi == 1 libraries (already C-contiguous) are never mutated in place.
            arr = numpy.array(
                getattr(data, attr_name).transpose(0, 3, 1, 2), order="C", copy=True
            )
            if wrap_means:
                if getattr(data, "backbone_is_mirrored", False):
                    arr[arr > 120] -= 360
                else:
                    arr[arr < -120] += 360
            arr *= deg2rad
            tables.extend(arr.reshape(-1, arr.shape[2], arr.shape[3]))
        return self._pack_coefficients(tables)

    def _calculate_rot_mean_coeffs(self, all_rotlibs):
        return self._pack_chi_tables(all_rotlibs, "rotamer_means", wrap_means=True)

    def _create_rot_periodicities(self, all_rotlibs):
        if not all_rotlibs:
            empty = numpy.empty((0, 2), dtype=numpy.float32)
            return empty, empty, empty
        deg2rad = numpy.pi / 180
        start = (
            numpy.asarray(
                [list(r.rotameric_data.backbone_dihedral_start) for r in all_rotlibs],
                dtype=numpy.float32,
            )
            * deg2rad
        )
        step = (
            numpy.asarray(
                [list(r.rotameric_data.backbone_dihedral_step) for r in all_rotlibs],
                dtype=numpy.float32,
            )
            * deg2rad
        )
        return start, step, numpy.full_like(step, 2 * numpy.pi)

    def _create_rot_source_starts(self, all_rotlibs, target_starts):
        data = [lib.rotameric_data for lib in all_rotlibs]
        sources = [getattr(d, "backbone_source_start", None) for d in data]
        if all(
            s is None or s is d.backbone_dihedral_start for s, d in zip(sources, data)
        ):
            return target_starts
        return numpy.asarray(
            [
                list(d.backbone_dihedral_start if s is None else s)
                for s, d in zip(sources, data)
            ],
            dtype=numpy.float32,
        ) * (numpy.pi / 180)

    @staticmethod
    def _rotamer_well_indices(rotamers):
        n_chi = rotamers.shape[1]
        prods = numpy.power(3, numpy.arange(n_chi - 1, -1, -1, dtype=numpy.int32))
        rotinds = numpy.sum((rotamers - 1) * prods, 1)
        ri2ti = numpy.full(3**n_chi, -1, dtype=numpy.int32)
        ri2ti[rotinds] = numpy.arange(rotamers.shape[0], dtype=numpy.int32)
        return prods, rotinds, ri2ti

    def _create_rotind2tableinds(self, dun_database):
        """Build rotameric, semi-rotameric, and all-chi rotind2tableind maps."""
        rotameric_ri2ti = []
        semirotameric_ri2ti = []
        all_chi_ri2ti = []
        for rotlib in dun_database.rotameric_libraries:
            rotamers = rotlib.rotameric_data.rotamers
            prods, _, ri2ti = self._rotamer_well_indices(rotamers)
            alias = rotlib.rotameric_data.rotamer_alias
            if alias.ndim == 2 and alias.shape[0] > 0:
                n_chi = rotamers.shape[1]
                orig_inds = numpy.sum((alias[:, :n_chi] - 1) * prods, 1)
                alt_inds = numpy.sum((alias[:, n_chi:] - 1) * prods, 1)
                ri2ti[orig_inds.astype(numpy.int64)] = ri2ti[
                    alt_inds.astype(numpy.int64)
                ]

            # Wells absent from the library take Rosetta's representative: the
            # first defined well differing in one chi, scanning from the last
            # chi inward, bins in order; else the most common rotamer.
            # Mirror the tie-break as well as the wells for D-amino acids.
            bins = (
                range(2, -1, -1)
                if rotlib.rotameric_data.backbone_is_mirrored
                else range(3)
            )
            defined = ri2ti.tolist()
            strides = prods.tolist()[::-1]
            most_common = None
            for well, table in enumerate(defined):
                if table >= 0:
                    continue
                for stride in strides:
                    bin_ = (well // stride) % 3
                    alts = (well + (b - bin_) * stride for b in bins if b != bin_)
                    alt = next((a for a in alts if defined[a] >= 0), None)
                    if alt is not None:
                        ri2ti[well] = defined[alt]
                        break
                else:
                    if most_common is None:
                        probs = rotlib.rotameric_data.rotamer_probabilities
                        most_common = int(
                            probs.reshape(probs.shape[0], -1).mean(1).argmax()
                        )
                    ri2ti[well] = most_common

            vals = ri2ti.tolist()
            rotameric_ri2ti.extend(vals)
            semirotameric_ri2ti.extend([0] * len(vals))
            all_chi_ri2ti.extend(vals)

        for rotlib in dun_database.semi_rotameric_libraries:
            rotameric_rotamers = rotlib.rotameric_data.rotamers
            semirot_rotamers = rotlib.rotameric_chi_rotamers
            _, rotinds, sr_ri2ti = self._rotamer_well_indices(semirot_rotamers)
            semirotameric_ri2ti.extend(sr_ri2ti.tolist())

            # Rotameric data stores all combinations of rotameric-chi rotamers +
            # binned-non-rotameric-chi in sorted order.
            n_wells = 3 ** semirot_rotamers.shape[1]
            r_ri2ti = numpy.full(n_wells, -1, dtype=numpy.int32)
            n_nonrot = rotameric_rotamers.shape[0] / n_wells
            r_ri2ti[rotinds] = (
                n_nonrot * numpy.arange(semirot_rotamers.shape[0])
            ).astype(numpy.int32)
            rotameric_ri2ti.extend(r_ri2ti.tolist())
            all_chi_ri2ti.extend(range(rotameric_rotamers.shape[0]))

        return (
            numpy.asarray(rotameric_ri2ti, dtype=numpy.int32),
            numpy.asarray(semirotameric_ri2ti, dtype=numpy.int32),
            numpy.asarray(all_chi_ri2ti, dtype=numpy.int32),
        )

    def _create_semirot_periodicity(self, dun_database, backbone_start, backbone_step):
        libs = dun_database.semi_rotameric_libraries
        deg2rad = numpy.pi / 180

        def _pack3(bb_prefix, attr_name):
            out = numpy.zeros((len(libs), 3), dtype=numpy.float32)
            out[:, :2] = bb_prefix
            out[:, 2] = (
                numpy.asarray(
                    [getattr(x, attr_name) for x in libs], dtype=numpy.float32
                )
                * deg2rad
            )
            return out

        return (
            _pack3(backbone_start, "non_rot_chi_start"),
            _pack3(backbone_step, "non_rot_chi_step"),
            _pack3(2 * numpy.pi, "non_rot_chi_period"),
        )

    def create_sorted_rot_2_rot(self, all_rotlibs):
        if not all_rotlibs:
            return numpy.empty((0, 0, 0), dtype=numpy.int64)
        sorted_2_rotinds = _concatenate_padded(
            [
                rot.rotameric_data.prob_sorted_rot_inds.transpose(2, 0, 1)
                for rot in all_rotlibs
            ]
        )

        return sorted_2_rotinds.transpose(1, 2, 0).astype(numpy.int64, copy=False)

    def create_rotamer_well_table(self, all_rotlibs):
        if not all_rotlibs:
            return numpy.empty((0, 0), dtype=numpy.int32)
        rotwells = _concatenate_padded(
            [rot.rotameric_data.rotamers for rot in all_rotlibs]
        )
        return check_int32(rotwells, "rotamer wells exceed int32")
