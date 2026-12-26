"""Complete validated hydrogen-bond family tables, without framework tensors.

Polynomial layout: xmin, xmax, min_val, max_val, then c10 through c0.
The canonical coefficients stay float64 through native table preparation.
"""

from dataclasses import dataclass
from functools import cached_property

import attr
import numpy

from tmol_core.chemical.bonds import native_bond_inputs
from . import parameter_columns
from .atom_types import (
    HYBRIDIZATION_NAMES,
    atom_type_lookup,
    atom_type_parameters,
    block_type_indices,
)

# Native tile order for hydrogen bonding and water generation.
HBOND_TILE_FIELDS = (
    "tile_n_donH",
    "tile_n_acc",
    "tile_donH_inds",
    "tile_acc_inds",
    "tile_donorH_type",
    "tile_acceptor_type",
    "tile_acceptor_hybridization",
)
LK_BALL_TILE_FIELDS = (
    "tile_n_donH",
    "tile_n_acc",
    "tile_donH_inds",
    "tile_donH_hvy_inds",
    "tile_which_donH_of_donH_hvy",
    "tile_acc_inds",
    "tile_acceptor_hybridization",
    "tile_acceptor_n_attached_H",
)


def hbond_tables(pbt, hb, bonds=None):
    """Bond topology and tile metadata shared by scoring and base generation."""
    hydrogen, *tiles = parameter_columns(hb, ("is_hydrogen", *HBOND_TILE_FIELDS))
    separation = pbt.bond_separation if bonds is None else bonds["bond_separation"]
    return (*native_bond_inputs(pbt, bonds), hydrogen, separation, *tiles)


def hbond_parameter_tables(params):
    """Native order after the per-residue tables, before the base indices."""
    return parameter_columns(
        params, ("pair_param_table", "pair_poly_table", "global_param_table")
    )


def hbond_base_inputs(tables):
    """Base generation skips bond separation and the two parameter type indices."""
    n_don, n_acc, donors, acceptors, _, _, hybridization = tables[8:]
    return *tables[:7], n_don, n_acc, donors, acceptors, hybridization


@dataclass
class HBondPairData:
    donor_names: tuple
    acceptor_names: tuple
    donor_weight: numpy.ndarray
    acceptor_weight: numpy.ndarray
    acceptor_hybridization: numpy.ndarray
    polynomials: dict


def hbond_pair_parameters(chemical_database, hbond_database):
    donors = {g.name: g for g in hbond_database.donor_type_params}
    donor_type_to_index = {name: i for i, name in enumerate(donors)}
    donor_type_index = tuple(donor_type_to_index)

    acceptors = {g.name: g for g in hbond_database.acceptor_type_params}
    acceptor_type_to_index = {name: i for i, name in enumerate(acceptors)}
    acceptor_type_index = tuple(acceptor_type_to_index)

    atom_type_hybridization = {
        a.name: a.acceptor_hybridization for a in chemical_database.atom_types
    }
    acceptor_type_hybridization = {
        g.acceptor_type: atom_type_hybridization[g.a]
        for g in hbond_database.acceptor_atom_types
    }

    # Preserve the historical last-definition-wins rules while ordering the
    # dense table once. Repeated advanced-index assignment is unnecessary.
    poly_values = {
        p.name: [p.xmin, p.xmax, p.min_val, p.max_val]
        + [getattr(p, f"c_{n}") for n in range(10, -1, -1)]
        for p in hbond_database.polynomial_parameters
    }
    kinds = ("AHdist", "cosBAH", "cosAHD")
    pairs = {}
    for row in hbond_database.pair_parameters:
        if row.donor_type not in donors or row.acceptor_type not in acceptors:
            raise ValueError(
                f"HBond pair references unknown family: "
                f"{row.donor_type}, {row.acceptor_type}"
            )
        for kind in kinds:
            name = getattr(row, kind)
            if name not in poly_values:
                raise ValueError(f"HBond pair references unknown polynomial {name!r}")
        pairs[row.donor_type, row.acceptor_type] = row
    rows = []
    for donor in donors:
        for acceptor in acceptors:
            row = pairs.get((donor, acceptor))
            if row is None:
                raise ValueError(f"Missing HBond pair parameters: {donor}, {acceptor}")
            rows.append(row)
    shape = (len(donors), len(acceptors))

    def weights(records, kind):
        with numpy.errstate(over="ignore"):
            values = numpy.array(
                [g.weight for g in records.values()], dtype=numpy.float32
            )
        invalid = ~numpy.isfinite(values)
        if invalid.any():
            names = [name for name, bad in zip(records, invalid) if bad]
            raise ValueError(f"HBond {kind} weights {names} are non-finite in float32")
        return values

    def pack_polynomial(kind):
        names = [getattr(row, kind) for row in rows]
        values = numpy.array(
            [poly_values[name] for name in names], dtype=numpy.float64
        ).reshape(shape + (15,))
        invalid = ~numpy.isfinite(values).all(axis=-1).ravel()
        if invalid.any():
            names = list(
                dict.fromkeys(name for name, bad in zip(names, invalid) if bad)
            )
            raise ValueError(f"HBond polynomials {names} contain non-finite parameters")
        return values

    hybrids = [acceptor_type_hybridization[name] for name in acceptors]
    if any(value not in HYBRIDIZATION_NAMES for value in hybrids):
        raise ValueError("HBond acceptor family has unknown hybridization")
    hybridization = numpy.asarray(
        [HYBRIDIZATION_NAMES.index(value) for value in hybrids], dtype=numpy.int32
    )
    return HBondPairData(
        donor_type_index,
        acceptor_type_index,
        numpy.broadcast_to(weights(donors, "donor")[:, None], shape),
        numpy.broadcast_to(weights(acceptors, "acceptor")[None, :], shape),
        numpy.broadcast_to(hybridization[None, :], shape),
        {kind: pack_polynomial(kind) for kind in kinds},
    )


def _donor_hydrogens(bonds, is_hydrogen, donor_types):
    # Refined residues already store both directions sorted by atom, then
    # neighbor. Walking H -> donor gives hydrogen order and each donor's
    # hydrogen ordinal without sorting or constructing a second bond index.
    is_h = is_hydrogen.tolist()
    types = donor_types.tolist()
    attached = [0] * len(is_h)
    hydrogens, heavy, ordinal = [], [], []
    for h, donor in bonds.tolist():
        if is_h[h] and types[donor] != -1:
            hydrogens.append(h)
            heavy.append(donor)
            ordinal.append(attached[donor])
            attached[donor] += 1
    return tuple(
        numpy.asarray(column, dtype=numpy.int32)
        for column in (hydrogens, heavy, ordinal, attached)
    )


@attr.s(auto_attribs=True, frozen=True, slots=True)
class HBondBlockTypeParams:
    donH_inds: numpy.ndarray
    don_hvy_inds: numpy.ndarray
    acc_inds: numpy.ndarray
    tile_n_donH: numpy.ndarray
    tile_n_don_hvy: numpy.ndarray
    tile_n_acc: numpy.ndarray
    tile_donH_inds: numpy.ndarray
    tile_donH_hvy_inds: numpy.ndarray
    tile_don_hvy_inds: numpy.ndarray
    tile_which_donH_of_donH_hvy: numpy.ndarray
    tile_acc_inds: numpy.ndarray
    tile_donorH_type: numpy.ndarray
    tile_acceptor_type: numpy.ndarray
    tile_acceptor_hybridization: numpy.ndarray
    tile_acceptor_n_attached_H: numpy.ndarray
    is_hydrogen: numpy.ndarray

    def __attrs_post_init__(self):
        vectors = {
            "donH_inds",
            "don_hvy_inds",
            "acc_inds",
            "tile_n_donH",
            "tile_n_don_hvy",
            "tile_n_acc",
            "is_hydrogen",
        }
        for field in attr.fields(type(self)):
            value = getattr(self, field.name)
            rank = 1 if field.name in vectors else 2
            if (
                not isinstance(value, numpy.ndarray)
                or value.dtype != numpy.int32
                or value.ndim != rank
            ):
                raise TypeError(f"{field.name} must be an int32 array of rank {rank}")


@dataclass(frozen=True)
class HBondChemicalData:
    atom_names: tuple
    hybridization: numpy.ndarray
    is_hydrogen: numpy.ndarray
    acceptor_types: numpy.ndarray
    donor_types: numpy.ndarray

    @cached_property
    def atom_name_lookup(self):
        return atom_type_lookup(self.atom_names)

    @classmethod
    def from_database(cls, chemical_database, hbond_database):
        names, flags = atom_type_parameters(chemical_database.atom_types)

        def families(rows, atom_field, family_field, parameters):
            indices = {
                name: i
                for i, name in enumerate(dict.fromkeys(row.name for row in parameters))
            }
            mapping = {
                getattr(row, atom_field): indices.get(getattr(row, family_field), -1)
                for row in rows
            }
            return numpy.asarray(
                [mapping.get(name, -1) for name in names], dtype=numpy.int64
            )

        return cls(
            names,
            flags["acceptor_hybridization"],
            flags["is_hydrogen"].astype(numpy.int32),
            families(
                hbond_database.acceptor_atom_types,
                "a",
                "acceptor_type",
                hbond_database.acceptor_type_params,
            ),
            families(
                hbond_database.donor_atom_types,
                "d",
                "donor_type",
                hbond_database.donor_type_params,
            ),
        )


def prepare_hbond_block(block_type, chemistry, tile_size=32):
    """Prepare residue atoms and attached hydrogens in canonical order."""
    atom_type_idx = block_type_indices(
        chemistry.atom_names, block_type, lookup=chemistry.atom_name_lookup
    )
    acc_type = chemistry.acceptor_types[atom_type_idx]
    don_type = chemistry.donor_types[atom_type_idx]
    is_hydrogen = chemistry.is_hydrogen[atom_type_idx]
    acceptors = numpy.flatnonzero(acc_type != -1).astype(numpy.int32)
    donors = numpy.flatnonzero(don_type != -1).astype(numpy.int32)
    hydrogens, heavy, ordinal, attached = _donor_hydrogens(
        block_type.bond_indices, is_hydrogen, don_type
    )

    n_tiles = (block_type.n_atoms + tile_size - 1) // tile_size
    tile_buf = numpy.empty((9, n_tiles, tile_size), dtype=numpy.int32)
    tile_buf.fill(-1)

    if n_tiles == 1:
        # Almost all standard residues fit in one tile (n_atoms <= 32).
        n_acc = numpy.array([acceptors.size], dtype=numpy.int32)
        if acceptors.size:
            k = acceptors.size
            tile_buf[0, 0, :k] = acceptors
            tile_buf[1, 0, :k] = acc_type[acceptors]
            tile_buf[2, 0, :k] = chemistry.hybridization[atom_type_idx[acceptors]]
            tile_buf[3, 0, :k] = attached[acceptors]
        acc, types, hybridization, n_attached = (
            tile_buf[0],
            tile_buf[1],
            tile_buf[2],
            tile_buf[3],
        )

        n_h = numpy.array([hydrogens.size], dtype=numpy.int32)
        if hydrogens.size:
            k = hydrogens.size
            tile_buf[4, 0, :k] = hydrogens
            tile_buf[5, 0, :k] = heavy
            tile_buf[6, 0, :k] = don_type[heavy]
            tile_buf[7, 0, :k] = ordinal
        h, h_donors, h_types, h_ordinals = (
            tile_buf[4],
            tile_buf[5],
            tile_buf[6],
            tile_buf[7],
        )

        n_don = numpy.array([donors.size], dtype=numpy.int32)
        if donors.size:
            tile_buf[8, 0, : donors.size] = donors
        don = tile_buf[8]
    else:
        tile_ends = numpy.arange(1, n_tiles + 1, dtype=numpy.int32) * tile_size

        def tile(atoms, slot_start, *columns):
            # Sorted atom lists make each tile a contiguous slice of every column.
            sizes = numpy.empty(n_tiles, dtype=numpy.int32)
            columns = (atoms % tile_size, *columns)
            fields = [tile_buf[slot_start + j] for j in range(len(columns))]
            start = 0
            for i, stop in enumerate(atoms.searchsorted(tile_ends)):
                sizes[i] = stop - start
                for field, column in zip(fields, columns):
                    field[i, : stop - start] = column[start:stop]
                start = stop
            return sizes, *fields

        n_acc, acc, types, hybridization, n_attached = tile(
            acceptors,
            0,
            acc_type[acceptors],
            chemistry.hybridization[atom_type_idx[acceptors]],
            attached[acceptors],
        )
        # A hydrogen may belong to a different tile from its donor. Keep its
        # heavy atom index relative to the residue for water generation.
        n_h, h, h_donors, h_types, h_ordinals = tile(
            hydrogens, 4, heavy, don_type[heavy], ordinal
        )
        n_don, don = tile(donors, 8)
    return HBondBlockTypeParams(
        donH_inds=hydrogens,
        don_hvy_inds=donors,
        acc_inds=acceptors,
        tile_n_donH=n_h,
        tile_n_don_hvy=n_don,
        tile_n_acc=n_acc,
        tile_donH_inds=h,
        tile_donH_hvy_inds=h_donors,
        tile_don_hvy_inds=don,
        tile_which_donH_of_donH_hvy=h_ordinals,
        tile_acc_inds=acc,
        tile_donorH_type=h_types,
        tile_acceptor_type=types,
        tile_acceptor_hybridization=hybridization,
        tile_acceptor_n_attached_H=n_attached,
        is_hydrogen=is_hydrogen,
    )


def _pack_tiles(blocks, arrays):
    """Copy the populated tile rows, preserving each field's padding."""
    for i, block in enumerate(blocks):
        for name, target in arrays.items():
            source = getattr(block, name)
            target[i, : source.shape[0]] = source
    return arrays


def pack_hbond_blocks(blocks, max_n_atoms=None, tile_size=32):
    """Pack all residue annotations; zero counts/flags and -1 index padding."""
    blocks = tuple(blocks)
    if max_n_atoms is None:
        max_n_atoms = max((b.is_hydrogen.size for b in blocks), default=0)
    max_n_tiles = (max_n_atoms + tile_size - 1) // tile_size
    counts = ("tile_n_donH", "tile_n_don_hvy", "tile_n_acc")
    indices = (
        "tile_donH_inds",
        "tile_donH_hvy_inds",
        "tile_don_hvy_inds",
        "tile_which_donH_of_donH_hvy",
        "tile_acc_inds",
        "tile_donorH_type",
        "tile_acceptor_type",
        "tile_acceptor_hybridization",
        "tile_acceptor_n_attached_H",
    )
    arrays = {
        name: numpy.zeros((len(blocks), max_n_tiles), dtype=numpy.int32)
        for name in counts
    }
    arrays.update(
        {
            name: numpy.full(
                (len(blocks), max_n_tiles, tile_size), -1, dtype=numpy.int32
            )
            for name in indices
        }
    )
    arrays["is_hydrogen"] = numpy.zeros((len(blocks), max_n_atoms), dtype=numpy.int32)
    return _pack_tiles(blocks, arrays)


def native_hbond_parameters(chemical_database, hbond_database):
    """Return canonical pair, polynomial and global native ABI tables.

    Polynomial rows contain c10..c0, one alignment zero, then range and bound;
    all coefficients retain float64 precision independently of coordinates.
    """
    pair = hbond_pair_parameters(chemical_database, hbond_database)
    distances = [
        p.xmax
        for p in hbond_database.polynomial_parameters
        if p.dimension == "hbgd_AHdist"
    ]
    if not distances and pair.donor_weight.size:
        raise ValueError("HBond pair table has no AHdist polynomial range")
    fields = (
        "hb_sp2_range_span",
        "hb_sp2_BAH180_rise",
        "hb_sp2_outer_width",
        "hb_sp3_softmax_fade",
        "threshold_distance",
    )
    globals = numpy.asarray(
        [
            [getattr(hbond_database.global_parameters, name) for name in fields]
            + [max(distances, default=0.0)]
        ],
        dtype=numpy.float32,
    )
    parameters = numpy.stack(
        (
            pair.acceptor_hybridization.astype(numpy.float32),
            pair.acceptor_weight,
            pair.donor_weight,
        ),
        axis=-1,
    )
    polynomials = numpy.concatenate(
        [
            numpy.concatenate(
                (
                    values[..., 4:],
                    numpy.zeros(values.shape[:-1] + (1,), dtype=numpy.float64),
                    values[..., :4],
                ),
                axis=-1,
            )
            for values in pair.polynomials.values()
        ],
        axis=-1,
    )
    return dict(
        global_param_table=globals,
        pair_param_table=parameters,
        pair_poly_table=polynomials,
    )


def prepare_hbond_palette(
    active_block_types, max_n_atoms, chemical_database, hbond_database, *, tile_size=32
):
    """Build per-block and packed H-bond metadata for an entire block-type palette."""
    chemistry = HBondChemicalData.from_database(chemical_database, hbond_database)
    blocks = [
        prepare_hbond_block(block, chemistry, tile_size) for block in active_block_types
    ]
    return blocks, pack_hbond_blocks(
        blocks, max_n_atoms=max_n_atoms, tile_size=tile_size
    )
