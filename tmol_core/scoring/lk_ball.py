"""LK-ball type, residue and padded topology preparation for native execution."""

from dataclasses import dataclass, fields
import numpy
from .ljlk import (
    LJ_HBOND_FIELDS,
    LJLK_TYPE_FLAGS,
    global_columns,
    lk_isotropic_coefficients,
    native_global_parameters,
)

LK_BALL_TYPE_FIELDS = (
    "lj_radius",
    "lk_dgfree",
    "lk_lambda",
    "lk_volume",
    *LJLK_TYPE_FLAGS,
)
LK_BALL_GLOBAL_FIELDS = (*LJ_HBOND_FIELDS, "lkb_water_dist", "max_dis")
WATER_TORSION_FIELDS = (
    "lkb_water_tors_sp2",
    "lkb_water_tors_sp3",
    "lkb_water_tors_ring",
)
WATER_GEN_GLOBAL_FIELDS = (
    "lkb_water_dist",
    "lkb_water_angle_sp2",
    "lkb_water_angle_sp3",
    "lkb_water_angle_ring",
)


def lk_ball_type_columns(p):
    """Native LK-ball fields for both the force field and the live grid."""
    return (
        p["lj_radius"],
        *lk_isotropic_coefficients(p["lk_dgfree"], p["lk_lambda"]),
        *(p[name] for name in LK_BALL_TYPE_FIELDS[3:]),
    )


def native_lk_ball_type_parameters(parameters):
    p = {
        name: numpy.asarray(parameters[name], dtype=numpy.float32)
        for name in LK_BALL_TYPE_FIELDS
    }
    with numpy.errstate(invalid="ignore", divide="ignore"):
        return numpy.stack(lk_ball_type_columns(p), axis=1)


def native_lk_ball_global_parameters(parameters):
    return native_global_parameters(global_columns(parameters, LK_BALL_GLOBAL_FIELDS))


def native_water_gen_global_parameters(parameters):
    """Water geometry fields; raw shared database angles are already radians."""
    return native_global_parameters(global_columns(parameters, WATER_GEN_GLOBAL_FIELDS))


@dataclass(frozen=True)
class LKBallBlockData:
    tile_n_polar_atoms: numpy.ndarray
    tile_n_occluder_atoms: numpy.ndarray
    tile_pol_occ_inds: numpy.ndarray
    tile_lk_ball_params: numpy.ndarray


LK_BALL_SCORING_FIELDS = tuple(f.name for f in fields(LKBallBlockData))


def prepare_lk_ball_block(
    block_type, hbbt_params, atom_type_indices, type_parameters, tile_size=32
):
    """Consume structural H-bond metadata; preserve polar-first tile ordering."""
    n_tiles = hbbt_params.tile_donH_inds.shape[0]

    polar = numpy.zeros(block_type.n_atoms, dtype=bool)
    polar[hbbt_params.don_hvy_inds] = True
    polar[hbbt_params.acc_inds] = True
    apolar = ~polar & (hbbt_params.is_hydrogen != 1)
    n_polar = numpy.empty(n_tiles, dtype=numpy.int32)
    n_occluders = numpy.empty(n_tiles, dtype=numpy.int32)
    indices = numpy.full((n_tiles, tile_size), -1, dtype=numpy.int32)
    params = numpy.zeros(
        (n_tiles, tile_size, len(LK_BALL_TYPE_FIELDS)), dtype=numpy.float32
    )

    for i in range(n_tiles):
        start = i * tile_size
        atoms = slice(start, start + tile_size)
        first = numpy.flatnonzero(polar[atoms])
        local = numpy.concatenate((first, numpy.flatnonzero(apolar[atoms])))
        n_polar[i] = first.size
        n_occluders[i] = local.size
        # The kernel reads tile-local indices, but types are residue-relative.
        indices[i, : local.size] = local
        params[i, : local.size] = type_parameters[atom_type_indices[start + local]]
    return LKBallBlockData(n_polar, n_occluders, indices, params)


def pack_lk_ball_blocks(blocks, n_tiles=None, tile_size=32):
    """Pad counts and parameters with zeros and tile-local indices with -1."""
    blocks = tuple(blocks)
    if n_tiles is None:
        n_tiles = max((b.tile_n_polar_atoms.size for b in blocks), default=0)
    shape = (len(blocks), n_tiles)
    arrays = dict(
        tile_n_polar_atoms=numpy.zeros(shape, dtype=numpy.int32),
        tile_n_occluder_atoms=numpy.zeros(shape, dtype=numpy.int32),
        tile_pol_occ_inds=numpy.full((*shape, tile_size), -1, dtype=numpy.int32),
        tile_lk_ball_params=numpy.zeros(
            (*shape, tile_size, len(LK_BALL_TYPE_FIELDS)), dtype=numpy.float32
        ),
    )
    for i, block in enumerate(blocks):
        for name, target in arrays.items():
            source = getattr(block, name)
            target[i, : source.shape[0]] = source
    return arrays


def prepare_lk_ball_palette(
    active_block_types,
    hbond_blocks,
    atom_type_indices,
    chemical_database,
    ljlk_database,
    *,
    tile_size=32,
    ordered_like=None,
    validate_atom_types=None,
):
    """Validate and pack LK-ball parameters for every block type in a palette."""
    from .atom_types import atom_type_parameters
    from .ljlk import ljlk_type_parameters

    names, flags = atom_type_parameters(
        chemical_database.atom_types, ordered_like=ordered_like
    )
    if validate_atom_types is not None:
        validate_atom_types(names)
    lj = ljlk_type_parameters(names, ljlk_database)
    for block in active_block_types:
        lj.validate_block_type(block)
    native_types = native_lk_ball_type_parameters(lj.fields(flags))
    indices = numpy.asarray(atom_type_indices)
    return names, pack_lk_ball_blocks(
        [
            prepare_lk_ball_block(
                block, hb, indices[i, : block.n_atoms], native_types, tile_size
            )
            for i, (block, hb) in enumerate(
                zip(active_block_types, hbond_blocks, strict=True)
            )
        ],
        tile_size=tile_size,
    )
