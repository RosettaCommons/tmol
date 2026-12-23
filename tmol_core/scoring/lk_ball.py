"""LK-ball type, residue and padded topology preparation for native execution."""

from dataclasses import dataclass, fields
from typing import Generic, TypeVar
import numpy
from tmol_core.chemical.bonds import native_bond_inputs
from . import parameter_columns
from .hbond import LK_BALL_TILE_FIELDS, _pack_tiles
from .ljlk import (
    LJ_HBOND_FIELDS,
    LJLK_TYPE_FLAGS,
    lk_isotropic_coefficients,
    native_global_parameters,
    pack_ljlk_type_flags,
)

LK_BALL_TYPE_FIELDS = (
    "lj_radius",
    "lk_dgfree",
    "lk_lambda",
    "lk_volume",
    *LJLK_TYPE_FLAGS,
)
LK_BALL_NATIVE_TYPE_WIDTH = 5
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
        p["lk_volume"],
        pack_ljlk_type_flags(p, include_hydrogen=False),
    )


def native_lk_ball_type_parameters(parameters):
    p = {
        name: numpy.asarray(parameters[name], dtype=numpy.float32)
        for name in LK_BALL_TYPE_FIELDS
    }
    with numpy.errstate(invalid="ignore", divide="ignore"):
        return numpy.stack(lk_ball_type_columns(p), axis=1)


def native_lk_ball_global_parameters(parameters):
    return native_global_parameters(
        parameter_columns(parameters, LK_BALL_GLOBAL_FIELDS)
    )


def native_water_gen_global_parameters(parameters):
    """Water geometry fields; raw shared database angles are already radians."""
    return native_global_parameters(
        parameter_columns(parameters, WATER_GEN_GLOBAL_FIELDS)
    )


_Array = TypeVar("_Array")


@dataclass(frozen=True)
class LKBallBlockData(Generic[_Array]):
    """One residue or a padded palette with a leading residue dimension."""

    tile_n_polar_atoms: _Array
    tile_n_occluder_atoms: _Array
    tile_pol_occ_inds: _Array
    tile_lk_ball_params: _Array


LK_BALL_SCORING_FIELDS = tuple(f.name for f in fields(LKBallBlockData))


def water_tables(pbt, hb, global_params, torsions, bonds=None):
    return (
        *native_bond_inputs(pbt, bonds),
        *parameter_columns(hb, ("is_hydrogen", *LK_BALL_TILE_FIELDS)),
        global_params,
        *torsions,
    )


def lk_ball_tables(lk, separation, global_params):
    return separation, *parameter_columns(lk, LK_BALL_SCORING_FIELDS), global_params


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
        (n_tiles, tile_size, LK_BALL_NATIVE_TYPE_WIDTH), dtype=numpy.float32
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
            (*shape, tile_size, LK_BALL_NATIVE_TYPE_WIDTH), dtype=numpy.float32
        ),
    )
    return _pack_tiles(blocks, arrays)


def prepare_lk_ball_palette(pbt, hbond_blocks, ljlk_fields, *, tile_size=32):
    """Pack polar and occluding atoms from the validated LJ/LK palette."""
    native_types = native_lk_ball_type_parameters(ljlk_fields)
    indices = numpy.asarray(pbt.atom_types)
    return pack_lk_ball_blocks(
        [
            prepare_lk_ball_block(
                block, hb, indices[i, : block.n_atoms], native_types, tile_size
            )
            for i, (block, hb) in enumerate(
                zip(pbt.active_block_types, hbond_blocks, strict=True)
            )
        ],
        tile_size=tile_size,
    )
