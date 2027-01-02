"""Common scoring arguments, native plan layout and weight order."""

from operator import attrgetter
import sys
from typing import Any, NamedTuple

from tmol_core.scoring.channels import (
    FUSED_PAIR_TERMS,
    PAIR_LAYOUTS,
    TERM_CHANNELS,
    TERM_KEY_BY_NAME,
    term_name,
)

PLAN_LJLK_ELEC = 1 << 0
PLAN_LK_BALL = 1 << 1
PLAN_HBOND = 1 << 2
PLAN_CARTBONDED = 1 << 3
PLAN_DUNBRACK = 1 << 4
PLAN_BACKBONE = 1 << 5
PLAN_GENBONDED = 1 << 6
PLAN_DISULFIDE = 1 << 7
PLAN_METAL = 1 << 8
PLAN_NA_TORSION = 1 << 9
PLAN_CONSTRAINT = 1 << 10
PLAN_SPATIAL = PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND
PLAN_SHARED_TABLE = (
    PLAN_CARTBONDED | PLAN_GENBONDED | PLAN_DUNBRACK | PLAN_BACKBONE | PLAN_DISULFIDE
)

PLAN_HAS_MOVABLE = 1 << 0
PLAN_HAS_REF = 1 << 1
PLAN_HAS_OFFSET = 1 << 2
PLAN_HAS_ATOM_PATHS = 1 << 3
PLAN_HAS_DOWNSTREAM = 1 << 4
# Execution policy only. This bit consumes no additional operands.
PLAN_ALLOW_METAL = 1 << 5

PLAN_FLAG_ORDER = (
    PLAN_HAS_MOVABLE,
    PLAN_HAS_REF,
    PLAN_HAS_OFFSET,
    PLAN_HAS_ATOM_PATHS,
    PLAN_HAS_DOWNSTREAM,
)


def use_native_metal(offload: bool | None, block_shape) -> bool:
    """Reserve automatic native offload for large CPU batches on macOS."""
    if sys.platform != "darwin" or offload is False:
        return False
    # Avoid paying the GPU launch and copy costs on short, single-pose work.
    poses, blocks = block_shape
    return offload is True or (poses >= 8 and poses * blocks >= 512)


# Native WholePosePlan ABI layout matching tmol/kernels/plan_nonbonded.hh:
#   operands[0] = coords, operands[1] = weights, operands[2..10] = 9 header arrays
#   followed by optional flag arrays, then term payloads in PLAN_TERM_PAYLOAD_LEN order.
class PairTopology(NamedTuple):
    """Shared whole-pose header. A fixed pose has one rotamer per block."""

    coord_offset_for_rot: Any
    rot_offset_for_block: Any
    first_rot_block_type: Any
    connections: Any
    block_ind_for_rot: Any
    pose_for_rot: Any
    near_blocks: Any
    bondsep: Any
    n_atoms: Any


# The same fields describe a fixed pose and a sampled RotamerSet.
rotamer_head = attrgetter(
    "coord_offset_for_rot", "rot_offset_for_block", "first_rot_block_type"
)
_ROT_BASE = ("coord_offset_for_rot", "block_ind_for_rot", "pose_for_rot")
_ROT_TAIL = ("first_rot_block_type", "rot_offset_for_block")
radial_rotamer_inputs = attrgetter(*_ROT_BASE, "block_type_ind_for_rot", *_ROT_TAIL)
water_inputs = attrgetter(_ROT_BASE[0], _ROT_BASE[2], _ROT_BASE[1], *_ROT_TAIL)


def rotamer_indices(view):
    return (*rotamer_head(view), view.block_ind_for_rot, view.pose_for_rot)


def pose_arguments(pose):
    """Flatten host offsets while preserving the original type and connection arrays."""
    import numpy as np

    bti = np.asarray(pose.block_type_ind)
    poses, blocks = bti.shape
    width = pose.coords.shape[1]
    if max(bti.size, poses * width) > np.iinfo(np.int32).max:
        raise ValueError("native pose indices exceed int32")
    first = np.arange(bti.size, dtype=np.int32).reshape(poses, blocks)
    first[bti < 0] = -1
    offsets = (
        np.asarray(pose.block_coord_offset)
        + np.arange(poses, dtype=np.int32)[:, None] * width
    )
    return offsets.ravel(), first, pose.block_type_ind, pose.inter_residue_connections


def fixed_pair_topology(args, pbt, near, sep, *, spatial=True):
    """Assign one rotamer per block to the common whole-pose pair layout."""
    import numpy as np

    if spatial:
        validate_native_connections(pbt)
    poses, blocks = args[2].shape
    bids = np.tile(np.arange(blocks, dtype=np.int32), poses)
    pids = np.repeat(np.arange(poses, dtype=np.int32), blocks)
    return PairTopology(*args, bids, pids, near, sep, pbt.n_atoms)


def validate_native_connections(pbt):
    if pbt.max_n_conn > 12:
        raise NotImplementedError(
            "native nonbonded scoring supports at most 12 ports per residue"
        )


def pose_score_inputs(pose):
    """Whole-pose arguments shared by every term, in native order."""
    return (
        pose.rot_coord_offset,
        pose.pose_ind_for_atom,
        pose.first_rot_for_block,
        pose.block_type_ind,
        pose.block_ind_for_rot,
        pose.pose_ind_for_rot,
        pose.block_type_ind_for_rot,
        pose.n_rots_for_pose,
        pose.rot_offset_for_pose,
        pose.n_rots_for_block,
        pose.rot_offset_for_block,
        pose.max_n_rots_per_pose,
    )


def rotamer_score_indices(rotamers):
    offsets, *indices = rotamer_indices(rotamers)
    return (
        offsets,
        rotamers.pose_ind_for_atom,
        *indices,
        rotamers.block_type_ind_for_rot,
    )


class RotamerScoreInputs(NamedTuple):
    """RotamerSet fields in native argument order."""

    coord_offset_for_rot: Any
    pose_ind_for_atom: Any
    first_rot_for_block: Any
    first_rot_block_type: Any
    block_ind_for_rot: Any
    pose_for_rot: Any
    block_type_ind_for_rot: Any
    n_rots_for_pose: Any
    rot_offset_for_pose: Any
    n_rots_for_block: Any
    rot_offset_for_block: Any
    group_for_block: Any
    max_n_rots_per_pose: int


def rotamer_score_inputs(rot, groups):
    """Each block starts at its global rotamer offset."""
    return RotamerScoreInputs(
        *rotamer_score_indices(rot),
        rot.n_rots_for_pose,
        rot.rot_offset_for_pose,
        rot.n_rots_for_block,
        rot.rot_offset_for_block,
        groups,
        rot.max_n_rots_per_pose,
    )


# Both radial terms start with three topology tables and end with a cutoff.
RADIAL_TABLES = slice(3, -1)


def fused_radial_tables(lj, elec):
    """Both palettes include a final global row and share connection tables."""
    charges, _, _, inter, intra, _, globals_ = elec
    return (*lj, charges, inter, intra, globals_)


def ljlk_elec_payload(lj, elec):
    """Drop the common topology and trailing neighbor cutoff."""
    return fused_radial_tables(lj[RADIAL_TABLES], elec[RADIAL_TABLES])


HBOND_POLY_TABLE = 19


def hbond_payload(p, *, index, real, polynomial):
    """HBond tables in native order. Polynomial coefficients retain float64."""
    return (
        *map(index, p[4:18]),
        real(p[18]),
        polynomial(p[HBOND_POLY_TABLE]),
        real(p[20]),
        index(p[22]),
    )


def lk_ball_payload(p, *, index, real, torsion, separation=()):
    """Water generation followed by pair scoring; fused plans share bond separation."""
    return (
        *map(index, p[2:16]),
        real(p[16]),
        *map(torsion, p[17:20]),
        *separation,
        *map(index, p[22:26]),
        *map(real, p[26:28]),
    )


PLAN_HEADER_ARRAYS = len(PairTopology._fields)
PLAN_TERM_PAYLOAD_LEN = (
    (PLAN_LJLK_ELEC, 11),
    (PLAN_LK_BALL, 24),
    (PLAN_HBOND, 18),
    (PLAN_CARTBONDED, 15),
    (PLAN_DUNBRACK, 30),
    (PLAN_BACKBONE, 10),
    (PLAN_GENBONDED, 13),
    (PLAN_DISULFIDE, 2),
    (PLAN_METAL, 10),
    (PLAN_NA_TORSION, 23),
    (PLAN_CONSTRAINT, 4),
)
PLAN_DUNBRACK_DIH_OFFSET = 19


# Native weight order. HBond precedes LK-ball here and follows it in the payload.
PLAN_BITS = {
    **dict.fromkeys(FUSED_PAIR_TERMS, PLAN_LJLK_ELEC),
    "hbond": PLAN_HBOND,
    "lk_ball": PLAN_LK_BALL,
    "cartbonded": PLAN_CARTBONDED,
    "dunbrack": PLAN_DUNBRACK,
    "backbone_torsion": PLAN_BACKBONE,
    "genbonded": PLAN_GENBONDED,
    "ref": 0,
    "disulfide": PLAN_DISULFIDE,
    "metal": PLAN_METAL,
    "na_torsion": PLAN_NA_TORSION,
    "constraint": PLAN_CONSTRAINT,
}
SPATIAL_TERMS = frozenset(PAIR_LAYOUTS)
FUSED_PAIR_NAMES = tuple(map(term_name, FUSED_PAIR_TERMS))
PLAN_BONDED_BITS = {
    "cartbonded": PLAN_CARTBONDED,
    "dunbrack": PLAN_DUNBRACK,
    "backbone_torsion": PLAN_BACKBONE,
    "genbonded": PLAN_GENBONDED,
}
PLAN_WEIGHT_NAMES = tuple(name for key in PLAN_BITS for name in TERM_CHANNELS[key])
PLAN_WEIGHT_COUNT = len(PLAN_WEIGHT_NAMES)
PLAN_WEIGHT_SLOT = {name: i for i, name in enumerate(PLAN_WEIGHT_NAMES)}


def split_plan_terms(entries, *, supported_keys=None):
    """Partition (name, term, width) rows for rendered and archived scorers.

    An inactive term is None but still occupies weight rows. Unregistered
    names and duplicate terms keep their original, standalone calls.
    """
    allowed = PLAN_BITS if supported_keys is None else supported_keys
    by_key, extra = {}, []
    row = 0
    for name, term, width in entries:
        start, row = row, row + width
        if term is None:
            continue
        key = TERM_KEY_BY_NAME.get(name)
        if key not in allowed or key in by_key or width != len(TERM_CHANNELS[key]):
            extra.append((term, start, row))
        else:
            by_key[key] = (term, start)

    # The fused kernel needs both partners even when one has zero weight.
    if not all(key in by_key for key in FUSED_PAIR_TERMS):
        for key in FUSED_PAIR_TERMS:
            if key in by_key:
                term, start = by_key.pop(key)
                extra.append((term, start, start + len(TERM_CHANNELS[key])))
    return by_key, extra


def compute_plan_mask_and_reach(present_keys, get_reach) -> tuple[int, float, int]:
    """Compute canonical WholePosePlan bitmask, max neighbor reach, and active count."""
    term_mask, reaches = 0, []
    fused = all(key in present_keys for key in FUSED_PAIR_TERMS)
    for key, bit in PLAN_BITS.items():
        if key not in present_keys or (bit == PLAN_LJLK_ELEC and not fused):
            continue
        term_mask |= bit
        if bit & PLAN_SPATIAL:
            reach = get_reach(key)
            if reach is not None:
                reaches.append(float(reach))
    return term_mask, max(reaches, default=0.0), term_mask.bit_count()


def assemble_plan_operands(
    *,
    header,
    term_mask: int,
    movable=None,
    ref=None,
    payloads: dict[int, tuple],
) -> tuple[tuple, tuple, int]:
    """Pack the native header and payloads around the optional runtime offset.

    Each bonded term supplies its shared connection table first. Emit each
    table once, followed by the term-specific arrays in native operand order.
    """
    head, tail, flags = list(header), [], 0
    if movable is not None:
        flags |= PLAN_HAS_MOVABLE
        head.append(movable)
    if ref is not None:
        flags |= PLAN_HAS_REF
        head.append(ref)
    for flag, bits in (
        (PLAN_HAS_ATOM_PATHS, (PLAN_CARTBONDED, PLAN_GENBONDED)),
        (PLAN_HAS_DOWNSTREAM, (PLAN_DUNBRACK, PLAN_BACKBONE, PLAN_DISULFIDE)),
    ):
        source = next((bit for bit in bits if term_mask & bit), 0)
        if source:
            flags |= flag
            tail.append(payloads[source][0])
    for bit, count in PLAN_TERM_PAYLOAD_LEN:
        if term_mask & bit:
            arrays = payloads[bit]
            if bit & PLAN_SHARED_TABLE:
                arrays = arrays[1:]
            if len(arrays) != count:
                raise ValueError(
                    f"plan term {bit} expects {count} arrays, got {len(arrays)}"
                )
            tail.extend(arrays)
    return tuple(head), tuple(tail), flags


def plan_weight_slots(key_to_row: dict[str, int]) -> tuple[list[int], list[float]]:
    """Map active term starting rows into the canonical WholePosePlan weight slots."""
    src, msk = [0] * PLAN_WEIGHT_COUNT, [0.0] * PLAN_WEIGHT_COUNT
    for key, r0 in key_to_row.items():
        for off, st_name in enumerate(TERM_CHANNELS[key]):
            slot = PLAN_WEIGHT_SLOT[st_name]
            src[slot], msk[slot] = r0 + off, 1.0
    return src, msk


def plan_dunbrack_dihedrals_index(
    term_mask: int, flags: int, *, include_coords_and_weights: bool = False
) -> int:
    """Operand index of the Dunbrack dihedrals table in WholePosePlan operands."""
    cur = PLAN_HEADER_ARRAYS + (2 if include_coords_and_weights else 0)
    for bit in PLAN_FLAG_ORDER:
        if flags & bit:
            cur += 1
    for bit, count in PLAN_TERM_PAYLOAD_LEN:
        if bit == PLAN_DUNBRACK:
            break
        if term_mask & bit:
            cur += count
    return cur + PLAN_DUNBRACK_DIH_OFFSET
