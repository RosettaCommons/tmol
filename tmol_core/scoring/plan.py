"""Shared bitmasks, ABI layout, and canonical weight slots for WholePosePlan."""

from dataclasses import dataclass
from operator import attrgetter
from typing import Any, NamedTuple

from tmol_core.scoring.channels import (
    FUSED_PAIR_TERMS,
    PAIR_LAYOUTS,
    TERM_CHANNELS,
    term_name,
)

PLAN_LJLK_ELEC = 1 << 0
PLAN_LK_BALL = 1 << 1
PLAN_HBOND = 1 << 2
PLAN_CARTBONDED = 1 << 3
PLAN_DUNBRACK = 1 << 4
PLAN_BACKBONE = 1 << 5
PLAN_GENBONDED = 1 << 6
PLAN_SPATIAL = PLAN_LJLK_ELEC | PLAN_LK_BALL | PLAN_HBOND

PLAN_HAS_MOVABLE = 1 << 0
PLAN_HAS_REF = 1 << 1
PLAN_HAS_OFFSET = 1 << 2
PLAN_HAS_ATOM_PATHS = 1 << 3
PLAN_HAS_DOWNSTREAM = 1 << 4

PLAN_FLAG_ORDER = (
    PLAN_HAS_MOVABLE,
    PLAN_HAS_REF,
    PLAN_HAS_OFFSET,
    PLAN_HAS_ATOM_PATHS,
    PLAN_HAS_DOWNSTREAM,
)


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


def rotamer_indices(view):
    return (*rotamer_head(view), view.block_ind_for_rot, view.pose_for_rot)


def ljlk_elec_payload(lj, elec):
    """Fused pair parameters for live and archived pose and rotamer scores."""
    return (*lj[5:12], elec[3], elec[6], elec[7], elec[9])


def archive_hbond_blocks(tables):
    """The archive stores is_hydrogen after the tiles for both HBond and LK-Ball."""
    bonds, is_hydrogen, tiles = tables[:6], tables[6], tables[7:]
    return (*bonds, *tiles, is_hydrogen)


def _native_hbond_blocks(tables):
    # The common header already carries the first bond table, n_atoms.
    bonds, tiles, is_hydrogen = tables[1:6], tables[6:-1], tables[-1]
    return (*bonds, is_hydrogen, *tiles)


def hbond_payload(p, *, index, real, polynomial):
    """HBond tables in native order. Polynomial coefficients retain float64."""
    return (
        *map(index, _native_hbond_blocks(p[3:18])),
        real(p[18]),
        polynomial(p[19]),
        real(p[20]),
        index(p[22]),
    )


def lk_ball_payload(p, *, index, real, torsion, separation=()):
    """Water generation followed by pair scoring; fused plans share bond separation."""
    return (
        *map(index, _native_hbond_blocks(p[1:16])),
        real(p[16]),
        *map(torsion, p[17:20]),
        *separation,
        index(p[26]),
        *map(index, p[22:25]),
        real(p[25]),
        real(p[27]),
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
)
PLAN_DUNBRACK_DIH_OFFSET = 19


@dataclass(frozen=True, slots=True)
class PlanTermSpec:
    """Declarative metadata for one stock term eligible for WholePosePlan."""

    key: str
    bit: int

    @property
    def channels(self) -> tuple[str, ...]:
        return TERM_CHANNELS[self.key]


# Native weight order. HBond precedes LK-ball here and follows it in the payload.
PLAN_TERM_SPECS = (
    *(PlanTermSpec(key, PLAN_LJLK_ELEC) for key in FUSED_PAIR_TERMS),
    PlanTermSpec("hbond", PLAN_HBOND),
    PlanTermSpec("lk_ball", PLAN_LK_BALL),
    PlanTermSpec("cartbonded", PLAN_CARTBONDED),
    PlanTermSpec("dunbrack", PLAN_DUNBRACK),
    PlanTermSpec("backbone_torsion", PLAN_BACKBONE),
    PlanTermSpec("genbonded", PLAN_GENBONDED),
    PlanTermSpec("ref", 0),
)
SPATIAL_TERMS = frozenset(PAIR_LAYOUTS)
PLAN_SPEC_BY_KEY = {spec.key: spec for spec in PLAN_TERM_SPECS}
PLAN_SPEC_BY_CLASSNAME = {term_name(spec.key): spec for spec in PLAN_TERM_SPECS}
FUSED_PAIR_NAMES = tuple(map(term_name, FUSED_PAIR_TERMS))
PLAN_BONDED_SPECS = tuple(
    spec for spec in PLAN_TERM_SPECS if spec.bit and not spec.bit & PLAN_SPATIAL
)
PLAN_WEIGHT_NAMES = tuple(name for spec in PLAN_TERM_SPECS for name in spec.channels)
PLAN_WEIGHT_COUNT = len(PLAN_WEIGHT_NAMES)
PLAN_WEIGHT_SLOT = {name: i for i, name in enumerate(PLAN_WEIGHT_NAMES)}


def split_plan_terms(entries):
    """Partition (name, term, width) rows for rendered and archived scorers.

    An inactive term is None but still occupies weight rows. Unregistered
    names and duplicate terms keep their original, standalone calls.
    """
    by_key, extra = {}, []
    row = 0
    for name, term, width in entries:
        start, row = row, row + width
        if term is None:
            continue
        spec = PLAN_SPEC_BY_CLASSNAME.get(name)
        if spec is None or spec.key in by_key or width != len(spec.channels):
            extra.append((term, start, row))
        else:
            by_key[spec.key] = (term, start)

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
    for spec in PLAN_TERM_SPECS:
        if spec.key not in present_keys or (spec.bit == PLAN_LJLK_ELEC and not fused):
            continue
        term_mask |= spec.bit
        if spec.bit & PLAN_SPATIAL:
            reach = get_reach(spec.key)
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
    for flag, primary, fallback in (
        (PLAN_HAS_ATOM_PATHS, PLAN_CARTBONDED, PLAN_GENBONDED),
        (PLAN_HAS_DOWNSTREAM, PLAN_DUNBRACK, PLAN_BACKBONE),
    ):
        if term_mask & (primary | fallback):
            flags |= flag
            tail.append(payloads[primary if term_mask & primary else fallback][0])
    for bit, count in PLAN_TERM_PAYLOAD_LEN:
        if term_mask & bit:
            arrays = payloads[bit]
            if not bit & PLAN_SPATIAL:
                arrays = arrays[1:]
            if len(arrays) != count:
                raise ValueError(
                    f"plan term {bit} expects {count} arrays, got {len(arrays)}"
                )
            tail.extend(arrays)
    return tuple(head), tuple(tail), flags


def plan_weight_slots(key_to_row: dict[str, int]) -> tuple[list[int], list[float]]:
    """Map active term starting rows into the 21 canonical WholePosePlan weight slots."""
    src, msk = [0] * PLAN_WEIGHT_COUNT, [0.0] * PLAN_WEIGHT_COUNT
    for key, r0 in key_to_row.items():
        for off, st_name in enumerate(PLAN_SPEC_BY_KEY[key].channels):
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
