"""Shared bitmasks, ABI layout, and canonical weight slots for WholePosePlan."""

from dataclasses import dataclass

from tmol_core.scoring.channels import TERM_CHANNELS

PLAN_LJLK_ELEC = 1 << 0
PLAN_LK_BALL = 1 << 1
PLAN_HBOND = 1 << 2
PLAN_CARTBONDED = 1 << 3
PLAN_DUNBRACK = 1 << 4
PLAN_BACKBONE = 1 << 5
PLAN_GENBONDED = 1 << 6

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
PLAN_HEADER_ARRAYS = 9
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
    torch_classname: str
    bit: int
    has_reach: bool = False

    @property
    def channels(self) -> tuple[str, ...]:
        return TERM_CHANNELS[self.key]


# Single source of truth for all stock WholePosePlan-eligible terms across Torch & JAX.
PLAN_TERM_SPECS = (
    PlanTermSpec("ljlk", "LJLK", PLAN_LJLK_ELEC, has_reach=True),
    PlanTermSpec("elec", "Elec", PLAN_LJLK_ELEC, has_reach=True),
    PlanTermSpec("lk_ball", "LKBall", PLAN_LK_BALL, has_reach=True),
    PlanTermSpec("hbond", "HBond", PLAN_HBOND, has_reach=True),
    PlanTermSpec("cartbonded", "CartBonded", PLAN_CARTBONDED),
    PlanTermSpec("dunbrack", "Dunbrack", PLAN_DUNBRACK),
    PlanTermSpec("backbone_torsion", "BackboneTorsion", PLAN_BACKBONE),
    PlanTermSpec("genbonded", "GenBonded", PLAN_GENBONDED),
    PlanTermSpec("ref", "Ref", 0),
)
PLAN_SPEC_BY_KEY = {spec.key: spec for spec in PLAN_TERM_SPECS}
PLAN_SPEC_BY_CLASSNAME = {spec.torch_classname: spec for spec in PLAN_TERM_SPECS}
PLAN_NON_PAIR_SPECS = tuple(
    spec for spec in PLAN_TERM_SPECS if spec.bit not in (0, PLAN_LJLK_ELEC)
)
PLAN_KEY_ORDER = tuple(spec.key for spec in PLAN_TERM_SPECS)


def compute_plan_mask_and_reach(present_keys, get_reach) -> tuple[int, float, int]:
    """Compute canonical WholePosePlan bitmask, max neighbor reach, and active count."""
    term_mask, reaches = 0, []
    if "ljlk" in present_keys and "elec" in present_keys:
        term_mask |= PLAN_LJLK_ELEC
        for k in ("ljlk", "elec"):
            r = get_reach(k)
            if r is not None:
                reaches.append(float(r))
    for spec in PLAN_NON_PAIR_SPECS:
        if spec.key in present_keys:
            term_mask |= spec.bit
            if spec.has_reach:
                r = get_reach(spec.key)
                if r is not None:
                    reaches.append(float(r))
    return term_mask, (max(reaches) if reaches else 0.0), bin(term_mask).count("1")


def assemble_plan_operands(
    *,
    header,
    term_mask: int,
    movable=None,
    ref=None,
    atom_paths=None,
    atom_downstream=None,
    payloads: dict[int, tuple],
) -> tuple[tuple, tuple, int]:
    """Pack canonical WholePosePlan (head, tail, flags) matching plan_nonbonded.hh."""
    head, tail, flags = list(header), [], 0
    if movable is not None:
        flags |= PLAN_HAS_MOVABLE
        head.append(movable)
    if ref is not None:
        flags |= PLAN_HAS_REF
        head.append(ref)
    if term_mask & (PLAN_CARTBONDED | PLAN_GENBONDED):
        flags |= PLAN_HAS_ATOM_PATHS
        tail.append(atom_paths)
    if term_mask & (PLAN_DUNBRACK | PLAN_BACKBONE):
        flags |= PLAN_HAS_DOWNSTREAM
        tail.append(atom_downstream)
    for bit, _ in PLAN_TERM_PAYLOAD_LEN:
        if term_mask & bit:
            tail.extend(payloads[bit])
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


PLAN_WEIGHT_COUNT = 21

# Canonical 21-slot order matching tmol/kernels/plan_nonbonded.hh.
PLAN_WEIGHT_NAMES = (
    "fa_ljatr",
    "fa_ljrep",
    "fa_lk",
    "fa_elec",
    "hbond",
    "lk_ball_iso",
    "lk_ball",
    "lk_bridge",
    "lk_bridge_uncpl",
    "cart_lengths",
    "cart_angles",
    "cart_torsions",
    "cart_impropers",
    "cart_hxltorsions",
    "dunbrack_rot",
    "dunbrack_rotdev",
    "dunbrack_semirot",
    "rama",
    "omega",
    "gen_torsions",
    "ref",
)
PLAN_WEIGHT_SLOT = {name: i for i, name in enumerate(PLAN_WEIGHT_NAMES)}
