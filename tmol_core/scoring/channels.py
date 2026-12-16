"""Stable score indices and native term lane order for all frontends."""

from enum import Enum
from types import MappingProxyType

# Append channels before the sentinel; existing indices are a public contract.
SCORE_TYPE_NAMES = (
    "fa_ljatr",
    "fa_ljrep",
    "fa_lk",
    "fa_elec",
    "hbond",
    "cart_lengths",
    "cart_angles",
    "cart_torsions",
    "cart_impropers",
    "cart_hxltorsions",
    "constraint",
    "disulfide",
    "omega",
    "rama",
    "dunbrack_rot",
    "dunbrack_rotdev",
    "dunbrack_semirot",
    "lk_ball_iso",
    "lk_ball",
    "lk_bridge",
    "lk_bridge_uncpl",
    "ref",
    "gen_torsions",
    "na_torsion",
    "na_torsion_well",
    "metal_coordination",
    "n_score_types",
)

# Each frontend uses the same class names and native lane order. The latter
# can differ from the public index order, e.g. rama precedes omega.
_TERMS = {
    "ljlk": ("LJLKEnergyTerm", 2, ("fa_ljatr", "fa_ljrep", "fa_lk")),
    "elec": ("ElecEnergyTerm", 2, ("fa_elec",)),
    "hbond": ("HBondEnergyTerm", 2, ("hbond",)),
    "cartbonded": (
        "CartBondedEnergyTerm",
        2,
        (
            "cart_lengths",
            "cart_angles",
            "cart_torsions",
            "cart_impropers",
            "cart_hxltorsions",
        ),
    ),
    "constraint": ("ConstraintEnergyTerm", 1, ("constraint",)),
    "disulfide": ("DisulfideEnergyTerm", 2, ("disulfide",)),
    "backbone_torsion": ("BackboneTorsionEnergyTerm", 2, ("rama", "omega")),
    "dunbrack": (
        "DunbrackEnergyTerm",
        1,
        ("dunbrack_rot", "dunbrack_rotdev", "dunbrack_semirot"),
    ),
    "lk_ball": (
        "LKBallEnergyTerm",
        2,
        ("lk_ball_iso", "lk_ball", "lk_bridge", "lk_bridge_uncpl"),
    ),
    "ref": ("RefEnergyTerm", 1, ("ref",)),
    "genbonded": ("GenBondedEnergyTerm", 2, ("gen_torsions",)),
    "na_torsion": ("NaTorsionEnergyTerm", 2, ("na_torsion", "na_torsion_well")),
    "metal": ("MetalCoordinationEnergyTerm", 2, ("metal_coordination",)),
}
TERM_CLASSES = MappingProxyType({k: name for k, (name, _, _) in _TERMS.items()})
TERM_N_BODIES = MappingProxyType({k: n for k, (_, n, _) in _TERMS.items()})
TERM_CHANNELS = MappingProxyType({k: lanes for k, (_, _, lanes) in _TERMS.items()})
TERM_FOR_CHANNEL = MappingProxyType(
    {channel: key for key, names in TERM_CHANNELS.items() for channel in names}
)
NATIVE_CHANNEL_ORDER = MappingProxyType(
    {name: i for i, name in enumerate(TERM_FOR_CHANNEL)}
)

# Terms whose native kernels accept an explicit per-block mobility mask.
MOVABLE_BLOCK_TERMS = frozenset(
    ("backbone_torsion", "cartbonded", "dunbrack", "genbonded", "metal")
)


def term_name(key):
    """Short name used by the rendered scorer and whole-pose plan."""
    return TERM_CLASSES[key].removesuffix("EnergyTerm")


class ScoreTerm:
    """Common contract for a stock term. Frontends supply their ScoreType enum."""

    _score_type: type[Enum]
    _term_key: str | None = None
    _class_name: str | None = None
    _n_bodies: int | None = None
    _takes_movable_blocks: bool | None = None

    @classmethod
    def class_name(cls) -> str:
        if cls._class_name is not None:
            return cls._class_name
        if cls._term_key is None:
            raise NotImplementedError
        return term_name(cls._term_key)

    @classmethod
    def score_types(cls) -> list[Enum]:
        if cls._term_key is None:
            raise NotImplementedError
        return [cls._score_type[name] for name in TERM_CHANNELS[cls._term_key]]

    def n_bodies(self) -> int:
        if self._n_bodies is not None:
            return self._n_bodies
        if self._term_key is None:
            raise NotImplementedError
        return TERM_N_BODIES[self._term_key]

    def takes_movable_blocks(self) -> bool:
        if self._takes_movable_blocks is not None:
            return self._takes_movable_blocks
        return self._term_key in MOVABLE_BLOCK_TERMS

    def set_options(self, options: dict) -> None:
        """Terms with configurable parameters override this hook."""


# Kernel argument order for fused nonbonded scoring and packing.
FUSED_PAIR_TERMS = ("ljlk", "elec")
FUSED_PAIR_CHANNEL_NAMES = tuple(
    name for key in FUSED_PAIR_TERMS for name in TERM_CHANNELS[key]
)
ONE_BODY_CHANNEL_NAMES = ("ref", "dunbrack_rot", "na_torsion")


def coerce_score_type(score_type, target_enum):
    """Accept matching ScoreType members across PyTorch and JAX frontends."""
    if isinstance(score_type, target_enum):
        return score_type
    name = getattr(score_type, "name", None)
    if isinstance(score_type, Enum) and name in target_enum.__members__:
        return target_enum[name]
    raise TypeError(f"score_type must be a {target_enum.__name__}")
