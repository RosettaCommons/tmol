"""Stable score indices and native term lane order for all frontends."""

from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from types import MappingProxyType
from typing import NamedTuple

from tmol_core.cache import AnnotationKey, PreparationCache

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


@dataclass(frozen=True, slots=True)
class NativeScore:
    """Shared native execution pattern and host parameter preparation."""

    family: str
    preparation: str | None = None
    identities: int = 0
    always_gradient: bool = False
    movable: bool = True
    pose_name: str | None = None
    rotamer_name: str | None = None
    pair_layout: str | None = None

    @property
    def lockstep(self):
        return self.family in ("bonded", "backbone_torsion")


class TermSpec(NamedTuple):
    name: str
    bodies: int
    channels: tuple[str, ...]
    native: NativeScore | None = None


# Terms with the same layout share chemistry, options and neighbor selection.
LJLK_PAIR = NativeScore("atom_pair", movable=False, pair_layout="ljlk")
CHARGE_PAIR = NativeScore("atom_pair", movable=False, pair_layout="elec")
HBOND_PAIR = NativeScore("hbond", movable=False, pair_layout="hbond")
WATER_PAIR = NativeScore("lk_ball", movable=False, pair_layout="lk_ball")


# Each frontend uses the same class names and native lane order. The latter
# can differ from the public index order, e.g. rama precedes omega.
_TERMS = {
    "ljlk": TermSpec("LJLKEnergyTerm", 2, ("fa_ljatr", "fa_ljrep", "fa_lk"), LJLK_PAIR),
    "elec": TermSpec("ElecEnergyTerm", 2, ("fa_elec",), CHARGE_PAIR),
    "hbond": TermSpec("HBondEnergyTerm", 2, ("hbond",), HBOND_PAIR),
    "cartbonded": TermSpec(
        "CartBondedEnergyTerm",
        2,
        (
            "cart_lengths",
            "cart_angles",
            "cart_torsions",
            "cart_impropers",
            "cart_hxltorsions",
        ),
        NativeScore("bonded", "cartbonded.CartBondedPalette"),
    ),
    "constraint": TermSpec("ConstraintEnergyTerm", 1, ("constraint",)),
    "disulfide": TermSpec(
        "DisulfideEnergyTerm",
        2,
        ("disulfide",),
        NativeScore(
            "connection",
            "disulfide.DisulfidePreparation",
            identities=2,
            always_gradient=True,
            movable=False,
        ),
    ),
    "backbone_torsion": TermSpec(
        "BackboneTorsionEnergyTerm",
        2,
        ("rama", "omega"),
        NativeScore("backbone_torsion", rotamer_name="backbone"),
    ),
    "dunbrack": TermSpec(
        "DunbrackEnergyTerm",
        1,
        ("dunbrack_rot", "dunbrack_rotdev", "dunbrack_semirot"),
        NativeScore("dunbrack"),
    ),
    "lk_ball": TermSpec(
        "LKBallEnergyTerm",
        2,
        ("lk_ball_iso", "lk_ball", "lk_bridge", "lk_bridge_uncpl"),
        WATER_PAIR,
    ),
    "ref": TermSpec("RefEnergyTerm", 1, ("ref",)),
    "genbonded": TermSpec(
        "GenBondedEnergyTerm",
        2,
        ("gen_torsions",),
        NativeScore("bonded", "genbonded.GenBondedPalette"),
    ),
    "na_torsion": TermSpec("NaTorsionEnergyTerm", 2, ("na_torsion", "na_torsion_well")),
    "metal": TermSpec(
        "MetalCoordinationEnergyTerm",
        2,
        ("metal_coordination",),
        NativeScore(
            "connection",
            "metal.MetalCoordinationPreparation",
            identities=3,
            pose_name="metal_coordination",
        ),
    ),
}
TERM_CLASSES = MappingProxyType({k: t.name for k, t in _TERMS.items()})
TERM_N_BODIES = MappingProxyType({k: t.bodies for k, t in _TERMS.items()})
TERM_CHANNELS = MappingProxyType({k: t.channels for k, t in _TERMS.items()})
NATIVE_SCORES = MappingProxyType({k: t.native for k, t in _TERMS.items() if t.native})
PAIR_LAYOUTS = MappingProxyType(
    {k: spec.pair_layout for k, spec in NATIVE_SCORES.items() if spec.pair_layout}
)
TERM_FOR_CHANNEL = MappingProxyType(
    {channel: key for key, names in TERM_CHANNELS.items() for channel in names}
)
NATIVE_CHANNEL_ORDER = MappingProxyType(
    {name: i for i, name in enumerate(TERM_FOR_CHANNEL)}
)

# Terms whose native kernels accept an explicit per-block mobility mask.
MOVABLE_BLOCK_TERMS = frozenset(
    key for key, spec in NATIVE_SCORES.items() if spec.movable
)


def term_name(key):
    """Short name used by the rendered scorer and whole-pose plan."""
    return TERM_CLASSES[key].removesuffix("EnergyTerm")


class PalettePreparation:
    """Host hooks for a native score whose tables depend on residue types."""

    # Optional cheap host check before allocating a palette.
    applies = None
    validate = None

    def setup_native(self, database):
        pass

    def prepare_native(self, pbt):
        """Return a tuple of bonded arrays or named connection arrays in kernel order."""
        raise NotImplementedError

    def native_inputs(self, tables, *, connection_atoms, downstream):
        return tuple(tables.values())

    def active(self, types, connections, tables):
        return True


def bind_native_terms(namespace, base):
    """Expose ordinary named classes while allowing legacy annotation overrides."""
    for key, spec in NATIVE_SCORES.items():
        name = TERM_CLASSES[key]
        if name in namespace:
            continue
        if spec.pair_layout:
            # Inherit the layout's chemistry and options, never its scoring target.
            bases = (namespace[TERM_CLASSES[spec.pair_layout]],)
        elif spec.preparation:
            module, cls = spec.preparation.split(".")
            preparation = getattr(import_module(f".{module}", __package__), cls)
            bases = (base, preparation)
        else:
            continue
        namespace[name] = type(
            name, bases, {"__module__": namespace["__name__"], "_term_key": key}
        )


class ScoreTerm:
    """Common contract for a stock term. Frontends supply their ScoreType enum."""

    _score_type: type[Enum]
    _term_key: str | None = None
    _class_name: str | None = None
    _n_bodies: int | None = None
    _takes_movable_blocks: bool | None = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        cls._native = NATIVE_SCORES.get(cls._term_key)

    def _init_preparations(self, param_db):
        self.param_db = param_db
        self._preparations = PreparationCache()

    def _prepared(self, name, prepare, *sources, settings=()):
        key = AnnotationKey.from_sources(self.param_db, *sources, settings=settings)
        return self._preparations.get_or_create(name, key, prepare)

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
