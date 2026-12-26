"""Stable score indices and native term lane order for all frontends."""

from dataclasses import dataclass
from enum import Enum
from functools import cached_property
from importlib import import_module
from types import FunctionType, MappingProxyType
from typing import Any, NamedTuple

from tmol_core.cache import AnnotationKey, PreparationCache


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
    def charged(self):
        return self.pair_layout == "elec"

    @property
    def connection_index(self):
        # Backbone rotamer enumeration also needs the original block types.
        return 1 if self.family == "backbone_torsion" else 0

    @property
    def lockstep(self):
        return self.family in ("bonded", "backbone_torsion")


class TermSpec(NamedTuple):
    name: str
    bodies: int
    channels: tuple[str, ...]
    native: NativeScore | None = None
    public_order: tuple[int, ...] = ()
    residue_value: str | None = None
    options: tuple[str, ...] = ()
    kernel: str | None = None

    @property
    def public_channels(self):
        if not self.public_order:
            return self.channels
        return tuple(self.channels[i] for i in self.public_order)


# Terms with the same layout share chemistry, options and neighbor selection.
LJLK_PAIR = NativeScore(
    "atom_pair", "ljlk.LJLKPreparation", movable=False, pair_layout="ljlk"
)
CHARGE_PAIR = NativeScore(
    "atom_pair", "elec.ElecPreparation", movable=False, pair_layout="elec"
)
HBOND_PAIR = NativeScore("hbond", movable=False, pair_layout="hbond")
WATER_PAIR = NativeScore("lk_ball", movable=False, pair_layout="lk_ball")


# Append terms here. Existing public indices are serialized in weight tensors.
# Channels follow kernel order, which differs from public order for the backbone.
_TERMS = {
    "ljlk": TermSpec(
        "LJLKEnergyTerm",
        2,
        ("fa_ljatr", "fa_ljrep", "fa_lk"),
        LJLK_PAIR,
        options=("soft_rep",),
        kernel="LJLKPotential",
    ),
    "elec": TermSpec(
        "ElecEnergyTerm",
        2,
        ("fa_elec",),
        CHARGE_PAIR,
        kernel="ElecPotential",
    ),
    "hbond": TermSpec(
        "HBondEnergyTerm",
        2,
        ("hbond",),
        HBOND_PAIR,
        kernel="hbond_score",
    ),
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
        NativeScore("bonded", "cartbonded.CartBondedPreparation"),
        kernel="CartBonded",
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
        kernel="Disulfide",
    ),
    "backbone_torsion": TermSpec(
        "BackboneTorsionEnergyTerm",
        2,
        ("rama", "omega"),
        NativeScore(
            "backbone_torsion",
            "backbone_torsion.BackboneTorsionPreparation",
            rotamer_name="backbone",
        ),
        public_order=(1, 0),
        kernel="BackboneTorsion",
    ),
    "dunbrack": TermSpec(
        "DunbrackEnergyTerm",
        1,
        ("dunbrack_rot", "dunbrack_rotdev", "dunbrack_semirot"),
        NativeScore("dunbrack"),
        kernel="Dunbrack",
    ),
    "lk_ball": TermSpec(
        "LKBallEnergyTerm",
        2,
        ("lk_ball_iso", "lk_ball", "lk_bridge", "lk_bridge_uncpl"),
        WATER_PAIR,
        kernel="lk_ball_score",
    ),
    "ref": TermSpec(
        "RefEnergyTerm",
        1,
        ("ref",),
        residue_value="ref.ReferenceEnergy",
        options=("ref_weights",),
    ),
    "genbonded": TermSpec(
        "GenBondedEnergyTerm",
        2,
        ("gen_torsions",),
        NativeScore("bonded", "genbonded.GenBondedPreparation"),
        kernel="GenBonded",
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
        kernel="MetalCoordination",
    ),
}
SCORE_TYPE_NAMES = tuple(
    name for term in _TERMS.values() for name in term.public_channels
) + ("n_score_types",)
SCORE_OPTIONS = frozenset(name for term in _TERMS.values() for name in term.options)
TERM_CLASSES = MappingProxyType({k: t.name for k, t in _TERMS.items()})
TERM_N_BODIES = MappingProxyType({k: t.bodies for k, t in _TERMS.items()})
TERM_CHANNELS = MappingProxyType({k: t.channels for k, t in _TERMS.items()})
NATIVE_SCORES = MappingProxyType({k: t.native for k, t in _TERMS.items() if t.native})
PAIR_LAYOUTS = MappingProxyType(
    {k: spec.pair_layout for k, spec in NATIVE_SCORES.items() if spec.pair_layout}
)
RESIDUE_SCORES = tuple(k for k, term in _TERMS.items() if term.residue_value)
for key in RESIDUE_SCORES:
    if key in NATIVE_SCORES or TERM_N_BODIES[key] != 1 or len(TERM_CHANNELS[key]) != 1:
        raise ValueError(f"{key} must supply one coordinate-independent residue value")
TERM_FOR_CHANNEL = MappingProxyType(
    {channel: key for key, names in TERM_CHANNELS.items() for channel in names}
)
if "n_score_types" in TERM_FOR_CHANNEL or sorted(SCORE_TYPE_NAMES[:-1]) != sorted(
    TERM_FOR_CHANNEL
):
    raise ValueError("Each public score channel must have exactly one term")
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


TERM_KEY_BY_NAME = MappingProxyType({term_name(key): key for key in _TERMS})
if len(TERM_KEY_BY_NAME) != len(_TERMS):
    raise ValueError("Score terms must have distinct rendered names")


class ResidueValue:
    """One coordinate-independent scalar per block type, shared by scoring and packing."""

    cache_values = True
    _value_key = None

    def setup_residue(self, database):
        self.param_db = database

    def value_source(self):
        """Return the live owner and settings identifying this set of values."""
        return self.param_db, ()

    def _annotation_key(self, *extra):
        """Reuse one key until the source or its mutable settings change."""
        source, settings = self.value_source()
        settings = (*settings, *extra)
        key = self._value_key
        if key is None or key.sources[0]() is not source or key.settings != settings:
            self._value_key = AnnotationKey.from_sources(source, settings=settings)
        return self._value_key

    def block_type_value(self, block):
        raise NotImplementedError


def bind_score_term(cls):
    """Bind a stock class by its registered name. Custom subclasses inherit it."""
    key = TERM_KEY_BY_NAME[cls.__name__.removesuffix("EnergyTerm")]
    cls._term_key = key
    cls._native = NATIVE_SCORES.get(key)
    if cls._native:
        cls._execution_family = cls._native.family
        cls._bind_native()
    else:
        cls._execution_family = "residue" if key in RESIDUE_SCORES else key
    return cls


def bind_score_terms(namespace, palette, residue, atom_pair):
    """Expose ordinary named classes while allowing legacy annotation overrides."""

    def preparation(path):
        module, cls = path.split(".")
        return getattr(import_module(f".{module}", __package__), cls)

    for term in _TERMS.values():
        name, spec = term.name, term.native
        if name in namespace:
            bind_score_term(namespace[name])
            continue
        if term.residue_value:
            bases = (preparation(term.residue_value), residue)
        elif spec and spec.preparation:
            frontend = atom_pair if spec.family == "atom_pair" else palette
            bases = (frontend, preparation(spec.preparation))
        elif spec and spec.pair_layout:
            # Inherit the layout's chemistry and options, never its scoring target.
            bases = (namespace[TERM_CLASSES[spec.pair_layout]],)
        else:
            continue
        namespace[name] = bind_score_term(
            type(name, bases, {"__module__": namespace["__name__"]})
        )


class ScoreTerm:
    """Common contract for a stock term. Frontends supply their ScoreType enum."""

    _score_type: type[Enum]
    _term_key: str | None = None
    preparation_settings: tuple = ()
    _native: NativeScore | None = None
    _execution_family: str | None = None

    def _init_preparations(self, param_db):
        self.param_db = param_db
        self._preparations = PreparationCache()
        if self._native and self._native.preparation:
            self.setup_native(param_db)

    @property
    def _is_stock(self):
        # A subclass can inherit the key and replace the energy or its derivative.
        key = self._term_key
        return key in TERM_CLASSES and type(self) is self._registered_term_class(key)

    def _prepared(self, name, prepare, *sources, settings=()):
        key = AnnotationKey.from_sources(
            self.param_db, *sources, settings=self.preparation_settings + settings
        )
        return self._preparations.get_or_create(name, key, prepare)

    @classmethod
    def class_name(cls) -> str:
        if cls._term_key is None:
            raise NotImplementedError
        return term_name(cls._term_key)

    @classmethod
    def score_types(cls) -> list[Enum]:
        if cls._term_key is None:
            raise NotImplementedError
        return [cls._score_type[name] for name in TERM_CHANNELS[cls._term_key]]

    def n_bodies(self) -> int:
        if self._term_key is None:
            raise NotImplementedError
        return TERM_N_BODIES[self._term_key]

    def takes_movable_blocks(self) -> bool:
        return self._term_key in MOVABLE_BLOCK_TERMS

    def set_options(self, options: dict) -> None:
        """Terms with configurable parameters override this hook."""


class PalettePreparation(ScoreTerm):
    """Host hooks for a native score whose tables depend on residue types."""

    # Optional cheap host check before allocating a palette.
    applies = None
    validate = None

    def applies_to_pose(self, pbt, indices):
        """Check only the current residue identities, never a design palette."""
        if self.applies is None:
            return True
        from tmol_core.runtime import to_numpy

        return self.applies(pbt.active_block_types, to_numpy(indices))

    def setup_native(self, database):
        pass

    def prepare_native(self, pbt):
        """Return a tuple of bonded arrays or named connection arrays in kernel order."""
        raise NotImplementedError

    def native_inputs(self, tables, *, connection_atoms, downstream):
        return tuple(tables.values())

    def active(self, types, connections, tables):
        return True


# Kernel argument order for fused nonbonded scoring and packing.
FUSED_PAIR_TERMS = ("ljlk", "elec")
FUSED_PAIR_CHANNEL_NAMES = tuple(
    name for key in FUSED_PAIR_TERMS for name in TERM_CHANNELS[key]
)
ONE_BODY_CHANNEL_NAMES = (
    *(TERM_CHANNELS[k][0] for k in RESIDUE_SCORES),
    "dunbrack_rot",
    "na_torsion",
)


def coerce_score_type(score_type, target_enum):
    """Accept matching ScoreType members across PyTorch and JAX frontends."""
    if isinstance(score_type, target_enum):
        return score_type
    name = getattr(score_type, "name", None)
    if isinstance(score_type, Enum) and name in target_enum.__members__:
        return target_enum[name]
    raise TypeError(f"score_type must be a {target_enum.__name__}")


def collect_method_defaults(*bases) -> dict[str, Any]:
    """Snapshot non-dunder descriptor defaults across preparation base classes."""
    descriptor_types = (
        FunctionType,
        classmethod,
        staticmethod,
        property,
        cached_property,
    )
    return {
        name: val
        for base in bases
        for name, val in base.__dict__.items()
        if not name.startswith("__") and isinstance(val, descriptor_types)
    }


def uses_default_preparation(
    obj: Any,
    base_cls: type,
    defaults: dict[str, Any],
    *,
    allowed_instance_override: tuple[str, str] | None = None,
) -> bool:
    """Return whether ``obj`` uses stock preparation methods without overrides."""
    cls = type(obj)
    if cls is not base_cls and not ScoreTerm._is_stock.fget(obj):
        return False
    inst = obj.__dict__
    sentinel = object()
    for name, default_val in defaults.items():
        if name in inst:
            if (
                allowed_instance_override is None
                or name != allowed_instance_override[0]
                or inst[name] is not inst.get(allowed_instance_override[1], sentinel)
            ):
                return False
        for base in cls.__mro__:
            if name in base.__dict__:
                if base.__dict__[name] is not default_val:
                    return False
                break
    return True
