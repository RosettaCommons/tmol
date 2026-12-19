"""Interface for a term's topology setup and differentiable JAX energy evaluation."""

from functools import cache
from importlib import import_module

import jax

from tmol_core.cache import AnnotationKey, PreparationCache
from tmol_core.scoring.channels import (
    ScoreTerm,
    TERM_CHANNELS,
    TERM_CLASSES,
    TERM_FOR_CHANNEL,
    TERM_N_BODIES,
)
from tmol_core.scoring.plan import SPATIAL_TERMS
from ._execution import zero_scores
from .score_types import ScoreType


class EnergyTerm(ScoreTerm):
    """Terms return unweighted channels; ScoreFunction applies their weights."""

    _score_type = ScoreType

    @staticmethod
    @cache
    def _registered_term_class(key):
        module = ".constraint" if key == "constraint" else ".terms"
        return getattr(import_module(module, __package__), TERM_CLASSES[key])

    @property
    def _is_spatial(self):
        return self._term_key in SPATIAL_TERMS

    def n_bodies(self):
        if self._term_key is None:
            # Legacy custom terms only need to declare their score channels.
            return TERM_N_BODIES[TERM_FOR_CHANNEL[self.score_types_provided()[0].name]]
        return super().n_bodies()

    def __init__(self, param_db):
        self._init_preparations(param_db)

    def _prepared_pose(self, pose, prepare):
        topology = (
            pose.block_coord_offset,
            pose.block_type_ind,
            pose.inter_residue_connections,
        )
        if self._is_spatial:
            topology += (pose.near_blocks, pose.bondsep)
        if any(not isinstance(v, jax.Array) for v in topology):
            return prepare()
        return self._prepared(
            "pose",
            prepare,
            pose.packed_block_types,
            *pose.packed_block_types.scoring_sources,
            *topology,
            settings=(pose.coords.shape, pose.coords.dtype, pose.coords.device),
        )

    @classmethod
    def score_types_provided(cls):
        """Keep the original JAX spelling for callers and custom terms."""
        return cls.score_types()

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        return {}

    def __call__(self, pose_stack, term_state, coords_override=None, **kwargs):
        return self.evaluate(
            term_state,
            pose_stack.coords if coords_override is None else coords_override,
            **kwargs,
        )

    @classmethod
    def evaluate(cls, term_state, coords):
        raise NotImplementedError


class _NativeEnergyTerm(EnergyTerm):
    """Declarative native scoring term supporting optional GPU wide gradients."""

    _workspace_target = None

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if cls._native is not None:
            cls._target = "tmol_" + (cls._native.pose_name or cls._term_key)
            cls._rotamer_target = "tmol_rotamer_" + (
                cls._native.rotamer_name or cls._term_key
            )

    @classmethod
    def _dimensions(cls, parameters, coords):
        return None

    @classmethod
    def _precise_dimensions(cls, parameters, coords):
        return None

    @classmethod
    def evaluate(cls, term_state, coords, *, movable_blocks=None):
        from tmol_jax.score._native import PreciseTermState, precise_coordinate_energy

        params, precise = (
            term_state
            if isinstance(term_state, PreciseTermState)
            else (term_state, False)
        )
        provided = cls.score_types_provided()
        channels = len(provided)
        if not params:
            shape = (coords.shape[0],) if channels == 1 else (channels, coords.shape[0])
            values = zero_scores(coords, shape)
        else:
            call_params = (
                params if movable_blocks is None else (*params, movable_blocks)
            )
            values = precise_coordinate_energy(
                cls._target,
                coords,
                call_params,
                precise=precise,
                channels=channels,
                workspace_target=cls._workspace_target,
                dimensions=cls._dimensions(params, coords),
                precise_dimensions=cls._precise_dimensions(params, coords),
                always_gradient=cls._native.always_gradient,
            )
        return {provided[0]: values} if channels == 1 else dict(zip(provided, values))


def prepared_palette(
    pbt, database, name, prepare, *, settings=(), device=None, sources=()
):
    """Bounded palette preparation keyed by live sources and execution device."""
    key = AnnotationKey.from_sources(
        database,
        *pbt.scoring_sources,
        *sources,
        settings=(pbt.max_n_atoms, pbt.max_n_conn, device, *settings),
    )
    attr_name = "_scoring_preparations" if device is None else "_scoring_device_arrays"
    cache = getattr(pbt, attr_name, None)
    if cache is None:
        cache = (
            PreparationCache()
            if device is None
            else PreparationCache(max_entries=len(TERM_CHANNELS))
        )
        setattr(pbt, attr_name, cache)
    return cache.get_or_create(name, key, prepare)
