"""Interface for a term's topology setup and differentiable JAX energy evaluation."""

import jax
import jax.numpy as jnp

from tmol_core.cache import AnnotationKey, PreparationCache
from tmol_core.scoring.channels import TERM_CHANNELS


class EnergyTerm:
    """Terms return unweighted channels; ScoreFunction applies their weights."""

    _term_key = None
    _is_stock = False
    _is_spatial = False
    _supports_movable_blocks = False

    def __init__(self, param_db):
        self.param_db = param_db
        self._preparations = PreparationCache()

    def _prepared(self, name, prepare, *sources, settings=()):
        key = AnnotationKey.from_sources(self.param_db, *sources, settings=settings)
        return self._preparations.get_or_create(name, key, prepare)

    def _prepared_pose(self, pose, prepare):
        topology = (
            pose.block_coord_offset,
            pose.block_type_ind,
            pose.inter_residue_connections,
            pose.near_blocks,
            pose.bondsep,
        )
        sources = tuple(v for v in topology if v is not None)
        if any(not isinstance(v, jax.Array) for v in sources):
            return prepare()
        return self._prepared(
            "pose",
            prepare,
            pose.packed_block_types,
            *pose.packed_block_types.scoring_sources,
            *sources,
            settings=(
                pose.coords.shape,
                pose.coords.dtype,
                pose.coords.device,
                tuple(v is None for v in topology),
            ),
        )

    def set_options(self, options):
        """Configure supported term-specific rendering options."""

    @classmethod
    def score_types_provided(cls):
        if cls._term_key is None:
            raise NotImplementedError
        from .score_types import ScoreType

        return [ScoreType[name] for name in TERM_CHANNELS[cls._term_key]]

    def setup_for_pose_stack(self, pose_stack, pbt=None):
        return {}

    def __call__(self, pose_stack, term_state, coords_override=None):
        return self.evaluate(
            term_state,
            pose_stack.coords if coords_override is None else coords_override,
        )

    @classmethod
    def evaluate(cls, term_state, coords):
        raise NotImplementedError


class _NativeEnergyTerm(EnergyTerm):
    """Declarative native scoring term supporting optional GPU wide gradients."""

    _is_stock = True
    _target = None
    _channels = 1
    _always_gradient = False
    _workspace_target = None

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
        if not params:
            shape = (
                (coords.shape[0],)
                if cls._channels == 1
                else (cls._channels, coords.shape[0])
            )
            values = jnp.zeros(shape, coords.dtype)
        else:
            call_params = (
                params if movable_blocks is None else (*params, movable_blocks)
            )
            values = precise_coordinate_energy(
                cls._target,
                coords,
                call_params,
                precise=precise,
                channels=cls._channels,
                workspace_target=cls._workspace_target,
                dimensions=cls._dimensions(params, coords),
                precise_dimensions=cls._precise_dimensions(params, coords),
                always_gradient=cls._always_gradient,
            )
        provided = cls.score_types_provided()
        return (
            {provided[0]: values} if cls._channels == 1 else dict(zip(provided, values))
        )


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
