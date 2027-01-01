"""Reusable compiled execution with fresh topology and parameter operands."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from tmol_jax._compilation import is_tracing, jit_without_autotuning, with_cuda_graph


def zero_scores(like, shape):
    """Keep inactive scores on the input device, even under jit and grad."""
    # A constant zeros_like can leave no input for JAX to infer the device
    # from. An empty sum preserves placement without reading any values.
    return jnp.broadcast_to(like[:0].sum(), shape)


class RenderedScore:
    def __init__(self, executor, arrays, shape, *, cuda_graph=None):
        self.executor, self.arrays = executor, arrays
        self.shape, self._cuda_graph = shape, cuda_graph

    def _apply(self, function, coords):
        if coords.shape != self.shape or not jnp.issubdtype(coords.dtype, jnp.floating):
            raise ValueError(f"expected floating coordinates with shape {self.shape}")
        if isinstance(coords, jax.Array) and not is_tracing(coords):
            with jax.default_device(coords.device):
                return function(coords, self.arrays)
        return function(coords, self.arrays)

    def __call__(self, coords):
        return self._apply(self.executor[0 if is_tracing(coords) else 1], coords)

    def jitted(self):
        return partial(self._apply, self.executor[1])

    def _with_cuda_graph(self, enabled):
        e = self.executor
        return RenderedScore(
            (e[0], *(with_cuda_graph(fn, enabled) for fn in e[1:5]), *e[5:]),
            self.arrays,
            self.shape,
            cuda_graph=enabled,
        )

    def value_and_grad(self, *, coordinate_map=None, coordinate_dtype=None):
        """Return energies and source gradients, optionally through a prepared map."""
        if coordinate_map is None:
            if coordinate_dtype is not None:
                raise ValueError("coordinate_dtype requires a coordinate_map")
            return partial(self._apply, self.executor[2])
        if coordinate_dtype is not None:
            coordinate_dtype = np.dtype(coordinate_dtype)
            if coordinate_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
                raise TypeError("mapped score coordinates require float32/64")
        transform, state = coordinate_map._coordinate_execution()
        evaluate = self.executor[0]

        def score(source, operands):
            coords = transform(source, operands[0])
            if coordinate_dtype is not None:
                coords = coords.astype(coordinate_dtype)
            return evaluate(coords, operands[1])

        gradient = render_execution(
            self.executor[5],
            (transform, coordinate_dtype),
            score,
            (state, self.arrays),
            coordinate_map.input_shape,
            native_only=False,
        ).value_and_grad()

        def execute(source):
            coordinate_map._validate(source)
            if coordinate_dtype == np.dtype(np.float64) and not jax.config.x64_enabled:
                raise ValueError("float64 mapped scoring requires JAX x64 enabled")
            return gradient(source)

        return execute

    def compact_objective(self, reference, selected, active, coordinate_map=None):
        kw = dict(
            reference=reference,
            selected=selected,
            active=active,
            operands=self.arrays,
            coordinate_map=coordinate_map,
        )
        return partial(self.executor[3], **kw), partial(self.executor[4], **kw)

    def _traceable_compact_objective(
        self, reference, selected, active, coordinate_map=None
    ):
        operands = (reference, selected, active, self.arrays, coordinate_map)
        return self.executor[6], self.executor[7], operands, self._cuda_graph


class WholePoseScorer(RenderedScore):
    """Reuse prepared operands when callers select a different score reduction."""

    def __init__(
        self,
        render,
        sum_terms,
        apply_weights,
        *,
        movable_blocks=None,
        offset=None,
        reweight=None,
    ):
        default = render(sum_terms, apply_weights)
        super().__init__(default.executor, default.arrays, default.shape)
        self._default_options = (sum_terms, apply_weights)
        self._render_variant, self._variants = render, {}
        self.movable_blocks, self.offset = movable_blocks, offset
        self._reweight = reweight

    def with_weights(self, score_function):
        if self._reweight is None:
            raise TypeError("scorer does not support weight updates")
        return self._reweight(score_function, *self._default_options)

    def __call__(self, coords, sum_terms=None, apply_weights=None):
        opts = (
            self._default_options[0] if sum_terms is None else sum_terms,
            self._default_options[1] if apply_weights is None else apply_weights,
        )
        if opts == self._default_options:
            return super().__call__(coords)
        if opts not in self._variants:
            self._variants[opts] = self._render_variant(*opts)
        return self._variants[opts](coords)

    def unweighted_scores(self, coords):
        return self(coords, sum_terms=False, apply_weights=False)


def split_pytree_operands(states):
    """Split a pytree into deduplicated dynamic array leaves and static template."""
    template, tree = jax.tree_util.tree_flatten(states)
    arrays, seen, slots = [], {}, []
    for i, leaf in enumerate(template):
        if isinstance(leaf, (jax.Array, np.ndarray)):
            slot = seen.get(id(leaf))
            if slot is None:
                slot = seen[id(leaf)] = len(arrays)
                arrays.append(leaf)
            slots.append((i, slot))
            template[i] = None
    return tuple(arrays), tree, tuple(slots), tuple(template)


def restore_pytree_operands(tree, slots, template, operands):
    restored = list(template)
    for i, slot in slots:
        restored[i] = operands[slot]
    return tree.unflatten(restored)


def score_and_grad(
    scorer: RenderedScore, coords: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Return one energy per pose and the gradient of their sum w.r.t. coords.

    Reuse a rendered whole-pose scorer with the default weighted reduction.
    The operation can be called from within a JAX transformation.
    """
    energy, grad = scorer._apply(scorer.executor[2], coords)
    if energy.shape != (coords.shape[0],):
        raise ValueError("score_and_grad requires one energy per pose")
    return energy, grad


def _sum_value_and_grad(fn):
    def total(*args, **kwargs):
        energies = fn(*args, **kwargs)
        return energies.sum(), energies

    differentiated = jax.value_and_grad(total, has_aux=True)

    def vg(*args, **kwargs):
        (_, energies), gradient = differentiated(*args, **kwargs)
        return energies, gradient

    return vg


def render_execution(
    cache,
    configuration,
    evaluate,
    states,
    shape,
    *,
    native_only,
    compile_gradient=True,
):
    arrays, tree, slots, template = split_pytree_operands(states)
    key = (configuration, tree, slots, template, native_only, compile_gradient)
    executor = cache.get(key) if cache is not None else None
    if executor is None:

        def execute(coords, operands):
            return evaluate(
                coords, restore_pytree_operands(tree, slots, template, operands)
            )

        def compact_value(
            values, reference, selected, active, operands, coordinate_map
        ):
            coords = (
                reference.reshape(-1).at[selected].set(values).reshape(reference.shape)
            )
            if coordinate_map is not None:
                coords = coordinate_map(coords)
            return execute(coords, operands)[active]

        vg, compact_vg = _sum_value_and_grad(execute), _sum_value_and_grad(
            compact_value
        )
        compile_fn = jit_without_autotuning if native_only else jax.jit
        executor = (
            execute,
            compile_fn(execute),
            compile_fn(vg) if compile_gradient else vg,
            compile_fn(compact_value),
            compile_fn(compact_vg),
            {},
            compact_value,
            compact_vg,
        )
        if cache is not None:
            if len(cache) == 8:
                del cache[next(iter(cache))]
            cache[key] = executor
    return RenderedScore(executor, arrays, shape)
