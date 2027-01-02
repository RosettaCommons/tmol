"""NumPy execution of the shared strong-Wolfe minimizer on a native plan."""

import math

import numpy as np

from .strong_wolfe import lbfgs_minimize


class NumPyStrongWolfe:
    clone = staticmethod(np.copy)
    dot = staticmethod(lambda x, y: float(np.dot(x, y)))
    abs_max = staticmethod(lambda x: float(np.max(np.abs(x))) if x.size else 0.0)
    abs_sum = staticmethod(lambda x: float(np.sum(np.abs(x))))
    sqrt = staticmethod(math.sqrt)
    add_scaled = staticmethod(lambda x, y, alpha: x + alpha * y)


def minimize_cartesian(score, coords, *, max_iter, movable=None, **options):
    """Optimize one pose with the same plan for every line search evaluation.

    The optional boolean atom mask selects complete xyz triples. Returned
    gradients are projected onto the selected atoms. Inputs stay unchanged.
    """
    if coords.ndim != 3 or coords.shape[0] != 1 or coords.shape[-1] != 3:
        raise ValueError("Cartesian minimization requires one pose of shape [1, N, 3]")
    if movable is not None:
        movable = np.asarray(movable)
        if movable.shape != coords.shape[:2] or movable.dtype != np.bool_:
            raise ValueError("movable must be a boolean [1, N] atom mask")

    def evaluate(x):
        value, gradient = score.value_and_grad(x.reshape(coords.shape))
        if movable is not None:
            gradient[~movable] = 0
        return value.item(), gradient.reshape(-1)

    result = lbfgs_minimize(
        evaluate, coords.reshape(-1), NumPyStrongWolfe, max_iter=max_iter, **options
    )
    for key in ("x", "grad"):
        result[key] = result[key].reshape(coords.shape)
    return result
