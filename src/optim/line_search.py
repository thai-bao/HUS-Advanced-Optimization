"""Line-search routines."""

from __future__ import annotations

from typing import Callable

import numpy as np


def armijo_backtracking(
    x: np.ndarray,
    direction: np.ndarray,
    value_fn: Callable[[np.ndarray], float],
    grad: np.ndarray,
    init_step: float = 1.0,
    alpha: float = 0.25,
    beta: float = 0.5,
    min_step: float = 1.0e-12,
) -> float:
    """Armijo line search for smooth objectives."""
    step = init_step
    f_x = value_fn(x)
    directional_derivative = float(np.dot(grad.ravel(), direction.ravel()))

    while step >= min_step:
        candidate = x + step * direction
        lhs = value_fn(candidate)
        rhs = f_x + alpha * step * directional_derivative
        if lhs <= rhs:
            return step
        step *= beta
    return min_step
