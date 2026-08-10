"""Gradient Descent optimizer."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from src.optim.line_search import armijo_backtracking
from src.optim.types import History, OptimizeResult


def gradient_descent(
    x0: np.ndarray,
    value_fn: Callable[[np.ndarray], float],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    max_iter: int = 200,
    tol: float = 1.0e-8,
    step_size: float = 0.1,
    line_search: str = "fixed",
    ls_alpha: float = 0.25,
    ls_beta: float = 0.5,
    ls_min_step: float = 1.0e-12,
) -> OptimizeResult:
    """Run gradient descent with fixed or Armijo step size."""
    x = x0.copy()
    hist = History()
    t0 = time.perf_counter()

    for it in range(1, max_iter + 1):
        grad = grad_fn(x)
        gnorm = float(np.linalg.norm(grad))
        f = float(value_fn(x))

        if gnorm <= tol:
            hist.append(f, gnorm, 0.0, time.perf_counter() - t0)
            return OptimizeResult(x=x, history=hist, n_iter=it - 1, converged=True, message="Converged")

        direction = -grad
        if line_search == "backtracking":
            step = armijo_backtracking(
                x=x,
                direction=direction,
                value_fn=value_fn,
                grad=grad,
                init_step=step_size,
                alpha=ls_alpha,
                beta=ls_beta,
                min_step=ls_min_step,
            )
        else:
            step = step_size

        x = x + step * direction
        hist.append(f, gnorm, step, time.perf_counter() - t0)

    return OptimizeResult(x=x, history=hist, n_iter=max_iter, converged=False, message="Reached max_iter")
