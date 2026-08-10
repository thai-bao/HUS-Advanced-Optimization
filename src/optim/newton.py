"""Newton optimizer."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from src.optim.line_search import armijo_backtracking
from src.optim.types import History, OptimizeResult


def newton_method(
    x0: np.ndarray,
    value_fn: Callable[[np.ndarray], float],
    grad_fn: Callable[[np.ndarray], np.ndarray],
    hess_fn: Callable[[np.ndarray], np.ndarray],
    max_iter: int = 50,
    tol: float = 1.0e-10,
    step_size: float = 1.0,
    line_search: str = "fixed",
    ls_alpha: float = 0.25,
    ls_beta: float = 0.5,
    ls_min_step: float = 1.0e-12,
    damping: float = 1.0e-10,
) -> OptimizeResult:
    """Run Newton's method with optional Armijo backtracking."""
    x = x0.copy()
    hist = History()
    t0 = time.perf_counter()

    for it in range(1, max_iter + 1):
        grad = grad_fn(x)
        grad_vec = grad.reshape(-1)
        gnorm = float(np.linalg.norm(grad_vec))
        f = float(value_fn(x))

        if gnorm <= tol:
            hist.append(f, gnorm, 0.0, time.perf_counter() - t0)
            return OptimizeResult(x=x, history=hist, n_iter=it - 1, converged=True, message="Converged")

        h = hess_fn(x)
        h = h + damping * np.eye(h.shape[0])
        try:
            direction_vec = np.linalg.solve(h, -grad_vec)
        except np.linalg.LinAlgError:
            direction_vec = -np.linalg.pinv(h) @ grad_vec

        direction = direction_vec.reshape(x.shape)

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
