"""Proximal Gradient (ISTA) for linear regression with L1 regularization."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from src.optim.line_search import armijo_backtracking
from src.optim.types import History, OptimizeResult


def _soft_threshold(x: np.ndarray, thresh: float, keep_first_zero: bool = True) -> np.ndarray:
    z = np.sign(x) * np.maximum(np.abs(x) - thresh, 0.0)
    if keep_first_zero:
        z[0] = x[0]
    return z


def ista(
    x0: np.ndarray,
    smooth_value_fn: Callable[[np.ndarray], float],
    smooth_grad_fn: Callable[[np.ndarray], np.ndarray],
    l1_reg: float,
    max_iter: int = 300,
    tol: float = 1.0e-8,
    step_size: float = 0.1,
    line_search: str = "fixed",
    ls_alpha: float = 0.25,
    ls_beta: float = 0.5,
    ls_min_step: float = 1.0e-12,
) -> OptimizeResult:
    """Run ISTA on objective f(x) + lambda * ||x_except_bias||_1."""
    x = x0.copy()
    hist = History()
    t0 = time.perf_counter()

    def full_value(z: np.ndarray) -> float:
        return smooth_value_fn(z) + l1_reg * float(np.abs(z[1:]).sum())

    for it in range(1, max_iter + 1):
        grad = smooth_grad_fn(x)
        gnorm = float(np.linalg.norm(grad))
        f = float(full_value(x))

        if gnorm <= tol:
            hist.append(f, gnorm, 0.0, time.perf_counter() - t0)
            return OptimizeResult(x=x, history=hist, n_iter=it - 1, converged=True, message="Converged")

        if line_search == "backtracking":
            step = armijo_backtracking(
                x=x,
                direction=-grad,
                value_fn=smooth_value_fn,
                grad=grad,
                init_step=step_size,
                alpha=ls_alpha,
                beta=ls_beta,
                min_step=ls_min_step,
            )
        else:
            step = step_size

        x = _soft_threshold(x - step * grad, step * l1_reg)
        hist.append(f, gnorm, step, time.perf_counter() - t0)

    return OptimizeResult(x=x, history=hist, n_iter=max_iter, converged=False, message="Reached max_iter")
