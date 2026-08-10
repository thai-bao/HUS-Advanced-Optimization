"""Stochastic Gradient Descent optimizer."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

from src.optim.types import History, OptimizeResult


def stochastic_gradient_descent(
    x0: np.ndarray,
    value_fn: Callable[[np.ndarray], float],
    grad_batch_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    n_samples: int,
    max_epoch: int = 50,
    batch_size: int = 256,
    step_size: float = 0.05,
    decay: float = 0.0,
    tol: float = 1.0e-8,
    seed: int = 42,
) -> OptimizeResult:
    """Run mini-batch SGD with optional learning-rate decay."""
    rng = np.random.default_rng(seed)
    x = x0.copy()
    hist = History()
    t0 = time.perf_counter()

    updates = 0
    for epoch in range(1, max_epoch + 1):
        perm = rng.permutation(n_samples)
        batches = np.array_split(perm, max(1, n_samples // batch_size))

        for batch in batches:
            lr = step_size / (1.0 + decay * updates)
            grad = grad_batch_fn(x, batch)
            x = x - lr * grad
            updates += 1

        full_obj = float(value_fn(x))
        full_grad = grad_batch_fn(x, np.arange(n_samples))
        gnorm = float(np.linalg.norm(full_grad))
        hist.append(full_obj, gnorm, lr, time.perf_counter() - t0)

        if gnorm <= tol:
            return OptimizeResult(x=x, history=hist, n_iter=epoch, converged=True, message="Converged")

    return OptimizeResult(x=x, history=hist, n_iter=max_epoch, converged=False, message="Reached max_epoch")
