"""Common dataclasses and protocols for optimization."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np


@dataclass
class History:
    """Track optimization progress."""

    objective: List[float] = field(default_factory=list)
    grad_norm: List[float] = field(default_factory=list)
    step_size: List[float] = field(default_factory=list)
    elapsed_time: List[float] = field(default_factory=list)

    def append(self, obj: float, gnorm: float, step: float, elapsed: float) -> None:
        self.objective.append(float(obj))
        self.grad_norm.append(float(gnorm))
        self.step_size.append(float(step))
        self.elapsed_time.append(float(elapsed))


@dataclass
class OptimizeResult:
    """Optimization result payload."""

    x: np.ndarray
    history: History
    n_iter: int
    converged: bool
    message: str
    extra: Dict[str, float] = field(default_factory=dict)
