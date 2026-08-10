"""Utilities for reproducibility."""

from __future__ import annotations

import random

import numpy as np


def set_seed(seed: int) -> None:
    """Set global random seeds for reproducible experiments."""
    random.seed(seed)
    np.random.seed(seed)
