"""Plot helpers for convergence curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def plot_histories(
    histories: dict[str, list[float]],
    ylabel: str,
    title: str,
    save_path: str,
    logy: bool = False,
) -> None:
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    for name, values in histories.items():
        if len(values) == 0:
            continue
        xs = list(range(1, len(values) + 1))
        plt.plot(xs, values, label=name)

    plt.xlabel("Iteration / Epoch")
    plt.ylabel(ylabel)
    plt.title(title)
    if logy:
        plt.yscale("log")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()
