"""Matplotlib plots: learning curves, final-return scatter, operator allocations."""

import matplotlib.pyplot as plt
import numpy as np

from . import metrics


def learning_curves(curves, ax=None, figsize=(7, 4), ci=0.95):
    """Plot mean per-seed learning curves with a normal-approximation CI band.

    ``curves`` is ``{label: list_of_seed_arrays}``; each seed array is the sequence of
    per-generation evaluation returns.
    """
    ax = ax if ax is not None else plt.subplots(figsize=figsize)[1]
    z = 1.96 if ci == 0.95 else 1.0
    for label, seed_curves in curves.items():
        mat = np.array(seed_curves, dtype=np.float64)
        x = np.arange(1, mat.shape[1] + 1)
        mean = mat.mean(axis=0)
        ax.plot(x, mean, label=label)
        if mat.shape[0] > 1:
            sem = mat.std(axis=0, ddof=1) / np.sqrt(mat.shape[0])
            ax.fill_between(x, mean - z * sem, mean + z * sem, alpha=0.2)
    ax.set_xlabel("Generation")
    ax.set_ylabel("Evaluation return")
    ax.legend()
    return ax


def final_returns(values_by_condition, ax=None, figsize=(6, 4)):
    """Scatter of per-seed final returns with a mean marker per condition.

    ``values_by_condition`` is ``{label: 1-D array_of_seed_values}``.
    """
    ax = ax if ax is not None else plt.subplots(figsize=figsize)[1]
    labels = list(values_by_condition)
    positions = np.arange(len(labels))
    for pos, label in zip(positions, labels):
        data = np.asarray(values_by_condition[label], dtype=np.float64)
        ax.scatter(np.full(len(data), pos), data, s=20, alpha=0.7)
        ax.scatter([pos], [data.mean()], s=90, color="black", zorder=3)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Final evaluation return")
    return ax


def operator_allocation(offspring_by_condition, operator="critic", ax=None, figsize=(6, 4)):
    """Bar chart of the mean fraction of offspring assigned ``operator`` per condition.

    ``offspring_by_condition`` is ``{label: list_of_run_offspring_row_lists}``.
    """
    ax = ax if ax is not None else plt.subplots(figsize=figsize)[1]
    labels = list(offspring_by_condition)
    shares = [
        [metrics.operator_share(rows, operator) for rows in offspring_by_condition[label]]
        for label in labels]
    ax.bar(labels, [np.mean(s) for s in shares])
    ax.set_ylabel(f"Fraction assigned {operator}")
    ax.tick_params(axis="x", rotation=30)
    return ax
