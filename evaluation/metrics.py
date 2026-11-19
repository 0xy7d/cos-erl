"""Load and reduce per-run artifacts produced by the algorithm loop."""

import json
from pathlib import Path

import numpy as np


def load_jsonl(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_run(output):
    output = Path(output)
    return {
        "metrics": load_jsonl(output / "metrics.jsonl"),
        "offspring": load_jsonl(output / "offspring.jsonl"),
        "selector": json.loads((output / "selector.json").read_text()),
        "metadata": json.loads((output / "metadata.json").read_text()),
    }


def checkpoint_returns(metrics_rows):
    """Per-generation evaluation return (the learning curve)."""
    return np.array([r["evaluation_return"] for r in metrics_rows], dtype=np.float64)


def primary_score(metrics_rows):
    """Mean checkpoint evaluation return across all post-generation checkpoints."""
    return float(np.mean(checkpoint_returns(metrics_rows)))


def final_score(metrics_rows):
    return float(metrics_rows[-1]["evaluation_return"])


def operator_share(offspring_rows, operator="critic"):
    total = len(offspring_rows)
    if total == 0:
        return 0.0
    return sum(1 for r in offspring_rows if r["operator"] == operator) / total
