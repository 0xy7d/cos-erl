#!/usr/bin/env python3
"""Summarise a launch manifest: per-condition tables, curves and scatter plots.

Example:
  python examples/analyze_results.py run/baselines/manifest.json --out run/analysis/baselines
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import numpy as np

from evaluation import metrics, plots, statistics


def group_by_environment(manifest):
    grouped = {}
    for entry in manifest:
        env = grouped.setdefault(entry["environment"], {})
        cond = env.setdefault(entry["condition"], {})
        cond[entry["seed"]] = Path(entry["output"])
    return grouped


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[1] / "run/analysis")
    p.add_argument("--operator", default="critic", help="operator for the allocation plot")
    a = p.parse_args()

    manifest = json.loads(a.manifest.read_text())
    a.out.mkdir(parents=True, exist_ok=True)

    for env, conditions in group_by_environment(manifest).items():
        curves, finals, offspring = {}, {}, {}
        print(f"\n== {env} ==")
        for cond, seeds in conditions.items():
            primaries, finals_list = [], []
            curves[cond], offspring[cond] = [], []
            for seed, out in seeds.items():
                run = metrics.load_run(out)
                curves[cond].append(metrics.checkpoint_returns(run["metrics"]))
                primaries.append(metrics.primary_score(run["metrics"]))
                finals_list.append(metrics.final_score(run["metrics"]))
                offspring[cond].append(run["offspring"])
            finals[cond] = np.asarray(finals_list, dtype=np.float64)
            prim = statistics.summarize_seeds(primaries)
            fin = statistics.summarize_seeds(finals_list)
            print(f"  {cond:<22} primary {prim['mean']:>10.2f} "
                  f"[{prim['ci_low']:.2f}, {prim['ci_high']:.2f}]   "
                  f"final {fin['mean']:>10.2f}  (n={fin['n']})")

        ax = plots.learning_curves(curves)
        ax.set_title(env)
        ax.figure.savefig(a.out / f"{env}_curves.png", bbox_inches="tight")
        plt.close(ax.figure)

        ax = plots.final_returns(finals)
        ax.set_title(env)
        ax.figure.savefig(a.out / f"{env}_finals.png", bbox_inches="tight")
        plt.close(ax.figure)

        ax = plots.operator_allocation(offspring, operator=a.operator)
        ax.set_title(env)
        ax.figure.savefig(a.out / f"{env}_allocation.png", bbox_inches="tight")
        plt.close(ax.figure)

    print(f"\nPlots written to {a.out}/")


if __name__ == "__main__":
    main()
