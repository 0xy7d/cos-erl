#!/usr/bin/env python3
"""Offspring-level diagnostics: immediate reward vs downstream evolutionary value.

For each run (and aggregated across seeds), compares mutation and critic guidance on
raw return improvement, beats-parent / beats-best-parent rates, champion rate, next-
generation parent-selection rate, clone rate, displacement, and selector reward.

Offspring are not independent replicates: the script aggregates within a run first,
then across root seeds.

Usage:
  python analysis/offspring_diagnostics.py runs_seedplan_v2/baselines/manifest.json
  python analysis/offspring_diagnostics.py <run_dir> [<run_dir> ...]
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OPERATORS = ("mutation", "critic")


def load_events(run_dir):
    rows = [json.loads(l) for l in (Path(run_dir) / "offspring.jsonl").read_text().splitlines()]

    # Add the next-generation parent-selection count for each offspring.
    by_gen = defaultdict(list)
    for e in rows:
        by_gen[e["generation"]].append(e)
    for g in list(by_gen):
        for e in by_gen[g]:
            nxt = by_gen.get(g + 1, [])
            e["_selected_next"] = sum(1 for ne in nxt if ne["parent_id"] == e["offspring_id"])
    return rows


def _pct(values, p):
    return float(np.percentile(values, p))


def operator_stats(events):
    out = {}
    for op in OPERATORS:
        es = [e for e in events if e["operator"] == op]
        if not es:
            continue
        delta = np.array([e["delta_return"] for e in es], dtype=np.float64)
        out[op] = {
            "n": len(es),
            "mean_delta_return": float(np.mean(delta)),
            "median_delta_return": float(np.median(delta)),
            "std_delta_return": float(np.std(delta, ddof=1)) if len(delta) > 1 else 0.0,
            "p90_delta_return": _pct(delta, 90),
            "p95_delta_return": _pct(delta, 95),
            "beats_parent_rate": float(np.mean([e["beats_parent"] for e in es])),
            "beats_best_parent_rate": float(np.mean([e["beats_best_parent"] for e in es])),
            "reported_champion_rate": float(np.mean([e["reported_champion"] for e in es])),
            "selected_parent_next_gen_any_rate":
                float(np.mean([e["_selected_next"] > 0 for e in es])),
            "selected_parent_next_gen_mean_count":
                float(np.mean([e["_selected_next"] for e in es])),
            "clone_rate": float(np.mean([e["is_clone"] for e in es])),
            "mean_parameter_displacement": float(np.mean([e["parameter_displacement_l2"] for e in es])),
            "mean_behavioural_shift": float(np.mean([e["probe_action_shift_rms"] for e in es])),
            "mean_selector_reward": float(np.mean([e["selector_reward"] for e in es])),
        }
    return out


def mean_stat(stat_list, key):
    vals = [s[key] for s in stat_list if key in s]
    return float(np.mean(vals)) if vals else None


def summarize_runs(run_dirs):
    """Group per-run operator stats by (environment, operator), aggregated across seeds."""
    by_env_op = defaultdict(list)
    for d in run_dirs:
        meta = json.loads((Path(d) / "metadata.json").read_text())
        stats = operator_stats(load_events(d))
        for op, s in stats.items():
            by_env_op[(meta["environment"], op)].append(s)
    return by_env_op


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--csv", type=Path, default=None, help="write an aggregate CSV here")
    args = ap.parse_args()

    run_dirs = []
    for inp in args.inputs:
        if inp.suffix == ".json" or inp.name == "manifest.json":
            manifest = json.loads(inp.read_text())
            for entry in manifest:
                if "error" not in entry:
                    run_dirs.append(Path(entry["output"]))
        elif inp.is_dir():
            run_dirs.append(inp)

    by_env_op = summarize_runs(run_dirs)
    keys = ("n", "mean_delta_return", "median_delta_return", "std_delta_return",
            "p90_delta_return", "p95_delta_return", "beats_parent_rate",
            "beats_best_parent_rate", "reported_champion_rate",
            "selected_parent_next_gen_any_rate", "selected_parent_next_gen_mean_count",
            "clone_rate", "mean_parameter_displacement", "mean_behavioural_shift",
            "mean_selector_reward")

    print(f"{'env/operator':<40} " + " ".join(f"{k:>10}" for k in keys))
    for (env, op), stats in sorted(by_env_op.items()):
        row = [f"{env}/{op}"]
        for k in keys:
            v = mean_stat(stats, k)
            row.append(f"{v:>10.3f}" if v is not None and abs(v) >= 100 else
                       (f"{v:>10.4f}" if v is not None else f"{'--':>10}"))
        print(" ".join(row))

    if args.csv:
        rows = []
        for (env, op), stats in sorted(by_env_op.items()):
            d = {"environment": env, "operator": op}
            for k in keys:
                d[k] = mean_stat(stats, k)
            rows.append(d)
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w") as f:
            colnames = ["environment", "operator"] + list(keys)
            f.write(",".join(colnames) + "\n")
            for d in rows:
                f.write(",".join("" if d.get(c) is None else f"{d[c]:.6g}" for c in colnames) + "\n")
        print(f"wrote {args.csv}")


if __name__ == "__main__":
    main()
