#!/usr/bin/env python3
"""Generate REPRODUCIBILITY_REPORT.md with paired, seed-level comparisons.

For each environment, each condition is compared against the full-context LinUCB
(`linucb_full`) on the SAME root seeds: mean/median/IQM/CI, paired difference with a
paired bootstrap CI, and a paired Cohen's d. The thesis's mean-checkpoint-return is the
primary outcome; final-checkpoint return is secondary.

Usage:
  python analysis/final_report.py run/baselines/manifest.json \
      run/context_free/manifest.json \
      --out run/analysis/reproducibility.csv
"""

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation import metrics, statistics

REFERENCE = "linucb_full"
REQUIRED = ("metadata.json", "metrics.jsonl", "offspring.jsonl", "selector.json",
            "final_weights.pt", "probe_states.npy")


def _output_path(manifest, value):
    path = Path(value)
    candidates = [path, ROOT / path, manifest.parent / path]
    candidates.extend(parent / path for parent in manifest.parents)
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    raise ValueError(f"Run directory not found: {value} ({manifest})")


def load(manifest_paths):
    """Read each physical run once, retaining condition and budget boundaries."""
    groups = defaultdict(lambda: defaultdict(dict))
    paths = {}
    for manifest in map(Path, manifest_paths):
        entries = json.loads(manifest.read_text())
        if not isinstance(entries, list):
            raise ValueError(f"Expected manifest array: {manifest}")
        for entry in entries:
            if "error" in entry:
                raise ValueError(f"Failed run in {manifest}: {entry['error']}")
            out = _output_path(manifest, entry["output"])
            identity = (entry["environment"], entry["condition"], entry["seed"])
            if out in paths:
                if paths[out] != identity:
                    raise ValueError(f"Conflicting manifest identities: {out}")
                continue
            if not all((out / name).is_file() for name in REQUIRED):
                raise ValueError(f"Incomplete run: {out}")
            meta = json.loads((out / "metadata.json").read_text())
            if (meta["environment"], meta["seed"]) != (identity[0], identity[2]):
                raise ValueError(f"Metadata identity mismatch: {out}")
            rows = metrics.load_jsonl(out / "metrics.jsonl")
            planned = meta["planned_generations"]
            budget = meta["requested_train_frames"]
            if not rows or planned <= 0 or len(rows) != planned:
                raise ValueError(f"Incomplete checkpoints: {out}")
            if [r["generation"] for r in rows] != list(range(1, planned + 1)):
                raise ValueError(f"Invalid checkpoint order: {out}")
            if rows[-1]["train_frames"] != budget or rows[-1]["gradient_updates"] != budget:
                raise ValueError(f"Training budget mismatch: {out}")
            values = metrics.checkpoint_returns(rows)
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite evaluation return: {out}")
            for row in rows:
                episodes = row["evaluation_episode_returns"]
                if (len(episodes) != meta["evaluation_episodes_per_generation"]
                        or not np.isfinite(episodes).all()
                        or not np.isclose(np.mean(episodes), row["evaluation_return"],
                                          rtol=0, atol=1e-9)):
                    raise ValueError(f"Invalid evaluation episodes: {out}")
            group = groups[(identity[0], budget)][identity[1]]
            if identity[2] in group:
                raise ValueError(f"Conflicting duplicate seed: {identity}, budget={budget}")
            group[identity[2]] = {
                "primary": float(values.mean()), "final": float(values[-1]),
                "meta": meta, "path": out,
            }
            paths[out] = identity
    if not groups:
        raise ValueError("No completed runs in the supplied manifests")
    return groups


def _reference(conditions, requested):
    if requested in conditions:
        return requested
    if requested == REFERENCE:
        matches = []
        for condition, seeds in conditions.items():
            if all(run["meta"]["mode"] == "linucb"
                   and run["meta"].get("features") == ["intercept", "parent_fitness_rank",
                       "parent_action_novelty", "population_median_progress"]
                   and not run["meta"].get("shuffle_features", False)
                   for run in seeds.values()):
                matches.append(condition)
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"Missing or ambiguous reference {requested}")


def report(groups, reference=REFERENCE):
    lines = ["# REPRODUCIBILITY_REPORT", "",
             "Descriptive results from supplied runs, not proof of thesis recreation. "
             "Primary outcome: mean of post-generation checkpoint returns. Final return "
             "is secondary. Bootstrap intervals resample training seeds, not episodes. "
             "Each comparison uses shared root seeds within the same environment and budget. "
             "Unpaired seeds remain in condition summaries; paired_n and paired_seeds show "
             "the comparison subset. Missing conditions/seeds not present in manifests cannot "
             "be detected; this is not a completed-grid certificate. Cohen's dz is undefined "
             "for one pair or constant paired differences. No multiple-comparison correction "
             "or cross-environment raw-return pooling is applied. Stream independence and "
             "implementation provenance are not established by this report; historical runs "
             "using the retired seed schedule remain exploratory, not confirmatory evidence.", ""]
    output = []
    for (env, budget), conditions in sorted(groups.items()):
        ref_name = _reference(conditions, reference)
        ref = conditions[ref_name]
        lines.extend([f"## {env}, {budget:,} training frames", "",
                      f"Reference: `{ref_name}`. Differences are condition minus reference.", "",
                      "| Condition | n | Primary mean | IQM | 95% CI | Final mean | Paired n | Paired difference [95% CI] | dz |",
                      "|---|---|---|---|---|---|---|---|---|"])
        for condition, seeds in sorted(conditions.items()):
            summary = statistics.summarize_seeds([r["primary"] for r in seeds.values()])
            final_mean = float(np.mean([r["final"] for r in seeds.values()]))
            shared = sorted(seeds.keys() & ref.keys()) if condition != ref_name else []
            paired = statistics.paired_difference(
                [seeds[s]["primary"] for s in shared],
                [ref[s]["primary"] for s in shared]) if shared else None
            comparison, effect = "--", "--"
            if paired:
                comparison = (f"{paired['mean_diff']:.3f} "
                              f"[{paired['ci_low']:.3f}, {paired['ci_high']:.3f}]")
                if paired["paired_cohens_d"] is not None:
                    effect = f"{paired['paired_cohens_d']:.3f}"
            lines.append(
                f"| {condition} | {summary['n']} | {summary['mean']:.3f} | "
                f"{summary['iqm']:.3f} | [{summary['ci_low']:.3f}, {summary['ci_high']:.3f}] | "
                f"{final_mean:.3f} | {len(shared)} | {comparison} | {effect} |")
            output.append({
                "environment": env, "training_frames": budget, "condition": condition,
                "n": summary["n"], "primary_mean": summary["mean"],
                "primary_median": summary["median"], "primary_iqm": summary["iqm"],
                "primary_ci_low": summary["ci_low"], "primary_ci_high": summary["ci_high"],
                "final_mean": final_mean, "reference": ref_name, "paired_n": len(shared),
                "paired_seeds": ";".join(map(str, shared)),
                "paired_mean_diff": paired["mean_diff"] if paired else None,
                "paired_ci_low": paired["ci_low"] if paired else None,
                "paired_ci_high": paired["ci_high"] if paired else None,
                "paired_cohens_d": paired["paired_cohens_d"] if paired else None,
            })
        lines.append("")
    return "\n".join(lines) + "\n", output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "run/analysis/reproducibility.csv")
    parser.add_argument("--report", type=Path, default=ROOT / "run/analysis/REPRODUCIBILITY_REPORT.md")
    parser.add_argument("--reference", default=REFERENCE)
    args = parser.parse_args()
    try:
        text, rows = report(load(args.manifests), args.reference)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Report failed: {exc}\n")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text)
    print(text, end="")
    print(f"Written: {args.report}, {args.out}")


if __name__ == "__main__":
    main()
