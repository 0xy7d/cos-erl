#!/usr/bin/env python3
"""Describe context/outcome associations by environment, condition and chosen operator.

This is an observational audit, not a test of predictive or causal feature utility.
Physical run paths are deduplicated and conflicting run identities are rejected.
"""

import argparse
import json
import math
from collections import defaultdict
from itertools import chain
from pathlib import Path

import numpy as np

FEATURES = ("parent_fitness_rank", "parent_action_novelty", "population_median_progress")
OPERATORS = ("mutation", "critic")
REPO_ROOT = Path(__file__).resolve().parents[1]
METHODOLOGY = """## Methodology

- Each physical run directory is counted once, including across manifests. Distinct
  directories with the same environment/mode/features/shuffle/budget/root-seed identity
  are rejected, not treated as independent replicates. This includes separately rerun
  baseline/ablation copies; choose the intended manifest rather than combining them.
  Missing or corrupt inputs fail
  explicitly. Relative outputs support the launcher's repository-relative convention
  and manifest-relative paths; ambiguous existing paths are rejected.
- Results are separated by environment, declared condition, mode, ordered feature set,
  shuffle setting, training budget and chosen operator. Fixed rules and adaptive
  policies are not pooled. Run counts and unique root-seed counts are reported
  separately. Reusing a root seed across conditions does not add independent seeds.
  Historical seed labels alone do not validate independent random streams or paired
  comparisons; these counts do not certify the historical seed architecture.
- Rank and novelty associations use offspring within each run and chosen operator.
  Progress uses one observation per generation in which that operator was selected,
  paired with its current-generation mean offspring improvement or beats-best rate.
  Its feature mean and spread also give each such generation equal weight. This is
  current-generation association, not lagged prediction of the next generation.
- Tables average within-run feature means, population standard deviations and valid
  Pearson correlations with equal run weight. Correlation annotations count contributing
  runs and unique root seeds, not offspring. No confidence intervals or significance
  tests are inferred from dependent offspring or repeated conditions. `--` means no
  valid estimate: empty data, fewer than three observations, constant values, or an
  unavailable best-parent reference. Best-parent units count available references,
  not independent replicates.
- Improvement is offspring return minus its paired sampled parent's return. A
  beats-best outcome requires a logged `generation_best_parent_return`. The maximum
  sampled-parent return cannot recover the population best because tournaments can
  miss it. `metrics.jsonl`'s `reported_training_return` is the champion over parents
  and children, not the best parent. Neither that champion nor an unanchored historical
  `beats_best_parent` flag is substituted for a missing best-parent reference.
"""
LIMITS = """## Interpretation and limits

These are descriptive chosen-arm associations, not causal effects or validated
predictions. Adaptive operator selection, changing policies and shared generation
conditions can confound them. A negative Pearson coefficient neither makes a LinUCB
feature useless nor establishes an anti-predictive feature: LinUCB can learn signed,
arm-specific relationships, and its normalized/clipped reward differs from raw return
improvement. Regression to the mean is a possible explanation, not established by
these correlations. No held-out predictive-utility test is implemented here.

The progress feature compares population medians under reset seeds that change across
generations. The novelty probe uses states from the first parent's single trajectory,
frozen for the run. The original fixed-validation-panel and alternative probe-coverage
experiments remain unimplemented. This audit does not redesign features or implement
those prototypes.
"""


def _corr(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if len(a) != len(b):
        raise ValueError("correlation inputs have different lengths")
    if not np.all(np.isfinite(a)) or not np.all(np.isfinite(b)):
        raise ValueError("correlation inputs must be finite")
    if len(a) < 3 or np.all(a == a[0]) or np.all(b == b[0]):
        return None
    # Scale before centering to avoid overflow for large, finite inputs.
    a = a / max(float(np.max(np.abs(a))), 1.0)
    b = b / max(float(np.max(np.abs(b))), 1.0)
    a -= a.mean()
    b -= b.mean()
    scale = float(np.linalg.norm(a) * np.linalg.norm(b))
    if scale == 0:
        return None
    return float(np.clip(np.dot(a, b) / scale, -1.0, 1.0))


def _json(path):
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc


def _jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{number}: expected an object")
        rows.append(row)
    return rows


def _number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"expected a finite number, got {value!r}")
    return float(value)


def _output_path(output, manifest):
    if not isinstance(output, str) or not output:
        raise ValueError(f"{manifest}: output must be a nonempty path string")
    path = Path(output).expanduser()
    if path.is_absolute():
        candidates = {path.resolve()} if path.is_dir() else set()
    else:
        roots = (REPO_ROOT, Path.cwd(), *manifest.parents)
        candidates = {(root / path).resolve() for root in roots if (root / path).is_dir()}
    if not candidates:
        raise FileNotFoundError(f"{manifest}: output directory not found: {output}")
    if len(candidates) != 1:
        raise ValueError(f"{manifest}: ambiguous output {output!r}: {sorted(map(str, candidates))}")
    return candidates.pop()


def load_runs(manifest_path):
    manifest_path = Path(manifest_path).resolve()
    entries = _json(manifest_path)
    if not isinstance(entries, list):
        raise ValueError(f"{manifest_path}: expected a list of runs")
    runs = []
    for entry in entries:
        if not isinstance(entry, dict) or "error" in entry:
            raise ValueError(f"{manifest_path}: invalid or failed run entry: {entry!r}")
        try:
            run = _output_path(entry["output"], manifest_path)
            if not isinstance(entry["condition"], str) or not entry["condition"]:
                raise ValueError("condition must be a nonempty string")
            runs.append((run, entry))
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{manifest_path}: {exc}") from exc
    return runs


def _feature_stats(x, delta, beats_best, unit):
    available = [i for i, value in enumerate(beats_best) if value is not None]
    return {
        "unit": unit,
        "n": len(x),
        "mean": float(np.mean(x)) if x else None,
        "std": float(np.std(x)) if x else None,
        "r_delta": _corr(x, delta),
        "n_beats_best": len(available),
        "r_beats_best": _corr([x[i] for i in available],
                              [beats_best[i] for i in available]),
    }


def per_run_stats(run_dir):
    run_dir = Path(run_dir)
    offspring_path = run_dir / "offspring.jsonl"
    rows = _jsonl(offspring_path)
    metrics = _jsonl(run_dir / "metrics.jsonl")
    by_gen = defaultdict(list)
    gen_best = {}
    try:
        # Only an explicitly logged best-parent reference is valid, in either log.
        for row in chain(metrics, rows):
            generation = row["generation"]
            if isinstance(generation, bool) or not isinstance(generation, int):
                raise ValueError("generation must be an integer")
            if "generation_best_parent_return" in row:
                best = _number(row["generation_best_parent_return"])
                if generation in gen_best and gen_best[generation] != best:
                    raise ValueError(f"inconsistent best-parent return in generation {generation}")
                gen_best[generation] = best
        for row in rows:
            generation = row["generation"]
            if row["operator"] not in OPERATORS:
                raise ValueError(f"unknown operator {row['operator']!r}")
            row["parent_return"] = _number(row["parent_return"])
            row["offspring_return"] = _number(row["offspring_return"])
            row["_delta"] = _number(row["offspring_return"] - row["parent_return"])
            for feature in FEATURES:
                row["context"][feature] = _number(row["context"][feature])
            best = gen_best.get(generation)
            if best is not None and row["parent_return"] > best:
                raise ValueError(f"sampled parent exceeds logged best in generation {generation}")
            row["_beats_best"] = row["offspring_return"] > best if best is not None else None
            by_gen[generation].append(row)
        for generation, events in by_gen.items():
            if len({e["context"][FEATURES[2]] for e in events}) != 1:
                raise ValueError(f"progress is not constant within generation {generation}")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{run_dir}: invalid audit data: {exc}") from exc

    stats = {"operators": {}, "n_generations": len(by_gen),
             "n_best_parent_rows": sum(r["_beats_best"] is not None for r in rows)}
    for operator in OPERATORS:
        events = [r for r in rows if r["operator"] == operator]
        delta = [r["_delta"] for r in events]
        beats = [r["_beats_best"] for r in events]
        operator_stats = {
            feature: _feature_stats([r["context"][feature] for r in events],
                                    delta, beats, "offspring")
            for feature in FEATURES[:2]
        }
        progress, gen_delta, gen_beats = [], [], []
        for generation_events in by_gen.values():
            selected = [r for r in generation_events if r["operator"] == operator]
            if not selected:
                continue
            progress.append(selected[0]["context"][FEATURES[2]])
            gen_delta.append(float(np.mean([r["_delta"] for r in selected])))
            available = [r["_beats_best"] for r in selected if r["_beats_best"] is not None]
            gen_beats.append(float(np.mean(available)) if available else None)
        operator_stats[FEATURES[2]] = _feature_stats(progress, gen_delta, gen_beats, "generations")
        stats["operators"][operator] = operator_stats
    return stats, len(rows)


def summarize(manifest_paths):
    grouped = defaultdict(list)
    seen_paths, identities = {}, {}
    for manifest in manifest_paths:
        for run, entry in load_runs(manifest):
            declaration = (entry.get("environment"), entry["condition"], entry.get("seed"))
            if run in seen_paths:
                if seen_paths[run] != declaration:
                    raise ValueError(f"{run}: conflicting manifest declarations")
                continue
            meta_path = run / "metadata.json"
            meta = _json(meta_path)
            try:
                environment, mode = meta["environment"], meta["mode"]
                features, shuffle = meta["features"], meta["shuffle_features"]
                budget, seed = meta["requested_train_frames"], meta["seed"]
                if not all(isinstance(v, str) and v for v in (environment, mode)):
                    raise ValueError("environment and mode must be nonempty strings")
                if not isinstance(features, list) or not all(isinstance(v, str) for v in features):
                    raise ValueError("features must be a list of strings")
                if not isinstance(shuffle, bool):
                    raise ValueError("shuffle_features must be boolean")
                if any(isinstance(v, bool) or not isinstance(v, int) for v in (budget, seed)):
                    raise ValueError("budget and root seed must be integers")
                if entry["environment"] != environment or entry["seed"] != seed:
                    raise ValueError("manifest environment/seed disagrees with metadata")
                identity = (environment, mode, tuple(features), shuffle, budget, seed)
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{meta_path}: invalid audit metadata: {exc}") from exc
            if identity in identities:
                raise ValueError(f"conflicting run identity {identity}: {identities[identity]} and {run}")
            identities[identity] = run
            seen_paths[run] = declaration
            stats, count = per_run_stats(run)
            condition = (entry["condition"], mode, tuple(features), shuffle, budget)
            grouped[(environment, condition)].append({
                "path": run, "seed": seed, "stats": stats, "n_offspring": count,
            })
    return grouped


def _mean_text(values):
    values = [value for value in values if value is not None]
    return f"{np.mean(values):.3f}" if values else "--"


def _correlation_text(runs, operator, feature, key):
    valid = [r for r in runs if r["stats"]["operators"][operator][feature][key] is not None]
    values = [r["stats"]["operators"][operator][feature][key] for r in valid]
    return f"{_mean_text(values)} (runs={len(valid)}; seeds={len({r['seed'] for r in valid})})"


def render_report(grouped, manifests=()):
    runs = [run for group in grouped.values() for run in group]
    lines = ["# CONTEXT_AUDIT", "", METHODOLOGY.strip(), "",
             f"Total: {len(runs)} physical runs; {len({r['seed'] for r in runs})} unique root seeds.", ""]
    if manifests:
        lines.extend(["Input manifests: " + ", ".join(f"`{p}`" for p in manifests), ""])
    for (environment, condition), condition_runs in sorted(grouped.items()):
        label, mode, features, shuffle, budget = condition
        lines.extend([
            f"## {environment} / {label}", "",
            f"Mode: `{mode}`; features: `{', '.join(features)}`; shuffle: `{shuffle}`; "
            f"requested training frames: {budget}.", "",
            f"{len(condition_runs)} physical runs; "
            f"{len({r['seed'] for r in condition_runs})} unique root seeds; "
            f"{sum(r['n_offspring'] for r in condition_runs)} offspring; "
            f"{sum(r['stats']['n_generations'] for r in condition_runs)} run-generations; "
            f"{sum(r['stats']['n_best_parent_rows'] for r in condition_runs)} offspring "
            "with a logged best-parent reference.", "",
        ])
        for operator in OPERATORS:
            lines.extend([
                f"### Chosen operator: {operator}", "",
                "| Feature | Unit | Units | Best-parent units | Mean | Within-run std | r(delta) | r(beats_best) |",
                "|---|---|---|---|---|---|---|---|",
            ])
            for feature in FEATURES:
                values = [r["stats"]["operators"][operator][feature] for r in condition_runs]
                lines.append(
                    f"| `{feature}` | {values[0]['unit']} | {sum(v['n'] for v in values)} | "
                    f"{sum(v['n_beats_best'] for v in values)} | "
                    f"{_mean_text([v['mean'] for v in values])} | "
                    f"{_mean_text([v['std'] for v in values])} | "
                    f"{_correlation_text(condition_runs, operator, feature, 'r_delta')} | "
                    f"{_correlation_text(condition_runs, operator, feature, 'r_beats_best')} |")
            lines.append("")
    lines.extend([LIMITS.strip(), ""])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--report", type=Path, default=REPO_ROOT / "run/analysis/CONTEXT_AUDIT.md",
                        help="Markdown report path (default: run/analysis/CONTEXT_AUDIT.md)")
    args = parser.parse_args(argv)
    try:
        grouped = summarize(args.manifests)
        report = render_report(grouped, args.manifests)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(report)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(report, end="")
    print(f"\nReport written: {args.report}")


if __name__ == "__main__":
    main()
