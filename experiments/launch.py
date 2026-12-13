#!/usr/bin/env python3
"""Unified experiment launcher.

Expands a YAML grid (environments x seeds x conditions) and runs every cell through
the one audited COSERL loop, recording wall-clock time per run. Run from anywhere;
the script puts the package directory on the path itself.

Serial by default (each run already binds one CPU via --threads). Pass ``--jobs N``
to parallelise across seeds with independent processes. Completed runs are skipped on
re-run via the manifest, so the launcher resumes after a crash or power loss.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from algorithms import COSERL, ExperimentConfig, FEATURE_CONFIGS


def resolve_features(spec):
    if spec is None:
        return None
    if isinstance(spec, str):
        if spec not in FEATURE_CONFIGS:
            raise ValueError(f"Unknown feature config: {spec}")
        return list(FEATURE_CONFIGS[spec])
    return list(spec)


def _param_tag(key, value):
    return f"{key}={str(value).replace('.', 'p')}"


def condition_label(params, varying=()):
    parts = []
    if params["mode"] == "linucb":
        parts.append("linucb")
        if params.get("shuffle"):
            parts.append("shuffled")
        else:
            spec = params.get("features", "full")
            parts.append(spec if isinstance(spec, str) else "_".join(spec))
    else:
        parts.append(params["mode"])
    handled = {"mode", "features", "shuffle"}
    for key in sorted(varying):
        if key in handled:
            continue
        parts.append(_param_tag(key, params[key]))
    return "_".join(parts)


def varying_keys(jobs):
    """Keys whose values actually differ across grid cells (they distinguish runs and
    therefore belong in the output-directory label)."""
    ignore = {"environment", "seed", "output", "condition"}
    keys = sorted({k for j in jobs for k in j if k not in ignore})
    return {key for key in keys if len({repr(j.get(key)) for j in jobs}) > 1}


def build_config(params):
    return ExperimentConfig(
        environment=params["environment"],
        frames=int(params["frames"]),
        seed=int(params["seed"]),
        output=Path(params["output"]),
        mode=params["mode"],
        features=resolve_features(params.get("features")),
        shuffle=bool(params.get("shuffle", False)),
        alpha=float(params.get("alpha", 0.5)),
        lambda_reg=float(params.get("lambda_reg", 1.0)),
        mutation_strength=float(params.get("mutation_strength", 0.1)),
        mutation_probability=float(params.get("mutation_probability", 0.9)),
        critic_step=float(params.get("critic_step", 0.1)),
        threads=int(params.get("threads", 1)),
        device=params.get("device", "cpu"),
    )


REQUIRED_OUTPUTS = ("metadata.json", "metrics.jsonl", "offspring.jsonl",
                    "selector.json", "final_weights.pt", "probe_states.npy")


def is_complete(output):
    output = Path(output)
    return all((output / name).exists() for name in REQUIRED_OUTPUTS)


def write_manifest_atomic(manifest_path, manifest):
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, manifest_path)


def unique_output_paths(jobs):
    return len({p["output"] for p in jobs}) == len(jobs)


def unique_run_identities(entries):
    return len({(e["environment"], e["condition"], e["seed"]) for e in entries}) == len(entries)


def run_one(params):
    """Run one grid cell. Returns None if already completed, or a result dict."""
    out = Path(params["output"])
    # Skip only a run whose required outputs are all present. A half-written directory
    # (killed mid-run, or after sleep/power loss) is re-run from scratch: COSERL.run()
    # truncates its JSONL logs.
    if is_complete(out):
        return None
    base = {"environment": params["environment"], "condition": params["condition"],
            "seed": params["seed"], "output": str(out)}
    t0 = time.perf_counter()
    try:
        COSERL(build_config(params)).run()
    except Exception as exc:  # log and continue; a later re-run retries this cell
        base["error"] = f"{type(exc).__name__}: {exc}"
        base["wall_seconds"] = time.perf_counter() - t0
        return base
    base["wall_seconds"] = time.perf_counter() - t0
    return base


def record(manifest, manifest_path, failures_path, result, i, total, params):
    if result is None:
        print(f"[{i}/{total}] skip {params['environment']} {params['condition']} "
              f"seed={params['seed']} (already done)", flush=True)
    elif "error" in result:
        with failures_path.open("a") as f:
            f.write(json.dumps(result) + "\n")
        print(f"[{i}/{total}] FAIL {result['environment']} {result['condition']} "
              f"seed={result['seed']}: {result['error']}", flush=True)
    else:
        manifest.append(result)
        write_manifest_atomic(manifest_path, manifest)
        print(f"[{i}/{total}] done {result['environment']} {result['condition']} "
              f"seed={result['seed']} {result['wall_seconds']:.0f}s", flush=True)


def expand(cfg):
    defaults = cfg.get("defaults", {})
    jobs = []
    for env in cfg["environments"]:
        for seed in cfg["seeds"]:
            for cond in cfg["conditions"]:
                params = dict(defaults)
                params.update(cond)
                params["environment"] = env
                params["seed"] = int(seed)
                jobs.append(params)
    return jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--jobs", type=int, default=1, help="parallel processes (seeds)")
    parser.add_argument("--limit", type=int, default=0, help="max runs (0 = all)")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    jobs = expand(cfg)
    if args.limit:
        jobs = jobs[:args.limit]

    root = Path(__file__).resolve().parents[1] / cfg.get("output_dir", "run") / cfg["name"]
    root.mkdir(parents=True, exist_ok=True)
    varying = varying_keys(jobs)
    for params in jobs:
        label = condition_label(params, varying)
        params["condition"] = label
        params["output"] = str(root / params["environment"] / label / f"seed{params['seed']}")

    if not unique_output_paths(jobs):
        raise RuntimeError("grid produces duplicate output paths")
    if not unique_run_identities(jobs):
        raise RuntimeError("grid contains duplicate (environment, condition, seed) cells")

    manifest_path = root / "manifest.json"
    failures_path = root / "failures.jsonl"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else []
    if not unique_run_identities(manifest):
        raise RuntimeError("manifest contains duplicate run identities")
    done = {(m["environment"], m["condition"], m["seed"]) for m in manifest}
    todo = [j for j in jobs if (j["environment"], j["condition"], j["seed"]) not in done]

    print(f"{len(jobs)} jobs configured; {len(todo)} to run", flush=True)
    start = time.perf_counter()

    if args.jobs <= 1:
        for i, params in enumerate(todo, 1):
            record(manifest, manifest_path, failures_path, run_one(params), i, len(todo), params)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        with ProcessPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(run_one, p): p for p in todo}
            for i, future in enumerate(as_completed(futures), 1):
                params = futures[future]
                record(manifest, manifest_path, failures_path, future.result(),
                       i, len(todo), params)

    print(f"Done: {len(manifest)} runs in {time.perf_counter() - start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
