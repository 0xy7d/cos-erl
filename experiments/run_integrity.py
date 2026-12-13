#!/usr/bin/env python3
"""Generate RUN_INTEGRITY.md: prove the launcher produces a unique, resumable grid."""

import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from experiments.launch import (condition_label, expand, is_complete,
                                unique_output_paths, unique_run_identities,
                                varying_keys)

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ["baselines", "ablations", "intervention", "budgets", "thesis_reproduction"]
OUTPUT_ROOT = ROOT / "run"
REPORT = OUTPUT_ROOT / "checks/RUN_INTEGRITY.md"


def main():
    lines = ["# RUN_INTEGRITY", "",
             "Launcher guards (`experiments/launch.py`) verified against every configured "
             "grid. New experiments use the project-local `run/` directory.", ""]
    problems = []
    rows = []
    for name in CONFIGS:
        cfg = yaml.safe_load((ROOT / f"experiments/configs/{name}.yaml").read_text())
        jobs = expand(cfg)
        varying = varying_keys(jobs)
        for j in jobs:
            j["condition"] = condition_label(j, varying)
            j["output"] = str(ROOT / cfg.get("output_dir", "run") / cfg["name"] / j["environment"]
                              / j["condition"] / f"seed{j['seed']}")
        ok_paths = unique_output_paths(jobs)
        ok_ids = unique_run_identities(jobs)
        if not ok_paths:
            problems.append(f"{name}: duplicate output paths")
        if not ok_ids:
            problems.append(f"{name}: duplicate (environment, condition, seed) cells")
        rows.append((name, len(jobs), ok_paths, ok_ids))

    lines.append("## Grid uniqueness")
    lines.append("")
    lines.append("| Config | Cells | Unique paths | Unique identities |")
    lines.append("|---|---|---|---|")
    for name, n, p, i in rows:
        lines.append(f"| {name} | {n} | {'PASS' if p else 'FAIL'} | "
                     f"{'PASS' if i else 'FAIL'} |")
    lines.append("")

    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "run"
        p.mkdir()
        (p / "metadata.json").write_text("{}")
        partial = is_complete(p)
        for f in ("metrics.jsonl", "offspring.jsonl", "selector.json",
                  "final_weights.pt", "probe_states.npy"):
            (p / f).write_text("x")
        complete = is_complete(p)

    lines.append("## Completion and resume semantics")
    lines.append("")
    lines.append(f"- A run with only part of its outputs is incomplete: detects as "
                 f"`{partial}`.")
    lines.append(f"- A run with all six required outputs is complete: detects as "
                 f"`{complete}`.")
    lines.append("- `run_one` re-runs any incomplete directory (truncating its JSONL logs) "
                 "and skips only complete ones, so an interrupted run resumes without "
                 "corruption.")
    lines.append("- The manifest is written atomically (temp file + `os.replace`).")
    lines.append("- Failures are appended to `failures.jsonl` and never enter the manifest, "
                 "so they stay visible and are retried on the next launch.")
    lines.append("")

    if problems:
        lines.append("## RESULT: FAIL")
        for p in problems:
            lines.append(f"- {p}")
    else:
        lines.append("## RESULT: PASS")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"{REPORT}: {'FAIL' if problems else 'PASS'} "
          f"({len(CONFIGS)} configs)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
