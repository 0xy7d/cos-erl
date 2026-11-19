#!/usr/bin/env bash
# Run the COS-ERL study end to end. Resumable: re-run to continue where each config
# stopped (finished runs are skipped via runs/*/manifest.json).
#
# Usage:
#   ./run.sh               # all configs, 6 parallel jobs
#   JOBS=4 ./run.sh        # fewer or more parallel jobs
#   ./run.sh budgets       # only one named config (baselines, context_free, ...)
#
# Prevent sleep on macOS during a long run:
#   caffeinate -dimsu ./run.sh
# Or detach so closing the terminal does not kill it:
#   nohup caffeinate -dimsu ./run.sh > run.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-../.venv/bin/python}"
JOBS="${JOBS:-6}"

ALL=(baselines context_free ablations intervention budgets)
CONFIGS=("${@:-${ALL[@]}}")

for name in "${CONFIGS[@]}"; do
  echo "=== $name ($JOBS jobs) ==="
  "$PY" experiments/launch.py "experiments/configs/$name.yaml" --jobs "$JOBS"
  "$PY" examples/analyze_results.py "runs/$name/manifest.json" --out "analysis/$name"
  echo
done

echo "Done. Plots in analysis/ and manifests in runs/*/manifest.json"
