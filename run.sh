#!/usr/bin/env bash
# Run the fresh baseline by default; finished runs are skipped on restart.
# Usage: ./run.sh | JOBS=2 ./run.sh | ./run.sh ablations budgets
# Manifests and reports stay under the project-local run/<config>/ directory.
set -euo pipefail
cd "$(dirname "$0")"

PY="${PY:-../.venv/bin/python}"
JOBS="${JOBS:-4}"

CONFIGS=("$@")
if [ "${#CONFIGS[@]}" -eq 0 ]; then
  CONFIGS=(baselines)
fi

for name in "${CONFIGS[@]}"; do
  echo "=== $name ($JOBS jobs) ==="
  "$PY" experiments/launch.py "experiments/configs/$name.yaml" --jobs "$JOBS"
  "$PY" examples/analyze_results.py "run/$name/manifest.json" --out "run/$name/analysis"
  if [ "$name" = baselines ] || [ "$name" = budgets ]; then
    "$PY" analysis/final_report.py "run/$name/manifest.json" \
      --report "run/$name/analysis/reproducibility_report.md" \
      --out "run/$name/analysis/reproducibility.csv"
  fi
  echo
done

echo "Done. Manifests and analysis are in run/<config>/."
