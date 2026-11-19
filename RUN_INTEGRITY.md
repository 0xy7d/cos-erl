# RUN_INTEGRITY

Launcher guards (`experiments/launch.py`) verified against every configured grid. New experiments use `runs_seedplan_v2/`, never the historical `runs/`.

## Grid uniqueness

| Config | Cells | Unique paths | Unique identities |
|---|---|---|---|
| baselines | 120 | PASS | PASS |
| context_free | 60 | PASS | PASS |
| ablations | 180 | PASS | PASS |
| intervention | 75 | PASS | PASS |
| budgets | 40 | PASS | PASS |

## Completion and resume semantics

- A run with only part of its outputs is incomplete: detects as `False`.
- A run with all six required outputs is complete: detects as `True`.
- `run_one` re-runs any incomplete directory (truncating its JSONL logs) and skips only complete ones, so an interrupted run resumes without corruption.
- The manifest is written atomically (temp file + `os.replace`).
- Failures are appended to `failures.jsonl` and never enter the manifest, so they stay visible and are retried on the next launch.

## RESULT: PASS
