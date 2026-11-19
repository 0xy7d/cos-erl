#!/usr/bin/env python3
"""Preflight gate: prove the pipeline is on-track before launching any full grid.

Runs the unit suite, the seed audit, the run-integrity audit, and one fast end-to-end
smoke (Reacher, one generation) through the corrected seed manager. Exits non-zero
unless every step passes.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

STEPS = []


def step(name, fn):
    STEPS.append((name, fn))


def run(cmd):
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)


step("unit tests", lambda: run([PY, "-m", "pytest", "tests/", "-q"]))
step("seed audit", lambda: run([PY, "experiments/seed_audit.py"]))
step("run-integrity audit", lambda: run([PY, "experiments/run_integrity.py"]))


def smoke():
    sys.path.insert(0, str(ROOT))
    from algorithms import COSERL, ExperimentConfig
    from experiments.launch import is_complete

    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "smoke"
        cfg = ExperimentConfig(environment="Reacher-v5", frames=1000, seed=57,
                               output=out, mode="linucb", device="cpu")
        result = COSERL(cfg).run()
        assert result["train_frames"] == 1000, result
        assert is_complete(out), "smoke output not complete"
    return result


step("end-to-end smoke", smoke)


def main():
    failures = []
    for name, fn in STEPS:
        try:
            r = fn()
            if isinstance(r, subprocess.CompletedProcess):
                ok = r.returncode == 0
                detail = (r.stdout or r.stderr).strip().splitlines()[-1] if r.stdout or r.stderr else ""
            else:
                ok, detail = True, None
            status = "PASS" if ok else "FAIL"
            print(f"[{status}] {name}" + (f"  {detail}" if detail else ""))
            if not ok:
                failures.append(name)
                if isinstance(r, subprocess.CompletedProcess):
                    print((r.stdout or "") + (r.stderr or ""))
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")
            failures.append(name)

    print()
    if failures:
        print(f"GATE FAILED: {', '.join(failures)}")
        return 1
    print("GATE PASSED: safe to launch the experiment grid into runs_seedplan_v2/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
