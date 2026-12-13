"""Consumer-visible statistics and report regressions, isolated from saved research data."""

import csv
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.final_report import REQUIRED, load, report
from evaluation.statistics import bootstrap_ci, iqm, paired_difference

FEATURES = ["intercept", "parent_fitness_rank", "parent_action_novelty",
            "population_median_progress"]


def make_run(tmp_path, condition, seed, values, budget=2000, suffix=""):
    path = tmp_path / f"{condition}-{seed}-{budget}{suffix}"
    path.mkdir()
    for name in REQUIRED:
        (path / name).touch()
    meta = {"environment": "Reacher-v5", "seed": seed,
            "mode": "linucb" if condition.startswith("linucb") else "mutation",
            "features": FEATURES, "shuffle_features": False,
            "planned_generations": len(values), "requested_train_frames": budget,
            "evaluation_episodes_per_generation": 5}
    (path / "metadata.json").write_text(json.dumps(meta))
    rows = [{"generation": g, "train_frames": g * budget // len(values),
             "gradient_updates": g * budget // len(values),
             "evaluation_return": value, "evaluation_episode_returns": [value] * 5}
            for g, value in enumerate(values, 1)]
    (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return {"environment": "Reacher-v5", "condition": condition,
            "seed": seed, "output": str(path)}


def manifest(tmp_path, entries, name="manifest.json"):
    path = tmp_path / name
    path.write_text(json.dumps(entries))
    return path


def test_report_pairs_seed_identity_not_iteration_order(tmp_path):
    entries = [make_run(tmp_path, "linucb_full", 20, [20, 20]),
               make_run(tmp_path, "linucb_full", 10, [10, 10]),
               make_run(tmp_path, "mutation", 10, [12, 12]),
               make_run(tmp_path, "mutation", 20, [24, 24]),
               make_run(tmp_path, "mutation", 30, [900, 900])]
    path = manifest(tmp_path, entries)
    groups = load([path, path])
    _, rows = report(groups)
    own = next(r for r in rows if r["condition"] == "mutation")
    assert own["n"] == 3
    assert own["primary_mean"] == pytest.approx(312)
    assert own["paired_n"] == 2
    assert own["paired_seeds"] == "10;20"
    assert own["paired_mean_diff"] == pytest.approx(3)
    assert own["paired_cohens_d"] == pytest.approx(3 / np.sqrt(2))


def test_different_budgets_are_never_paired(tmp_path):
    entries = [make_run(tmp_path, "linucb_full", 10, [10, 10]),
               make_run(tmp_path, "mutation", 10, [12, 12]),
               make_run(tmp_path, "linucb_full", 10, [100, 100], budget=4000),
               make_run(tmp_path, "mutation", 10, [105, 105], budget=4000)]
    _, rows = report(load([manifest(tmp_path, entries)]))
    differences = {r["training_frames"]: r["paired_mean_diff"]
                   for r in rows if r["condition"] == "mutation"}
    assert differences == {2000: 2, 4000: 5}


def test_conflicting_replicas_and_partial_runs_are_rejected(tmp_path):
    first = make_run(tmp_path, "linucb_full", 10, [1, 2])
    second = make_run(tmp_path, "linucb_full", 10, [10, 20], suffix="-replica")
    with pytest.raises(ValueError, match="Conflicting duplicate"):
        load([manifest(tmp_path, [first, second])])
    (Path(first["output"]) / "metrics.jsonl").write_text(
        json.dumps({"generation": 1, "evaluation_return": 1}) + "\n")
    with pytest.raises(ValueError, match="Incomplete checkpoints"):
        load([manifest(tmp_path, [first])])


def test_missing_reference_is_not_silent_success(tmp_path):
    entry = make_run(tmp_path, "mutation", 10, [1, 2])
    with pytest.raises(ValueError, match="reference"):
        report(load([manifest(tmp_path, [entry])]))


def test_report_cli_writes_parseable_csv_and_secondary_score(tmp_path):
    entries = [make_run(tmp_path, "linucb_full", 10, [1, 3]),
               make_run(tmp_path, "mutation", 10, [2, 6])]
    path = manifest(tmp_path, entries)
    output, markdown = tmp_path / "results.csv", tmp_path / "results.md"
    script = Path(__file__).resolve().parents[1] / "analysis/final_report.py"
    result = subprocess.run([sys.executable, str(script), str(path), "--out", str(output),
                             "--report", str(markdown)], cwd=tmp_path,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    with output.open(newline="") as stream:
        own = next(r for r in csv.DictReader(stream) if r["condition"] == "mutation")
    assert own["environment"] == "Reacher-v5"
    assert float(own["primary_mean"]) == 4
    assert float(own["final_mean"]) == 6
    assert float(own["paired_mean_diff"]) == 2
    assert own["paired_cohens_d"] == ""


def test_no_shared_seeds_is_explicit(tmp_path):
    entries = [make_run(tmp_path, "linucb_full", 10, [1, 3]),
               make_run(tmp_path, "mutation", 20, [2, 6])]
    _, rows = report(load([manifest(tmp_path, entries)]))
    own = next(r for r in rows if r["condition"] == "mutation")
    assert own["paired_n"] == 0
    assert own["paired_mean_diff"] is None


def test_fractional_quartiles_are_symmetric_for_ten_seeds():
    assert iqm(np.arange(10)) == pytest.approx(4.5)
    assert iqm([0, 0, 0, 0, 100, 100]) == pytest.approx(100 / 6)
    assert iqm([7]) == 7


def test_paired_interval_resamples_differences():
    result = paired_difference([101, 1002, 10003], [100, 1000, 10000], n_boot=200)
    assert result["mean_diff"] == 2
    assert (result["ci_low"], result["ci_high"]) == bootstrap_ci([1, 2, 3], n_boot=200)
    assert result["paired_cohens_d"] == 2
    assert paired_difference([1, 2], [0, 1], n_boot=20)["paired_cohens_d"] is None


@pytest.mark.parametrize("a,b", [([], []), ([1], [1, 2]), ([[1]], [[1]]), ([np.nan], [0])])
def test_invalid_pairs_fail_instead_of_emitting_nan(a, b):
    with pytest.raises(ValueError):
        paired_difference(a, b)
