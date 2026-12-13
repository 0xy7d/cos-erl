"""Regression checks for observational context auditing, without training runs."""

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.context_audit import (FEATURES, OPERATORS, _corr, main,
                                    per_run_stats, render_report, summarize)


def _row(generation=1, operator="mutation", rank=0.0, progress=0.0,
         offspring=2.0, parent=1.0, best=None):
    row = {
        "generation": generation,
        "operator": operator,
        "parent_return": parent,
        "offspring_return": offspring,
        "context": {
            "parent_fitness_rank": rank,
            "parent_action_novelty": rank / 2,
            "population_median_progress": progress,
        },
    }
    if best is not None:
        row["generation_best_parent_return"] = best
    return row


def _run(tmp_path, name="run", rows=None, seed=7, mode="linucb", features=None,
         shuffle=False, frames=100):
    output = tmp_path / name
    output.mkdir(parents=True)
    metadata = {
        "environment": "Test-v0", "mode": mode, "seed": seed,
        "features": list(features if features is not None else ("intercept", *FEATURES)),
        "shuffle_features": shuffle, "requested_train_frames": frames,
    }
    if rows is None:
        rows = [_row(rank=i / 2, offspring=i + 2.0) for i in range(3)]
    metrics = [{"generation": generation, "reported_training_return": 1000.0}
               for generation in sorted({row["generation"] for row in rows})]
    (output / "metadata.json").write_text(json.dumps(metadata))
    (output / "offspring.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    (output / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in metrics))
    return output


def _entry(run, condition="linucb_full", output=None):
    metadata = json.loads((run / "metadata.json").read_text())
    return {
        "environment": metadata["environment"], "seed": metadata["seed"],
        "condition": condition, "output": str(run if output is None else output),
    }


def _manifest(path, entries):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))
    return path


def test_duplicate_physical_paths_across_manifests_are_counted_once(tmp_path):
    run = _run(tmp_path)
    alias = tmp_path / "alias"
    alias.symlink_to(run, target_is_directory=True)
    first = _manifest(tmp_path / "first.json", [_entry(run), _entry(run)])
    second = _manifest(tmp_path / "second.json", [_entry(run, output=alias)])
    grouped = summarize([first, second, first])
    assert len(grouped) == 1
    records = next(iter(grouped.values()))
    assert len(records) == 1
    assert records[0]["n_offspring"] == 3
    report = render_report(grouped)
    assert "Total: 1 physical runs; 1 unique root seeds." in report


def test_distinct_paths_with_same_scientific_identity_fail(tmp_path):
    first = _run(tmp_path, "first")
    second = _run(tmp_path, "second")
    manifest = _manifest(tmp_path / "manifest.json", [_entry(first), _entry(second)])
    with pytest.raises(ValueError, match="conflicting run identity"):
        summarize([manifest])


def test_condition_alias_cannot_hide_conflicting_identity(tmp_path):
    first = _run(tmp_path, "first")
    second = _run(tmp_path, "second")
    manifest = _manifest(tmp_path / "manifest.json", [
        _entry(first, "full"), _entry(second, "different_label"),
    ])
    with pytest.raises(ValueError, match="conflicting run identity"):
        summarize([manifest])


def test_same_root_seed_across_conditions_remains_one_seed(tmp_path):
    adaptive = _run(tmp_path, "adaptive")
    fixed = _run(tmp_path, "fixed", mode="mutation")
    manifest = _manifest(tmp_path / "manifest.json", [
        _entry(adaptive), _entry(fixed, "mutation"),
    ])
    grouped = summarize([manifest])
    assert len(grouped) == 2
    assert all(len(records) == 1 for records in grouped.values())
    report = render_report(grouped)
    assert "Total: 2 physical runs; 1 unique root seeds." in report
    assert "## Test-v0 / linucb_full" in report
    assert "## Test-v0 / mutation" in report


@pytest.mark.parametrize("changes", [
    {"features": ["intercept"]}, {"shuffle": True}, {"frames": 200},
])
def test_condition_grouping_keeps_feature_shuffle_and_budget_distinct(tmp_path, changes):
    first = _run(tmp_path, "first")
    second = _run(tmp_path, "second", **changes)
    manifest = _manifest(tmp_path / "manifest.json", [_entry(first), _entry(second)])
    assert len(summarize([manifest])) == 2


def test_relative_launcher_outputs_resolve_outside_launch_directory(tmp_path, monkeypatch):
    launch_root = tmp_path / "project"
    run = _run(launch_root, "runs/experiment/Test-v0/full/seed7")
    manifest = _manifest(launch_root / "runs/experiment/manifest.json", [
        _entry(run, output=run.relative_to(launch_root)),
    ])
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    grouped = summarize([manifest])
    assert next(iter(grouped.values()))[0]["path"] == run.resolve()


def test_ambiguous_relative_outputs_fail_instead_of_choosing(tmp_path):
    outer = _run(tmp_path, "run")
    inner = _run(tmp_path, "nested/run", seed=8)
    manifest = _manifest(tmp_path / "nested/manifest.json", [_entry(inner, output="run")])
    assert outer.is_dir()
    with pytest.raises(ValueError, match="ambiguous output"):
        summarize([manifest])


def test_historical_sampled_parents_and_champion_do_not_imply_best_parent(tmp_path):
    rows = [_row(rank=i / 2, offspring=offspring)
            for i, offspring in enumerate((2.0, 3.0, 11.0))]
    for i, row in enumerate(rows):
        row["beats_best_parent"] = bool(i % 2)  # No logged best-parent reference.
    run = _run(tmp_path, rows=rows)
    stats, count = per_run_stats(run)
    assert count == 3
    assert stats["n_best_parent_rows"] == 0
    for operator in OPERATORS:
        for feature in FEATURES:
            values = stats["operators"][operator][feature]
            assert values["n_beats_best"] == 0
            assert values["r_beats_best"] is None


def test_logged_best_parent_is_used_instead_of_sampled_parent_or_champion(tmp_path):
    rows = [_row(rank=i / 2, offspring=offspring, best=10.0)
            for i, offspring in enumerate((2.0, 3.0, 11.0))]
    for row in rows:
        row["beats_best_parent"] = False  # The logged return is authoritative.
    stats, _ = per_run_stats(_run(tmp_path, rows=rows))
    rank = stats["operators"]["mutation"]["parent_fitness_rank"]
    assert stats["n_best_parent_rows"] == 3
    assert rank["n_beats_best"] == 3
    assert rank["r_beats_best"] == pytest.approx(3 ** 0.5 / 2)


def test_explicit_best_parent_in_metrics_is_valid_but_champion_is_not(tmp_path):
    rows = [_row(rank=i / 2, offspring=offspring)
            for i, offspring in enumerate((2.0, 3.0, 11.0))]
    run = _run(tmp_path, rows=rows)
    (run / "metrics.jsonl").write_text(json.dumps({
        "generation": 1, "reported_training_return": 1000.0,
        "generation_best_parent_return": 10.0,
    }) + "\n")
    stats, _ = per_run_stats(run)
    assert stats["operators"]["mutation"][FEATURES[0]]["r_beats_best"] == pytest.approx(3 ** 0.5 / 2)


def test_progress_has_one_current_generation_observation_per_operator(tmp_path):
    rows = []
    progress, improvements, repeats = [0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 0.0, 4.0], [1, 3, 2, 5]
    for generation, (value, delta, count) in enumerate(zip(progress, improvements, repeats), 1):
        rows.extend(_row(generation=generation, progress=value, offspring=1.0 + delta,
                         rank=i / count, best=10.0) for i in range(count))
    stats, count = per_run_stats(_run(tmp_path, rows=rows))
    mutation = stats["operators"]["mutation"]
    values = mutation["population_median_progress"]
    assert count == sum(repeats)
    assert mutation["parent_fitness_rank"]["n"] == sum(repeats)
    assert values["unit"] == "generations"
    assert values["n"] == 4
    assert values["n_beats_best"] == 4
    assert values["mean"] == pytest.approx(1.5)
    assert values["r_delta"] == pytest.approx(np.corrcoef(progress, improvements)[0, 1])


def test_mutation_and_critic_correlations_are_not_pooled(tmp_path):
    rows = []
    for i in range(3):
        rows.append(_row(operator="mutation", rank=i / 2, offspring=1.0 + i))
        rows.append(_row(operator="critic", rank=i / 2, offspring=3.0 - i))
    stats, _ = per_run_stats(_run(tmp_path, rows=rows))
    assert stats["operators"]["mutation"][FEATURES[0]]["r_delta"] == pytest.approx(1.0)
    assert stats["operators"]["critic"][FEATURES[0]]["r_delta"] == pytest.approx(-1.0)


def test_empty_constant_and_insufficient_data_have_no_warnings_or_nan(tmp_path):
    run = _run(tmp_path, rows=[])
    manifest = _manifest(tmp_path / "manifest.json", [_entry(run)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _corr([], []) is None
        assert _corr([1.0], [2.0]) is None
        assert _corr([1.0, 2.0], [3.0, 4.0]) is None
        assert _corr([0.1] * 10, list(range(10))) is None
        assert _corr(list(range(10)), [0.1] * 10) is None
        grouped = summarize([manifest])
        report = render_report(grouped)
        empty_report = render_report({})
    stats, count = per_run_stats(run)
    assert count == 0
    assert stats["operators"]["mutation"][FEATURES[0]]["mean"] is None
    assert "nan" not in report.lower().split()
    assert "(runs=0; seeds=0)" in report
    assert "Total: 0 physical runs; 0 unique root seeds." in empty_report


@pytest.mark.parametrize("filename", ["metadata.json", "offspring.jsonl", "metrics.jsonl"])
def test_missing_required_files_fail_explicitly(tmp_path, filename):
    run = _run(tmp_path)
    manifest = _manifest(tmp_path / "manifest.json", [_entry(run)])
    (run / filename).unlink()
    with pytest.raises(FileNotFoundError, match=filename):
        summarize([manifest])


@pytest.mark.parametrize("filename", ["metadata.json", "offspring.jsonl", "metrics.jsonl"])
def test_corrupt_required_files_fail_explicitly(tmp_path, filename):
    run = _run(tmp_path)
    manifest = _manifest(tmp_path / "manifest.json", [_entry(run)])
    (run / filename).write_text("{broken json\n")
    with pytest.raises(ValueError, match=filename):
        summarize([manifest])


def test_inconsistent_generation_progress_fails_explicitly(tmp_path):
    rows = [_row(progress=0.0), _row(progress=1.0)]
    with pytest.raises(ValueError, match="progress is not constant"):
        per_run_stats(_run(tmp_path, rows=rows))


def test_nonfinite_feature_fails_explicitly(tmp_path):
    with pytest.raises(ValueError, match="finite number"):
        per_run_stats(_run(tmp_path, rows=[_row(rank=float("nan"))]))


def test_failed_manifest_entry_is_not_silently_dropped(tmp_path):
    run = _run(tmp_path)
    entry = _entry(run)
    entry["error"] = "interrupted"
    manifest = _manifest(tmp_path / "manifest.json", [entry])
    with pytest.raises(ValueError, match="failed run entry"):
        summarize([manifest])


def test_explicit_report_path_preserves_methodology_and_limits(tmp_path):
    run = _run(tmp_path)
    manifest = _manifest(tmp_path / "manifest.json", [_entry(run)])
    report = tmp_path / "reports/audit.md"
    main([str(manifest), "--report", str(report)])
    text = report.read_text()
    assert "## Methodology" in text
    assert "## Interpretation and limits" in text
    assert "current-generation association, not lagged prediction" in text
    assert "experiments remain unimplemented" in text
    assert "neither makes a LinUCB" in text
    assert "certify the historical seed architecture" in text
