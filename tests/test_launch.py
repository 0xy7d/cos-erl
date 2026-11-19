"""Launcher integrity tests: label uniqueness, completion detection, dedup helpers."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import yaml

from experiments.launch import (condition_label, expand, is_complete,
                                unique_output_paths, unique_run_identities,
                                varying_keys)

CONFIGS = ["baselines", "context_free", "ablations", "intervention", "budgets"]


def _load(name):
    cfg = yaml.safe_load(Path(f"experiments/configs/{name}.yaml").read_text())
    return cfg, expand(cfg)


def test_no_label_collision_in_any_config():
    for name in CONFIGS:
        _, jobs = _load(name)
        varying = varying_keys(jobs)
        triples = {condition_label(j, varying) for j in jobs}
        # every (env, seed, condition) maps to a distinct label
        keys = {(j["environment"], condition_label(j, varying), j["seed"]) for j in jobs}
        assert len(keys) == len(jobs), f"{name} has a label collision"


def test_different_param_combos_produce_distinct_labels():
    _, jobs = _load("intervention")
    varying = varying_keys(jobs)
    assert {"critic_step", "mutation_strength"} <= varying
    assert len({condition_label(j, varying) for j in jobs}) == 5


def test_budget_conditions_produce_distinct_labels():
    _, jobs = _load("budgets")
    varying = varying_keys(jobs)
    assert "frames" in varying
    assert len({condition_label(j, varying) for j in jobs}) == 2


def test_is_complete_requires_all_outputs(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    for name in ("metadata.json", "metrics.jsonl", "offspring.jsonl", "selector.json"):
        (out / name).write_text("x")
    assert is_complete(out) is False  # missing final_weights.pt and probe_states.npy
    (out / "final_weights.pt").write_text("x")
    (out / "probe_states.npy").write_text("x")
    assert is_complete(out) is True


def test_partial_run_is_incomplete(tmp_path):
    out = tmp_path / "run2"
    out.mkdir()
    (out / "metrics.jsonl").write_text('{"generation": 1}\n')
    assert is_complete(out) is False


def test_unique_helpers_detect_duplicates():
    jobs = [
        {"environment": "E", "condition": "C", "seed": 1, "output": "a/b"},
        {"environment": "E", "condition": "C", "seed": 1, "output": "a/b"},
    ]
    assert unique_output_paths(jobs) is False
    assert unique_run_identities(jobs) is False
    jobs[1].update(seed=2, output="a/c")
    assert unique_output_paths(jobs) is True
    assert unique_run_identities(jobs) is True


def test_manifest_duplicate_detection():
    manifest = [
        {"environment": "E", "condition": "C", "seed": 1, "output": "a"},
        {"environment": "E", "condition": "C", "seed": 1, "output": "b"},
    ]
    assert unique_run_identities(manifest) is False
