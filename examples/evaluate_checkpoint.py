#!/usr/bin/env python3
"""Re-run held-out evaluation episodes for a saved run, without training.

A finished run directory contains everything needed to reproduce its reported returns
on another machine in seconds:
  metadata.json      environment, seed, horizon, configuration
  final_weights.pt   final population, reported champion, learner actor/critic, selector
  metrics.jsonl      every checkpoint's recorded evaluation return

This script rebuilds the environment and actor, loads the saved weights, and re-runs
the 5 reporting episodes of the final checkpoint, then compares the mean to the value
already recorded in metrics.jsonl. No training, no replay, no CUDA.

Usage:
  python examples/evaluate_checkpoint.py run/baselines/Reacher-v5/linucb_full/seed300
  python examples/evaluate_checkpoint.py <run_dir> --which learner_actor
  python examples/evaluate_checkpoint.py <run_dir> --which population
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from algorithms import ddpg
from environments import make_env


def load_actor(env, weights, which):
    state_dim = int(env.observation_space.shape[0])
    action_dim = int(env.action_space.shape[0])
    actor = ddpg.Actor(state_dim, action_dim)
    actor.load_state_dict(weights[which])
    return actor.eval()


def rollout(env, actor, rseed):
    obs, _ = env.reset(seed=int(rseed))
    total, done = 0.0, False
    while not done:
        state = torch.tensor(np.asarray(obs), dtype=torch.float32).reshape(1, -1)
        with torch.no_grad():
            action = actor(state).numpy().reshape(-1)
        action = np.clip(action, -1.0, 1.0)
        obs, reward, terminated, truncated, _ = env.step(action)
        total += float(reward)
        done = bool(terminated or truncated)
    return total


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", type=Path)
    p.add_argument("--which", default="reported_champion",
                   choices=("reported_champion", "learner_actor", "population"))
    p.add_argument("--episodes", type=int, default=5)
    a = p.parse_args()

    run_dir = a.run_dir
    meta = json.loads((run_dir / "metadata.json").read_text())
    metrics = [json.loads(l) for l in (run_dir / "metrics.jsonl").read_text().splitlines()]
    last_gen = metrics[-1]["generation"]
    seeds = [meta["seed"] + 10000 + last_gen * 10 + j for j in range(a.episodes)]
    recorded = metrics[-1]["evaluation_return"]

    weights = torch.load(run_dir / "final_weights.pt", map_location="cpu")
    env = make_env(meta["environment"])
    try:
        if a.which == "population":
            returns_by_member = {}
            for j, state_dict in enumerate(weights["population"]):
                actor = load_actor(env, {"population": state_dict}, "population")
                returns_by_member[j] = [rollout(env, actor, s) for s in seeds]
            for j, returns in returns_by_member.items():
                print(f"population[{j}]: mean={np.mean(returns):.4f}  {returns}")
            env.close()
            return
        actor = load_actor(env, weights, a.which)
        returns = [rollout(env, actor, s) for s in seeds]
        mean = float(np.mean(returns))
        print(f"[{meta['environment']} seed={meta['seed']} gen={last_gen}] {a.which}")
        print(f"episodes: {[round(r, 4) for r in returns]}")
        print(f"mean={mean:.4f}   recorded(final checkpoint)={recorded:.4f}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
