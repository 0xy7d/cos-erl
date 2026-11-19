#!/usr/bin/env python3
"""Run a single COS-ERL experiment from the command line.

Example:
  python examples/run_single.py --env Reacher-v5 --frames 2000 --seed 57 \
      --mode linucb --features full --output runs/reacher-demo
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms import COSERL, ExperimentConfig
from algorithms.contextual_selector import FEATURE_CONFIGS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", required=True)
    p.add_argument("--frames", required=True, type=int)
    p.add_argument("--seed", type=int, default=57)
    p.add_argument("--mode", required=True,
                   choices=("mutation", "critic", "random", "linucb"))
    p.add_argument("--features", default="full", choices=list(FEATURE_CONFIGS))
    p.add_argument("--shuffle", action="store_true")
    p.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda", "auto"))
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--mutation-strength", type=float, default=0.1)
    p.add_argument("--mutation-probability", type=float, default=0.9)
    p.add_argument("--critic-step", type=float, default=0.1)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()

    config = ExperimentConfig(
        environment=a.env, frames=a.frames, seed=a.seed, output=a.output,
        mode=a.mode, features=FEATURE_CONFIGS[a.features], shuffle=a.shuffle,
        alpha=a.alpha, mutation_strength=a.mutation_strength,
        mutation_probability=a.mutation_probability, critic_step=a.critic_step,
        threads=a.threads, device=a.device)
    result = COSERL(config).run()
    print(result)


if __name__ == "__main__":
    main()
