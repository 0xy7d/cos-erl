"""Disjoint LinUCB operator selector plus fixed and random baselines (thesis 3.4).

The context is always the full four-vector [intercept, fitness_rank, action_novelty,
population_progress]. A selector is told which subset to use, so the same class gives
the full contextual selector, the intercept-only (context-free) baseline, and the
single-feature ablations. Fixed-mutation, fixed-critic and random selection are
non-learning modes that record outcomes but never update bandit statistics.
"""

import numpy as np

FEATURES = ("intercept", "parent_fitness_rank", "parent_action_novelty",
            "population_median_progress")

OPERATORS = ("mutation", "critic")

FEATURE_CONFIGS = {
    "full": list(FEATURES),
    "context_free": ["intercept"],
    "no_fitness_rank": ["intercept", "parent_action_novelty", "population_median_progress"],
    "no_novelty": ["intercept", "parent_fitness_rank", "population_median_progress"],
    "no_progress": ["intercept", "parent_fitness_rank", "parent_action_novelty"],
}


class Selector:
    def __init__(self, mode, features=None, alpha=0.5, lambda_reg=1.0, seed=0):
        if mode not in OPERATORS and mode not in ("random", "linucb"):
            raise ValueError(f"Unknown selector mode: {mode}")
        self.mode = mode
        self.features = tuple(features if features is not None else FEATURES)
        for name in self.features:
            if name not in FEATURES:
                raise ValueError(f"Unknown feature: {name}")
        self.index = [FEATURES.index(name) for name in self.features]
        self.dim = len(self.index)
        self.alpha = float(alpha)
        self.lambda_reg = float(lambda_reg)
        self.rng = np.random.default_rng(seed)
        self.A = np.repeat(np.eye(self.dim, dtype=np.float64)[None], 2, axis=0) * self.lambda_reg
        self.b = np.zeros((2, self.dim), dtype=np.float64)
        self.counts = np.zeros(2, dtype=np.int64)

    def project(self, full_context):
        return np.asarray(full_context, dtype=np.float64)[self.index]

    def choose(self, full_context):
        if self.mode in OPERATORS:
            return OPERATORS.index(self.mode), None
        if self.mode == "random":
            return int(self.rng.integers(2)), None
        x = self.project(full_context)
        if x.shape != (self.dim,) or not np.isfinite(x).all():
            raise ValueError(f"Selector needs {self.dim} finite context features")
        scores = []
        for arm in range(2):
            solved = np.linalg.solve(self.A[arm], x)
            weights = np.linalg.solve(self.A[arm], self.b[arm])
            scores.append(float(weights @ x + self.alpha * np.sqrt(max(0.0, x @ solved))))
        untried = np.flatnonzero(self.counts == 0)
        if len(untried):
            candidates = untried
        else:
            candidates = np.flatnonzero(np.isclose(scores, max(scores), rtol=0.0, atol=1e-12))
        return int(self.rng.choice(candidates)), scores

    def update(self, arm, full_context, reward):
        if not (np.isfinite(reward) and -1.0 <= reward <= 1.0):
            raise ValueError("Selector reward must be finite and in [-1, 1]")
        self.counts[arm] += 1
        if self.mode != "linucb":
            return
        x = self.project(full_context)
        self.A[arm] += np.outer(x, x)
        self.b[arm] += float(reward) * x

    def state(self):
        return {
            "mode": self.mode,
            "features": list(self.features),
            "alpha": self.alpha,
            "lambda_reg": self.lambda_reg,
            "A": self.A.tolist(),
            "b": self.b.tolist(),
            "counts": dict(zip(OPERATORS, map(int, self.counts))),
        }
