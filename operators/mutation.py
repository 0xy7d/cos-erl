"""Inherited parameter mutation (thesis Eq 3.17).

Only 2-D weight matrices mutate; bias vectors and layer-normalisation parameters are
unchanged. A dedicated NumPy RNG keeps the operator deterministic per offspring and
safe under process parallelism (no global random state).
"""

import math

import numpy as np
import torch


class Mutator:
    def __init__(self, strength=0.1, probability=0.9, super_strength=10.0,
                 super_prob=0.05, reset_prob=0.10, mutation_frac=0.1,
                 weight_limit=1e6):
        self.strength = float(strength)
        self.probability = float(probability)
        self.super_strength = float(super_strength)
        self.super_prob = float(super_prob)
        self.reset_prob = float(reset_prob)
        self.mutation_frac = float(mutation_frac)
        self.weight_limit = float(weight_limit)

    def mutate(self, actor, seed):
        """Mutate ``actor`` in place.

        Returns True when the outer gate fires. This is not a guarantee that any
        parameter actually changed: a matrix gate or a zero event count can leave the
        offspring identical to its parent.
        """
        rng = np.random.default_rng(int(seed))
        if rng.random() >= self.probability:
            return False
        with torch.no_grad():
            for param in actor.parameters():
                if param.dim() != 2:  # skip biases and layer-norm gains/offsets
                    continue
                if rng.random() >= rng.uniform(0.0, 2.0):
                    continue
                rows, cols = param.shape
                num_mutations = int(rng.integers(math.ceil(self.mutation_frac * param.numel())))
                for _ in range(num_mutations):
                    i = int(rng.integers(rows))
                    j = int(rng.integers(cols))
                    z = float(rng.standard_normal())
                    c = rng.random()
                    w = param[i, j]
                    if c < self.super_prob:
                        param[i, j] = w + self.super_strength * w.abs() * z
                    elif c < self.reset_prob:
                        param[i, j] = z
                    else:
                        param[i, j] = w + self.strength * w.abs() * z
                    param[i, j].clamp_(-self.weight_limit, self.weight_limit)
        return True
