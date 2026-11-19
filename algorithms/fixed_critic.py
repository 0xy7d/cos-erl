"""Fixed-critic selection policy: always apply the normalised critic-guidance operator."""

from .contextual_selector import Selector


class FixedCritic(Selector):
    def __init__(self, seed=0):
        super().__init__("critic", seed=seed)
