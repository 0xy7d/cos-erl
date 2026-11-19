"""Fixed-mutation selection policy: always apply the inherited mutation operator."""

from .contextual_selector import Selector


class FixedMutation(Selector):
    def __init__(self, seed=0):
        super().__init__("mutation", seed=seed)
