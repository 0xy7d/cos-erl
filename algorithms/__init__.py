"""Algorithms: COS-ERL loop, DDPG learner, contextual selector, fixed baselines."""

from .contextual_selector import FEATURE_CONFIGS, FEATURES, OPERATORS, Selector
from .cos_erl import COSERL, ExperimentConfig, resolve_device
from .fixed_critic import FixedCritic
from .fixed_mutation import FixedMutation

__all__ = [
    "COSERL", "ExperimentConfig", "resolve_device",
    "Selector", "FEATURES", "OPERATORS", "FEATURE_CONFIGS",
    "FixedMutation", "FixedCritic",
]
