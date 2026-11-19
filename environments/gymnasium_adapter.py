"""Gymnasium MuJoCo adapter: normalised actions and environment metadata."""

from types import SimpleNamespace

import gymnasium as gym
import numpy as np


class NormalizedActions(gym.ActionWrapper):
    """Map policy outputs in [-1, 1] to the simulator's action bounds (Eq 3.1)."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = gym.spaces.Box(
            low=-1.0, high=1.0, shape=env.action_space.shape, dtype=np.float32)

    def action(self, action):
        low = self.env.action_space.low
        high = self.env.action_space.high
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        scaled = low + 0.5 * (action + 1.0) * (high - low)
        return np.clip(scaled, low, high).astype(self.env.action_space.dtype)

    def reverse_action(self, action):
        low = self.env.action_space.low
        high = self.env.action_space.high
        return 2.0 * (np.asarray(action) - low) / (high - low) - 1.0


def make_env(name, seed=None):
    """Build a normalised-action environment, optionally seeding its reset stream."""
    env = NormalizedActions(gym.make(name))
    if seed is not None:
        env.reset(seed=int(seed))
    return env


def env_spec(name):
    """Observation/action dimensions and fixed episode horizon for a task."""
    env = gym.make(name)
    return SimpleNamespace(
        name=name,
        state_dim=int(env.observation_space.shape[0]),
        action_dim=int(env.action_space.shape[0]),
        horizon=int(env.spec.max_episode_steps),
    )
