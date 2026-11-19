"""Unit tests for the operators and the scalar feature helpers."""

import numpy as np
import torch

from algorithms.cos_erl import fitness_ranks, paired_reward, progress_feature
from algorithms.ddpg import Actor, Critic
from operators import Mutator, critic_guidance_step


def test_fitness_ranks_average_ties_and_bounds():
    ranks = fitness_ranks([1.0, 2.0, 2.0, 4.0])
    assert ranks[0] == 0.0 and ranks[-1] == 1.0
    assert ranks[1] == ranks[2]
    assert np.all((ranks >= 0.0) & (ranks <= 1.0))


def test_progress_feature_bounds():
    assert progress_feature(1.0, None) == 0.0
    assert progress_feature(2.0, 1.0) == 1.0
    assert progress_feature(-2.0, 1.0) == -1.0


def test_paired_reward_clips_to_unit_interval():
    assert paired_reward(10.0, 0.0, 1.0) == 1.0
    assert paired_reward(-10.0, 0.0, 1.0) == -1.0


def test_mutation_is_deterministic_and_seeded():
    actor = Actor(4, 2)
    clone = Actor(4, 2)
    clone.load_state_dict(actor.state_dict())
    mutator = Mutator(probability=1.0)
    mutator.mutate(actor, seed=123)
    mutator.mutate(clone, seed=123)
    for p1, p2 in zip(actor.parameters(), clone.parameters()):
        assert torch.equal(p1, p2)


def test_mutation_never_touches_non_2d_params():
    actor = Actor(4, 2)
    before = {n: p.detach().clone() for n, p in actor.named_parameters() if p.dim() != 2}
    mutator = Mutator(probability=1.0, strength=5.0)
    for seed in range(20):
        mutator.mutate(actor, seed=seed)
    for name, param in actor.named_parameters():
        if param.dim() != 2:
            assert torch.equal(param, before[name])


def test_mutation_gate_zero_probability_does_nothing():
    actor = Actor(4, 2)
    before = {n: p.detach().clone() for n, p in actor.named_parameters()}
    mutator = Mutator(probability=0.0)
    assert not mutator.mutate(actor, seed=1)
    for name, param in actor.named_parameters():
        assert torch.equal(param, before[name])


def test_mutation_respects_weight_clip():
    actor = Actor(4, 2)
    mutator = Mutator(probability=1.0, strength=1e9, weight_limit=1e6)
    for seed in range(50):
        mutator.mutate(actor, seed=seed)
    for param in actor.parameters():
        if param.dim() == 2:
            assert (param.abs() <= 1e6).all()


def test_critic_guidance_bounds_parameter_step():
    actor = Actor(4, 2)
    critic = Critic(4, 2)
    states = torch.randn(8, 4)
    before = {n: p.detach().clone() for n, p in actor.named_parameters()}
    q, norm = critic_guidance_step(actor, critic, states, step_size=0.1)
    assert np.isfinite(q) and np.isfinite(norm) and norm > 0
    displacement = float(torch.sqrt(sum(
        (actor.state_dict()[n] - before[n]).square().sum()
        for n in before)))
    assert displacement <= 0.1 + 1e-6
