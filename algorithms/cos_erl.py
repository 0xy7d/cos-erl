"""COS-ERL algorithm (thesis Chapter 3): one audited loop for every selection condition.

Ten population actors, nine offspring and one noisy learner rollout per generation;
one DDPG update per training interaction; paired parent/offspring feedback on a common
reset seed; five held-out reporting episodes per checkpoint. Fixed mutation, fixed
critic, random and LinUCB (any feature subset, optionally shuffled) all run through
this same loop, so a difference is attributable to the selection rule alone.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np
import torch

from algorithms import ddpg
from algorithms.contextual_selector import FEATURES, OPERATORS, Selector
from algorithms.replay import ReplayMemory, Transition
from algorithms.seed_manager import stream_rng, stream_seed
from environments import make_env
from operators import Mutator, critic_guidance_step

ALGORITHM = "COS-ERL"
PROTOCOL_VERSION = 2


def resolve_device(requested):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    if requested == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable")
        return torch.device("mps")
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device("cpu")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@dataclass
class ExperimentConfig:
    environment: str
    frames: int
    seed: int
    output: Path
    mode: str = "linucb"
    features: list | None = None          # None -> full feature set
    shuffle: bool = False                 # permute per-parent features across slots
    alpha: float = 0.5
    lambda_reg: float = 1.0
    mutation_strength: float = 0.1
    mutation_probability: float = 0.9
    critic_step: float = 0.1
    threads: int = 1
    device: str = "cpu"
    pop_size: int = 10
    elite_fraction: float = 0.1
    synch_period: int = 10
    eval_episodes: int = 5
    buffer_size: int = 1_000_000
    batch_size: int = 128


def tensor(observation):
    return torch.tensor(np.asarray(observation), dtype=torch.float32).reshape(1, -1)


def fitness_ranks(values):
    """Average ranks for ties, normalised to [0, 1]; larger means better (Eq 3.7)."""
    values = np.asarray(values, dtype=np.float64)
    n = len(values)
    return np.array([
        (np.count_nonzero(values < x) + 0.5 * (np.count_nonzero(values == x) - 1))
        / max(n - 1, 1)
        for x in values], dtype=np.float64)


def progress_feature(current_median, previous_median):
    if previous_median is None:
        return 0.0
    return float(np.clip((current_median - previous_median)
                         / max(abs(previous_median), 1.0), -1.0, 1.0))


def paired_reward(child_return, parent_return, scale):
    return float(np.clip((child_return - parent_return) / max(1.0, scale), -1.0, 1.0))


def json_line(file, record):
    file.write(json.dumps(record, allow_nan=False) + "\n")
    file.flush()


def _versions(names):
    out = {}
    for name in names:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


class COSERL:
    def __init__(self, config):
        self.config = config
        self.started = time.perf_counter()
        torch.set_num_threads(config.threads)
        torch.manual_seed(stream_seed(config.seed, config.environment, "torch_init"))
        self.device = resolve_device(config.device)
        self.train_env = make_env(config.environment)
        self.eval_env = make_env(config.environment)
        self.max_steps = int(self.train_env.spec.max_episode_steps)
        state_dim = int(self.train_env.observation_space.shape[0])
        action_dim = int(self.train_env.action_space.shape[0])
        self.population = [ddpg.Actor(state_dim, action_dim).eval()
                           for _ in range(config.pop_size)]
        self.ids = [f"initial-{j}" for j in range(config.pop_size)]
        self.learner = ddpg.DDPG(state_dim, action_dim, device=self.device)
        self.memory = ReplayMemory(config.buffer_size,
                                   seed=stream_seed(config.seed, config.environment, "replay"))
        self.noise = ddpg.OUNoise(action_dim,
                                  seed=stream_seed(config.seed, config.environment, "ou"))
        self.mutator = Mutator(strength=config.mutation_strength,
                               probability=config.mutation_probability)
        self.selector = Selector(config.mode, config.features, config.alpha, config.lambda_reg,
                                 stream_seed(config.seed, config.environment, "selector"))
        self.parent_rng = stream_rng(config.seed, config.environment, "parent_selection")
        self.guidance_rng = stream_rng(config.seed, config.environment, "critic_guidance")
        self.train_frames = 0
        self.eval_frames = 0
        self.gradient_updates = 0
        self.role_frames = {"parents": 0, "offspring": 0, "rl": 0}
        self.probe_candidates = []
        self.probe = None
        self.probe_hash = None
        self.previous_median = None
        self.initial_state_hash = self._state_hash()

    def _state_hash(self):
        digest = hashlib.sha256()
        for model in self.population + [self.learner.actor, self.learner.critic]:
            for parameter in model.parameters():
                digest.update(parameter.detach().cpu().numpy().tobytes())
        return digest.hexdigest()

    def _seed(self, stream, *coords):
        """Stable integer seed for a named stream (Gymnasium resets, mutation RNG)."""
        return stream_seed(self.config.seed, self.config.environment, stream, *coords)

    def _rng(self, stream, *coords):
        """Wide NumPy generator for a named stream."""
        return stream_rng(self.config.seed, self.config.environment, stream, *coords)

    def rollout(self, actor, seed, role, noise=False):
        reporting = role == "evaluation"
        env = self.eval_env if reporting else self.train_env
        observation, _ = env.reset(seed=int(seed))
        total, steps, done = 0.0, 0, False
        while not done:
            state = tensor(observation)
            with torch.no_grad():
                action = actor(state).detach().cpu().numpy().reshape(-1)
            if noise:
                action = action + self.noise.noise()
            action = np.clip(action, -1.0, 1.0).astype(np.float32)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            if not (np.isfinite(next_obs).all() and np.isfinite(reward)
                    and np.isfinite(action).all()):
                raise FloatingPointError("Non-finite rollout data")
            if reporting:
                self.eval_frames += 1
            else:
                self.train_frames += 1
                self.role_frames[role] += 1
                self.memory.push(
                    state, tensor(action), tensor(next_obs),
                    torch.tensor([[float(reward)]], dtype=torch.float32),
                    torch.tensor([[float(terminated)]], dtype=torch.float32))
                if self.probe is None and len(self.probe_candidates) < self.max_steps:
                    self.probe_candidates.append(
                        np.asarray(observation, dtype=np.float32).copy())
            observation = next_obs
            total += float(reward)
            steps += 1
            done = bool(terminated or truncated)
        if steps != self.max_steps:
            raise RuntimeError(f"Unexpected episode length {steps} != {self.max_steps}")
        return total

    def update_ddpg(self, count):
        if len(self.memory) < self.config.batch_size:
            raise RuntimeError("Replay too small for the planned update burst")
        for _ in range(count):
            samples = self.memory.sample(self.config.batch_size)
            batch = Transition(*zip(*samples))
            self.learner.update_parameters(batch)
            self.gradient_updates += 1

    def make_probe(self):
        values = np.stack(self.probe_candidates)
        count = min(256, len(values))
        positions = np.linspace(0, len(values) - 1, count, dtype=int)
        values = values[positions].copy()
        self.probe = torch.tensor(values, dtype=torch.float32)
        self.probe_hash = hashlib.sha256(values.tobytes()).hexdigest()
        np.save(self.config.output / "probe_states.npy", values)
        self.probe_candidates = []

    def action_novelty(self):
        with torch.no_grad():
            outputs = torch.stack([actor(self.probe) for actor in self.population])
            pairwise = torch.sqrt(
                ((outputs[:, None] - outputs[None, :]) ** 2).mean(dim=(2, 3))) / 2.0
            novelty = pairwise.sum(dim=1) / (len(self.population) - 1)
        values = novelty.cpu().numpy().astype(np.float64)
        if not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1 + 1e-7):
            raise FloatingPointError("Invalid behavioural novelty")
        return np.clip(values, 0.0, 1.0)

    def guidance_states(self):
        size = min(self.config.batch_size, len(self.memory))
        indices = self.guidance_rng.choice(len(self.memory.memory), size=size, replace=False)
        return torch.cat([self.memory.memory[int(j)].state for j in indices])

    def report(self, champion, generation):
        return [self.rollout(champion, self._seed("evaluation", generation, j),
                             "evaluation")
                for j in range(self.config.eval_episodes)]

    def _shuffle_contexts(self, contexts, generation):
        """Permute the per-parent features (rank, novelty) across offspring slots so the
        selector sees the same marginal distribution but no parent-feature association.
        Population progress is shared within a generation and so is left in place."""
        arr = np.asarray(contexts, dtype=np.float64)
        rng = self._rng("context_shuffle", generation)
        for col in (1, 2):
            arr[:, col] = rng.permutation(arr[:, col])
        return arr.tolist()

    def generation(self, generation, offspring_log):
        start_frames = self.train_frames
        common_seed = self._seed("paired_reset", generation)
        self.probe_candidates = []
        fitness = np.array(
            [self.rollout(actor, common_seed, "parents") for actor in self.population],
            dtype=np.float64)
        if self.probe is None:
            self.make_probe()
        ranks = fitness_ranks(fitness)
        novelty = self.action_novelty()
        median = float(np.median(fitness))
        progress = progress_feature(median, self.previous_median)
        scale = max(1.0, float(np.std(fitness)))
        best_parent_return = float(np.max(fitness))
        self.previous_median = median
        self.update_ddpg(self.train_frames - start_frames)
        states = self.guidance_states()
        guidance_critic = self.learner.critic_cpu()
        winner = int(np.argmax(fitness))
        next_population = [copy.deepcopy(self.population[winner])]
        next_ids = [self.ids[winner]]
        candidate_models = list(self.population)
        candidate_ids = list(self.ids)
        candidate_returns = [float(x) for x in fitness]

        parents, contexts = [], []
        for slot in range(1, self.config.pop_size):
            contenders = self.parent_rng.integers(self.config.pop_size, size=3)
            parent_index = int(contenders[np.argmax(fitness[contenders])])
            parents.append(parent_index)
            contexts.append([1.0, float(ranks[parent_index]),
                             float(novelty[parent_index]), progress])
        if self.config.shuffle:
            contexts = self._shuffle_contexts(contexts, generation)

        events = []
        for slot in range(1, self.config.pop_size):
            parent_index = parents[slot - 1]
            context = contexts[slot - 1]
            parent = self.population[parent_index]
            arm, scores = self.selector.choose(context)
            operator = OPERATORS[arm]
            child = copy.deepcopy(parent).eval()
            mutation_applied, q_before, gradient_norm = False, None, None
            if operator == "mutation":
                mutation_seed = self._seed("mutation", generation, slot)
                mutation_applied = self.mutator.mutate(child, mutation_seed)
            else:
                q_before, gradient_norm = critic_guidance_step(
                    child, guidance_critic, states, self.config.critic_step)
            with torch.no_grad():
                displacement = float(torch.sqrt(sum(
                    (c - p).square().sum() for c, p in zip(child.parameters(), parent.parameters()))))
                action_shift = float(torch.sqrt(
                    ((child(self.probe) - parent(self.probe)) ** 2).mean()))
            child_return = self.rollout(child, common_seed, "offspring")
            reward = paired_reward(child_return, float(fitness[parent_index]), scale)
            self.selector.update(arm, context, reward)
            child_id = f"g{generation}-offspring-{slot}"
            parent_return = float(fitness[parent_index])
            event = {
                "generation": generation, "train_frames": self.train_frames,
                "parent_id": self.ids[parent_index], "parent_index": parent_index,
                "offspring_id": child_id, "operator": operator,
                "context": dict(zip(FEATURES, context)), "selector_scores": scores,
                "paired_reset_seed": common_seed,
                "parent_return": parent_return, "offspring_return": child_return,
                "delta_return": child_return - parent_return,
                "generation_best_parent_return": best_parent_return,
                "beats_parent": bool(child_return > parent_return),
                "beats_best_parent": bool(child_return > best_parent_return),
                "reward_scale": scale, "selector_reward": reward,
                "mutation_applied": mutation_applied,
                "parameter_displacement_l2": displacement,
                "probe_action_shift_rms": action_shift,
                "is_clone": bool(displacement == 0.0),
                "critic_q_before": q_before, "critic_gradient_norm": gradient_norm,
                "ddpg_updates_at_operator_choice": self.gradient_updates,
            }
            events.append(event)
            next_population.append(child)
            next_ids.append(child_id)
            candidate_models.append(child)
            candidate_ids.append(child_id)
            candidate_returns.append(child_return)

        champion_index = int(np.argmax(candidate_returns))
        champion = copy.deepcopy(candidate_models[champion_index]).eval()
        reported_training_return = float(candidate_returns[champion_index])
        champion_id = candidate_ids[champion_index]
        champion_operator = ("parent" if champion_index < self.config.pop_size
                             else events[champion_index - self.config.pop_size]["operator"])
        rl_start = self.train_frames
        self.rollout(self.learner.actor_cpu(), self._seed("training_reset", generation),
                     "rl", noise=True)
        child_and_rl_frames = (self.train_frames - start_frames
                               - self.config.pop_size * self.max_steps)
        assert self.train_frames - rl_start == self.max_steps
        self.update_ddpg(child_and_rl_frames)

        injected_id = None
        if generation % self.config.synch_period == 0:
            worst = int(np.argmin([e["offspring_return"] for e in events])) + 1
            next_population[worst] = copy.deepcopy(self.learner.actor_cpu()).eval()
            injected_id = f"g{generation}-rl-injection"
            next_ids[worst] = injected_id
        self.population, self.ids = next_population, next_ids

        for event in events:
            event["reported_champion"] = bool(event["offspring_id"] == champion_id)
            event["survived_to_next_population"] = bool(event["offspring_id"] in next_ids)
            json_line(offspring_log, event)

        returns = self.report(champion, generation)
        counts = Counter(e["operator"] for e in events)
        synchronize(self.device)
        record = {
            "algorithm": ALGORITHM, "protocol_version": PROTOCOL_VERSION,
            "learner_device": str(self.device), "mode": self.config.mode,
            "environment": self.config.environment, "seed": self.config.seed,
            "features": list(self.config.features or FEATURES),
            "shuffle_features": self.config.shuffle,
            "generation": generation, "train_frames": self.train_frames,
            "evaluation_frames": self.eval_frames, "gradient_updates": self.gradient_updates,
            "training_frames_by_role": dict(self.role_frames),
            "evaluation_return": float(np.mean(returns)),
            "evaluation_episode_returns": returns,
            "reported_training_return": reported_training_return,
            "reported_champion_id": champion_id,
            "reported_champion_operator": champion_operator,
            "population_fitness_mean": float(np.mean(fitness)),
            "population_fitness_median": median,
            "population_fitness_std": float(np.std(fitness)),
            "population_action_diversity": float(np.mean(novelty)),
            "population_progress_feature": progress,
            "operator_counts": {op: counts[op] for op in OPERATORS},
            "operator_mean_feedback": {
                op: (float(np.mean([e["selector_reward"] for e in events
                                    if e["operator"] == op])) if counts[op] else None)
                for op in OPERATORS},
            "selector_total_counts": self.selector.state()["counts"],
            "rl_injection_id": injected_id,
            "probe_sha256": self.probe_hash,
            "elapsed_seconds": time.perf_counter() - self.started,
        }
        expected = generation * 2 * self.config.pop_size * self.max_steps
        if self.train_frames != expected or self.gradient_updates != expected:
            raise AssertionError("Training-interaction/update budget mismatch")
        if sum(self.role_frames.values()) != self.train_frames:
            raise AssertionError("Role frame accounting mismatch")
        return record, champion

    def metadata(self):
        generations = self.config.frames // (2 * self.config.pop_size * self.max_steps)
        return {
            "algorithm": ALGORITHM, "protocol_version": PROTOCOL_VERSION,
            "environment": self.config.environment, "mode": self.config.mode,
            "seed": self.config.seed,
            "features": list(self.config.features or FEATURES),
            "shuffle_features": self.config.shuffle,
            "requested_train_frames": self.config.frames,
            "planned_generations": generations,
            "planned_operator_decisions": (self.config.pop_size - 1) * generations,
            "evaluation_episodes_per_generation": self.config.eval_episodes,
            "threads": self.config.threads, "device": str(self.device),
            "requested_device": self.config.device, "episode_horizon": self.max_steps,
            "population_size": self.config.pop_size,
            "precision": "float32 networks; float64 NumPy selector",
            "selector": {"algorithm": "disjoint LinUCB", "alpha": self.config.alpha,
                         "lambda": self.config.lambda_reg,
                         "features": list(self.config.features or FEATURES),
                         "forced_exploration": True},
            "mutation": {"strength": self.config.mutation_strength,
                         "probability": self.config.mutation_probability},
            "critic_guidance": {"step_size": self.config.critic_step, "normalised": True},
            "feedback": "clip((offspring - parent) / max(pop std, 1), -1, 1)",
            "pairing": "common reset seed for parents and offspring within a generation",
            "updates_per_training_interaction": 1,
            "probe": "<=256 states from first parent episode, fixed for run",
            "probe_sha256": self.probe_hash,
            "initial_networks_sha256": self.initial_state_hash,
            "versions": _versions(("torch", "numpy", "gymnasium", "mujoco")),
            "created_utc": datetime.now(timezone.utc).isoformat(),
        }

    def run(self):
        self.config.output.mkdir(parents=True, exist_ok=True)
        generation_frames = 2 * self.config.pop_size * self.max_steps
        if self.config.frames % generation_frames:
            self.close()
            raise ValueError(f"--frames must be a multiple of {generation_frames}")
        metadata_path = self.config.output / "metadata.json"
        metadata_path.write_text(json.dumps(self.metadata(), indent=2) + "\n")
        generations = self.config.frames // generation_frames
        champion = None
        try:
            with (self.config.output / "metrics.jsonl").open("w") as metrics, \
                 (self.config.output / "offspring.jsonl").open("w") as offspring:
                for generation in range(1, generations + 1):
                    record, champion = self.generation(generation, offspring)
                    json_line(metrics, record)
                    if generation == 1:
                        metadata_path.write_text(json.dumps(self.metadata(), indent=2) + "\n")
            (self.config.output / "selector.json").write_text(
                json.dumps(self.selector.state(), indent=2) + "\n")
            torch.save({
                "population": [a.state_dict() for a in self.population],
                "population_ids": self.ids,
                "reported_champion": champion.state_dict(),
                "actor": {k: v.detach().cpu().clone()
                          for k, v in self.learner.actor.state_dict().items()},
                "critic": {k: v.detach().cpu().clone()
                           for k, v in self.learner.critic.state_dict().items()},
                "selector": self.selector.state(),
                "train_frames": self.train_frames,
                "note": "weights and selector snapshot only, not a resumable checkpoint",
            }, self.config.output / "final_weights.pt")
        finally:
            self.close()
        return {"output": self.config.output, "generations": generations,
                "train_frames": self.train_frames,
                "elapsed_seconds": time.perf_counter() - self.started}

    def close(self):
        self.train_env.close()
        self.eval_env.close()


def run_experiment(config):
    return COSERL(config).run()
