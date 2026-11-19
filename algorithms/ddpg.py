"""Shared DDPG learner: actor/critic networks, targets and replay updates (thesis 3.3).

Networks stay in float32. When an accelerator is requested the whole learner moves
there, and each CPU minibatch is transferred in one concatenated tensor (never one
transition at a time). Population policies, rollouts and operators remain on CPU.
"""

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam


def soft_update(target, source, tau):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(tp.data * (1.0 - tau) + sp.data * tau)


def hard_update(target, source):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.copy_(sp.data)


class LayerNorm(nn.Module):
    def __init__(self, features, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(features))
        self.beta = nn.Parameter(torch.zeros(features))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        std = x.std(-1, keepdim=True)
        return self.gamma * (x - mean) / (std + self.eps) + self.beta


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, use_ln=True, init=False):
        super().__init__()
        self.w_l1 = nn.Linear(state_dim, 128)
        self.w_l2 = nn.Linear(128, 128)
        self.w_out = nn.Linear(128, action_dim)
        self.lnorm1 = LayerNorm(128) if use_ln else None
        self.lnorm2 = LayerNorm(128) if use_ln else None
        if init:  # learner actor: smaller initial output scale
            self.w_out.weight.data.mul_(0.1)
            self.w_out.bias.data.mul_(0.1)

    def forward(self, x):
        x = self.w_l1(x)
        if self.lnorm1 is not None:
            x = self.lnorm1(x)
        x = torch.tanh(x)
        x = self.w_l2(x)
        if self.lnorm2 is not None:
            x = self.lnorm2(x)
        x = torch.tanh(x)
        return torch.tanh(self.w_out(x))


class Critic(nn.Module):
    def __init__(self, state_dim, action_dim, use_ln=True):
        super().__init__()
        self.w_state_l1 = nn.Linear(state_dim, 200)
        self.w_action_l1 = nn.Linear(action_dim, 200)
        self.w_l2 = nn.Linear(400, 300)
        self.lnorm2 = LayerNorm(300) if use_ln else None
        self.w_out = nn.Linear(300, 1)
        self.w_out.weight.data.mul_(0.1)
        self.w_out.bias.data.mul_(0.1)

    def forward(self, state, action):
        out = torch.cat(
            (F.elu(self.w_state_l1(state)), F.elu(self.w_action_l1(action))), dim=1)
        out = self.w_l2(out)
        if self.lnorm2 is not None:
            out = self.lnorm2(out)
        out = F.elu(out)
        return self.w_out(out)


class DDPG:
    def __init__(self, state_dim, action_dim, device=None, gamma=0.99, tau=0.001,
                 use_ln=True, use_done_mask=True):
        self.device = torch.device(device) if device is not None else torch.device("cpu")
        self.gamma = gamma
        self.tau = tau
        self.use_done_mask = use_done_mask
        self.actor = Actor(state_dim, action_dim, use_ln, init=True)
        self.actor_target = Actor(state_dim, action_dim, use_ln, init=True)
        self.critic = Critic(state_dim, action_dim, use_ln)
        self.critic_target = Critic(state_dim, action_dim, use_ln)
        if self.device.type != "cpu":
            for model in (self.actor, self.actor_target, self.critic, self.critic_target):
                model.to(self.device)
        hard_update(self.actor_target, self.actor)
        hard_update(self.critic_target, self.critic)
        self.actor_optim = Adam(self.actor.parameters(), lr=5e-5)
        self.critic_optim = Adam(self.critic.parameters(), lr=5e-4)
        self.loss = nn.MSELoss()

    def update_parameters(self, batch):
        state = torch.cat(batch.state)
        action = torch.cat(batch.action)
        reward = torch.cat(batch.reward)
        next_state = torch.cat(batch.next_state)
        done = torch.cat(batch.done).float() if self.use_done_mask else None
        if self.device.type != "cpu":
            state = state.to(self.device)
            action = action.to(self.device)
            reward = reward.to(self.device)
            next_state = next_state.to(self.device)
            done = done.to(self.device) if done is not None else None
        with torch.no_grad():
            next_q = self.critic_target(next_state, self.actor_target(next_state))
            if self.use_done_mask:
                next_q = next_q * (1.0 - done)
            target_q = reward + self.gamma * next_q
        self.critic_optim.zero_grad()
        critic_loss = self.loss(self.critic(state, action), target_q)
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), 10)
        self.critic_optim.step()
        self.actor_optim.zero_grad()
        policy_loss = -self.critic(state, self.actor(state)).mean()
        policy_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 10)
        self.actor_optim.step()
        soft_update(self.actor_target, self.actor, self.tau)
        soft_update(self.critic_target, self.critic, self.tau)

    def actor_cpu(self):
        return self.actor if self.device.type == "cpu" else copy.deepcopy(self.actor).cpu().eval()

    def critic_cpu(self):
        return self.critic if self.device.type == "cpu" else copy.deepcopy(self.critic).cpu().eval()


class OUNoise:
    def __init__(self, action_dim, scale=0.3, mu=0.0, theta=0.15, sigma=0.2, seed=0):
        self.scale = scale
        self.mu = mu
        self.theta = theta
        self.sigma = sigma
        self.state = np.ones(action_dim) * mu
        self.rng = np.random.default_rng(seed)

    def reset(self):
        self.state = np.ones_like(self.state) * self.mu

    def noise(self):
        self.state = (self.state
                      + self.theta * (self.mu - self.state)
                      + self.sigma * self.rng.standard_normal(len(self.state)))
        return self.state * self.scale
