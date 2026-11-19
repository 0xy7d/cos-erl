"""Normalised critic-guided improvement (thesis Eq 3.18-3.19).

One ascent step on the predicted value of the shared DDPG critic, normalised to a
fixed L2 parameter step. The critic's parameters and gradients stay intact.
"""

import numpy as np
import torch


def critic_guidance_step(actor, critic, states, step_size=0.1, eps=1e-12):
    params = tuple(actor.parameters())
    q = critic(states, actor(states)).mean()
    grads = torch.autograd.grad(q, params, allow_unused=False)
    norm = torch.sqrt(sum(g.square().sum() for g in grads))
    norm_value = float(norm.detach())
    if not (np.isfinite(norm_value) and bool(torch.isfinite(q))):
        raise FloatingPointError("Non-finite critic-guidance objective or gradient")
    denominator = max(norm_value, eps)
    with torch.no_grad():
        for param, grad in zip(params, grads):
            param.add_(grad, alpha=float(step_size) / denominator)
    return float(q.detach()), norm_value
