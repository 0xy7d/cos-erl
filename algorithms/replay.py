"""Uniform circular replay buffer of transitions (thesis Table 3.2)."""

import random
from collections import namedtuple

Transition = namedtuple("Transition", ("state", "action", "next_state", "reward", "done"))


class ReplayMemory:
    def __init__(self, capacity, seed=0):
        self.capacity = capacity
        self.memory = []
        self.position = 0
        self.rng = random.Random(seed)

    def push(self, *args):
        if len(self.memory) < self.capacity:
            self.memory.append(None)
        self.memory[self.position] = Transition(*args)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        """Uniform minibatch, sampled without replacement within the minibatch."""
        return self.rng.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)
