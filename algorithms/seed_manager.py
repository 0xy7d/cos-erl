"""Central seed management via numpy.random.SeedSequence.

Every random stream derives deterministically from (root seed, environment, stream
identifier, coordinates). String identifiers map to stable ints through SHA-256, not
Python's builtin ``hash()`` (which is salted per process), so seeds are reproducible
across processes, machines and Python versions.

Two accessors:

  stream_seed(root, env, stream, *coords) -> int
      A stable 64-bit seed for interfaces that need an integer:
      Gymnasium ``env.reset(seed=...)``, ``torch.manual_seed``, ``random.Random``.

  stream_rng(root, env, stream, *coords) -> numpy.random.Generator
      A wide NumPy generator (full SeedSequence keys) for NumPy RNG streams.

The paired-reset stream deliberately derives from (root seed, environment, generation)
only, so every parent and offspring within a generation shares one environment reset
seed, and every experimental condition with the same root seed shares the same
paired-reset and evaluation schedule.
"""

import hashlib

import numpy as np

# Named RNG streams. Keep in sync with the stream table in SEED_AUDIT.md.
STREAMS = (
    "torch_init",
    "replay",
    "ou",
    "parent_selection",
    "selector",
    "critic_guidance",
    "mutation",
    "context_shuffle",
    "training_reset",
    "paired_reset",
    "evaluation",
)


def _name_id(value):
    if isinstance(value, int):
        return value
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def _sequence(root_seed, env, stream, *coords):
    entropy = [int(root_seed), _name_id(env), _name_id(stream)]
    entropy.extend(_name_id(c) for c in coords)
    return np.random.SeedSequence(entropy)


def stream_seed(root_seed, env, stream, *coords):
    """Stable 64-bit integer seed for a named stream and position."""
    state = _sequence(root_seed, env, stream, *coords).generate_state(2, dtype=np.uint32)
    return int(state[0]) << 32 | int(state[1])


def stream_rng(root_seed, env, stream, *coords):
    """Wide NumPy generator for a named stream and position."""
    return np.random.default_rng(_sequence(root_seed, env, stream, *coords))
