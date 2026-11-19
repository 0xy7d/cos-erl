# SEED_AUDIT

Central seed management via `numpy.random.SeedSequence` (`algorithms/seed_manager.py`). Every stream derives from (root seed, environment, stream id, coordinates); string ids map through SHA-256, never Python's builtin `hash()`.

## Scope audited

- Environments: HalfCheetah-v5, Reacher-v5, Swimmer-v5
- Root seeds: 25 (57, 67, 100, 101, 102, 103, 104, 105, 106, 107, 200, 201, 202, 203, 204, 300, 301, 302, 303, 304, 305, 306, 307, 308, 309)
- Generation range: 1..200 (upper-bounds the 1,000,000-frame locomotion budget at 50 generations and Reacher's 100)
- Offspring slots: 1..9; evaluation episodes: 0..4
- Total (stream, position, env, seed) combinations checked: **255,450**

## Streams

| Stream | Purpose | Positions audited |
|---|---|---|
| `torch_init` | initial population and learner networks | 75 |
| `replay` | DDPG minibatch selection | 75 |
| `ou` | learner exploration noise | 75 |
| `parent_selection` | tournament selection | 75 |
| `selector` | LinUCB and random-arm choices | 75 |
| `critic_guidance` | guidance-state sampling | 75 |
| `mutation` | per-offspring mutation randomness | 135,000 |
| `context_shuffle` | shuffled-feature control | 15,000 |
| `training_reset` | learner rollout environment resets | 15,000 |
| `paired_reset` | parent and offspring comparisons within a generation | 15,000 |
| `evaluation` | checkpoint reporting episodes | 75,000 |

`paired_reset` derives from (root seed, environment, generation) only, so every parent and offspring within a generation shares one reset seed, and every condition with the same root seed shares the same paired-reset and evaluation schedule. Distinct root seeds and environments never collide.

## RESULT: PASS

No duplicate derived seed across 255,450 audited positions. Determinism is guaranteed by SeedSequence; see `tests/test_seed_manager.py`.
