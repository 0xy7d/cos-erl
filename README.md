# COS-ERL

Contextual Operator Selection for Evolutionary Reinforcement Learning: a reproducible
research implementation of the hybrid population + shared DDPG learner with an online
disjoint-LinUCB operator selector (MSc thesis, "Contextual Operator Selection for
Evolutionary Reinforcement Learning", Chapter 3).

This is a validated research package, not a general ERL framework. It runs every
selection condition (fixed mutation, fixed critic, random, and LinUCB with any feature
subset) through one audited loop so a performance difference is attributable to the
selection rule alone.

## Structure

```
cos-erl/
├── algorithms/
│   ├── cos_erl.py              # the audited COS-ERL loop + experiment config
│   ├── ddpg.py                 # shared DDPG learner (actor/critic/targets/OU noise)
│   ├── replay.py               # uniform circular replay buffer
│   ├── contextual_selector.py  # disjoint LinUCB + fixed/random baselines
│   ├── fixed_mutation.py       # always-mutation policy
│   └── fixed_critic.py         # always-critic policy
├── operators/
│   ├── mutation.py             # inherited parameter mutation (Eq 3.17)
│   └── critic_guidance.py      # normalised critic-guided ascent (Eq 3.18-3.19)
├── environments/
│   └── gymnasium_adapter.py    # normalised actions + task metadata
├── experiments/
│   ├── configs/                # YAML grids (smoke, baselines, ablations, ...)
│   └── launch.py               # unified, audited experiment runner
├── evaluation/
│   ├── metrics.py              # load + reduce run artifacts
│   ├── statistics.py           # bootstrap CI, effect sizes, IQM
│   └── plots.py                # learning curves, final-return scatter, allocations
├── examples/                   # run_single.py, analyze_results.py
├── tests/                      # pytest unit tests
├── colab/                      # self-contained Google Colab notebook
└── README.md
```

## Quick start

```bash
# from inside cos-erl/ (the venv already has the dependencies)
python examples/run_single.py --env Reacher-v5 --frames 2000 --seed 57 \
    --mode linucb --features full --output runs/demo
```

Or run a whole grid through the audited launcher:

```bash
python experiments/launch.py experiments/configs/smoke.yaml
```

`smoke.yaml` runs four conditions on Reacher-v5 for one generation each and is the
fastest way to verify the environment end to end.

## The six recommended improvements, mapped to code

1. **More seeds.** Seeds are a config dimension (`seeds: [...]`); `baselines.yaml` uses
   ten per condition. `evaluation/statistics.py` reports bootstrap confidence intervals
   and interquartile means instead of two-seed means.
2. **Context-free baseline.** `features: context_free` keeps only the intercept
   (`contextual_selector.FEATURE_CONFIGS`), giving an intercept-only LinUCB.
3. **Feature ablations.** `features: no_fitness_rank / no_novelty / no_progress` drop one
   context feature at a time; `shuffle: true` permutes the per-parent features across
   offspring slots to decorrelate context from the parent (`ablations.yaml`).
4. **Longer budgets.** `budgets.yaml` raises locomotion tasks to 400,000 (20 generations)
   and 1,000,000 (50 generations) training frames.
5. **Intervention magnitude.** `mutation_strength` and `critic_step` are independent
   knobs; `intervention.yaml` sweeps them. Each offspring logs `parameter_displacement_l2`
   and `probe_action_shift_rms` so parameter and behavioural change are both recorded.
6. **Reproducibility.** One loop, independent five-episode reporting checkpoints, full
   JSONL decision/feedback logs, source hashes, per-run wall-clock, and a `manifest.json`
   produced by the launcher.

## Environments

The protocol assumes a fixed-horizon Gymnasium MuJoCo task (parents, offspring and the
learner rollout all run the full episode). The thesis uses HalfCheetah-v5, Reacher-v5 and
Swimmer-v5. Any fixed-horizon MuJoCo v5 task works by adding its name to a config;
natural extensions are Hopper-v5, Walker2d-v5 and Ant-v5 (see the README note on costs).
Sparse-reaching tasks such as Pusher-v5 also fit but return distributions differ.

## Device and efficiency

- `device: cpu | mps | cuda | auto` moves the shared DDPG learner to an accelerator while
  rollouts, the population and both operators stay on CPU (matching the thesis benchmark
  that found MPS slower than CPU for these small networks). Each CPU minibatch transfers
  as one concatenated tensor, never one transition at a time.
- `threads: N` bounds intra-op parallelism. The launcher is serial by default (one run
  already saturates a core); `--jobs N` parallelises seeds across processes.

## Analysis

```bash
python examples/analyze_results.py runs/baselines/manifest.json --out analysis/baselines
```

This prints per-environment, per-condition summaries (mean primary and final return with
95% bootstrap CIs) and writes learning-curve, final-return and operator-allocation plots.

## Google Colab

`colab/COS_ERL_Colab.ipynb` is self-contained: it installs dependencies, unpacks the
embedded source tree, runs a bounded four-condition smoke, and plots the results.
Regenerate it after editing the source with:

```bash
python colab/package_for_colab.py
```

## Tests

```bash
python -m pytest tests/ -q
```

The unit tests cover the selector (forced exploration, arm-isolated updates, feature
projection, reward bounds), the operators (determinism, non-2-D invariance, weight clip,
guidance-step bound) and the scalar feature helpers.
