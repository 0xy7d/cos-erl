# OFFSPRING_DIAGNOSTICS

## Purpose

Establish whether the bandit's immediate, clipped reward predicts actual evolutionary
contribution, and whether mutation and critic guidance have different immediate vs
downstream profiles. The key hypothesis to test is: critic guidance produces more
consistent immediate improvements, while mutation produces fewer but potentially more
valuable offspring that later contribute to the population.

## Instrumented fields

Added to `offspring.jsonl` (one record per offspring decision), preserving `parent_id`
and `offspring_id`:

| Field | Purpose |
|---|---|
| `delta_return` | raw offspring return minus parent return |
| `selector_reward` | existing clipped bandit reward |
| `generation_best_parent_return` | best parent fitness in the generation |
| `beats_parent` | offspring beats its selected parent |
| `beats_best_parent` | offspring beats the generation's best parent |
| `parameter_displacement_l2` | parameter-space intervention magnitude |
| `probe_action_shift_rms` | behavioural displacement on the fixed probe |
| `is_clone` | offspring parameters identical to parent (`displacement == 0`) |
| `reported_champion` | offspring becomes the generation's reported champion |
| `survived_to_next_population` | offspring remains after population construction and RL injection |

`metrics.jsonl` now also records `reported_champion_id` and `reported_champion_operator`.

Cross-generation parent selection is derived by the analysis script (counts an
offspring's `offspring_id` occurrences as `parent_id` in the following generation), so
no extra instrumentation is required.

## Analysis

```bash
python analysis/offspring_diagnostics.py runs_seedplan_v2/baselines/manifest.json \
  --csv analysis/offspring_diagnostics.csv
```

Aggregates per run first (offspring are not independent replicates), then across root
seeds, and reports per (environment, operator): count, mean/median/std/p90/p95 raw
improvement, beats-parent rate, beats-best-parent rate, champion rate, next-generation
parent-selection rate and mean count, clone rate, mean parameter displacement, mean
behavioural shift, and mean selector reward.

## Smoke demonstration (illustrative only)

A two-generation Reacher smoke (18 offspring, one seed) confirms the fields and tool,
but is far too small for conclusions:

| Operator | n | mean delta | beats parent | clone rate | mean displacement |
|---|---|---|---|---|---|
| critic | 14 | +0.16 | 0.57 | 0.00 | 0.100 |
| mutation | 4 | -1.66 | 0.00 | 0.25 | 5.886 |

This is consistent with the magnitude asymmetry already noted in the thesis (critic step
L2 = 0.1, mutation displacement larger and variable), but it is a single seed and cannot
support a finding.

## Findings

**PENDING** - populates after the Phase 6 confirmatory run. The hypothesis (consistent
critic vs sparse-but-valuable mutation) is to be resolved with offspring-level evidence
across ten confirmatory seeds per condition, not assumed.
