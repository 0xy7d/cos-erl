# COS-ERL

Contextual Operator Selection for Evolutionary Reinforcement Learning combines a
population, a shared DDPG learner and an online disjoint-LinUCB operator selector.
All selection conditions use the same training loop. This is research code, not a
general ERL framework, and no performance advantage is guaranteed.

Runtime correctness, archived thesis reconstruction and fresh performance comparison
are separate checks. Smoke runs establish neither performance nor statistical advantage.



## Quick start

From `cos-erl/`, with dependencies installed in `../.venv`:

```bash
python examples/run_single.py --env Reacher-v5 --frames 2000 --seed 300 \
    --mode linucb --features full --output run/demo
# Optional bounded correctness smoke, not a performance comparison:
python experiments/launch.py experiments/configs/smoke.yaml
# Fresh baseline comparison:
./run.sh
```

`./run.sh` defaults only to `baselines`: mutation, critic, random, linucb_full and
linucb_context_free on HalfCheetah-v5, Reacher-v5 and Swimmer-v5, seeds 300-309,
100,000 training frames each (150 runs). Four CPU workers run with one thread per
run. Override concurrency with `JOBS=2 ./run.sh`, or Python with `PY=python ./run.sh`.
Rerun the same command to resume; completed runs are skipped.

All current artifacts live under project-local `run/`, never system `/run`.
The baseline manifest is `run/baselines/manifest.json`; its graphs and paired reports
are under `run/baselines/analysis/`. Historical results are not fresh baseline evidence.

Optional configurations are explicit-only: `./run.sh ablations intervention budgets`
or `./run.sh thesis_reproduction`. They are not launched by default. Intercept-only
LinUCB is already included in the baseline; do not launch a duplicate grid.

`./run.sh budgets` runs the five methods on HalfCheetah and Swimmer at 400,000 frames,
with the same seeds and hyperparameters as the baseline: 100 runs, 20 generations and
180 operator decisions per run. Outputs and paired reports stay in `run/budgets/`;
`run/baselines/` is unchanged. No 1,000,000-frame runs are scheduled. Comparisons use
mean checkpoint return within the same environment and budget; final return remains
secondary. More training does not guarantee that contextual selection will help.

## Analysis

`./run.sh` creates graphs for every selected config and paired reports for `baselines`
and `budgets`. To rerun baseline analysis manually:

```bash
python examples/analyze_results.py run/baselines/manifest.json --out run/baselines/analysis
python analysis/final_report.py run/baselines/manifest.json \
    --report run/baselines/analysis/reproducibility_report.md \
    --out run/baselines/analysis/reproducibility.csv
```

Standalone overall reports default to `run/analysis/`. Paired comparisons align root
seeds within each environment and budget, reject incomplete or conflicting duplicate
runs, and report descriptive bootstrap intervals without multiplicity correction.
A partial manifest does not establish completion of the planned grid. Intervention
sweeps need an explicit reference condition; the shell does not generate their paired
reports automatically.

## Thesis recreation

Validate the original continuous-control archive explicitly:

```bash
python analysis/thesis_reproduction.py \
    --archive-root '/tmp/cos-erl-archive/<archive>/runs'
```

Replace `<archive>` with the retained archive directory. The validator checks the 24
original cells against thesis Tables 4.2-4.4 and writes under `run/analysis/` by default.
Missing or corrupt runs and numerical mismatches fail; existing reports are not
overwritten. Use explicit `--report` and `--output` paths for another evaluation.

The optional `thesis_reproduction` config is a separate 24-run design, not the fresh
150-run baseline. To compare its manifest with the archive, also pass
`--manifest run/thesis_reproduction/manifest.json`. Current SeedSequence streams differ
from the original seed schedule, so identical root labels need not reproduce archived
trajectories. Archive reconstruction is not fresh performance replication; do not tune
against published numbers to remove a mismatch.

## Google Colab

`colab/COS_ERL_Colab.ipynb` is self-contained: it installs dependencies, writes the
source tree through editable cells, runs a bounded five-condition smoke, and plots the results.
It includes the revised seed manager, study configurations and evaluation commands.
Original thesis run artifacts are not embedded; upload them separately to reconstruct
the published tables in Colab. Local notebook execution does not verify a hosted Colab
runtime or GPU performance.
Regenerate it after editing the source with:

```bash
python colab/package_for_colab.py
```

## Tests

```bash
python -m pytest tests/ -q
```

Tests cover selector and operator behavior, seed handling, reporting, reconstruction
and launcher accounting. A passing smoke or test suite is correctness evidence only,
not evidence that COS-ERL outperforms its baselines.
