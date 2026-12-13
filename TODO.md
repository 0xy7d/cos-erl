# Remaining work

Code and tests are complete (84 tests pass). What remains is experimental
execution and write-up, all against **fresh** artifacts only. Historical or
smoke runs are not baseline evidence.

## 1. Fresh baseline grid

```bash
./run.sh            # baselines only, 150 runs
```

Five methods (mutation, critic, random, linucb_full, linucb_context_free) on
HalfCheetah-v5, Reacher-v5, Swimmer-v5, seeds 300-309, 100,000 frames each.
Four CPU workers; resumable. No run is evidence until the full 150-run grid
completes and the manifest is whole.

## 2. Budget extension

```bash
./run.sh budgets    # 100 runs at 400,000 frames
```

Same methods on HalfCheetah and Swimmer at 400k frames, same seeds and
hyperparameters. No 1,000,000-frame runs are scheduled.

## 3. Thesis archive reconstruction

```bash
python analysis/thesis_reproduction.py \
    --archive-root '/tmp/cos-erl-archive/<archive>/runs'
```

Validates the 24 original cells against thesis Tables 4.2-4.4. Supply the
retained archive directory. Current SeedSequence streams differ from the
original schedule, so identical root labels need not reproduce archived
trajectories; do not tune against published numbers to remove a mismatch.

## 4. Optional fresh thesis-sized design

```bash
./run.sh thesis_reproduction   # 24 runs, seeds 57/67
```

Separate from the 150-run baseline. Compare its manifest with the archive
explicitly via `--manifest run/thesis_reproduction/manifest.json`.

## 5. Diagnostics and audit

- Offspring diagnostics (immediate vs downstream contribution per operator):
  `python analysis/offspring_diagnostics.py run/baselines/manifest.json --csv run/baselines/analysis/offspring_diagnostics.csv`
- Context/outcome audit (observational, not causal):
  `python analysis/context_audit.py run/baselines/manifest.json`

The critic-vs-mutation hypothesis is a question to test, not an assumed finding.

## 6. Paired reports

`./run.sh` generates paired reproducibility reports for `baselines` and
`budgets` automatically. To rerun manually:

```bash
python analysis/final_report.py run/baselines/manifest.json \
    --report run/baselines/analysis/reproducibility_report.md \
    --out run/baselines/analysis/reproducibility.csv
```

Comparisons use mean checkpoint return within the same environment and budget;
final return is secondary. Descriptive bootstrap intervals, no multiplicity
correction. Intervention sweeps need an explicit reference condition.

## 7. Write-up

Report results from fresh artifacts only. State completion status of each grid
explicitly; a partial manifest does not establish completion.
