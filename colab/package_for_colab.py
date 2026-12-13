#!/usr/bin/env python3
"""Build a self-contained Google Colab notebook for COS-ERL.

The notebook presents every source file as its own visible, editable ``%%writefile``
cell (no base64 blobs): install, create directories, write each module, then run a
bounded smoke and plot. Run from inside cos-erl/:

    python colab/package_for_colab.py
"""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Source files written into the notebook, one cell each, in dependency-free order.
FILES = [
    "__init__.py",
    "environments/__init__.py",
    "environments/gymnasium_adapter.py",
    "operators/__init__.py",
    "operators/mutation.py",
    "operators/critic_guidance.py",
    "algorithms/__init__.py",
    "algorithms/replay.py",
    "algorithms/seed_manager.py",
    "algorithms/ddpg.py",
    "algorithms/contextual_selector.py",
    "algorithms/fixed_mutation.py",
    "algorithms/fixed_critic.py",
    "algorithms/cos_erl.py",
    "evaluation/__init__.py",
    "evaluation/metrics.py",
    "evaluation/statistics.py",
    "evaluation/plots.py",
    "experiments/launch.py",
    "experiments/configs/smoke.yaml",
    "experiments/configs/baselines.yaml",
    "experiments/configs/ablations.yaml",
    "experiments/configs/intervention.yaml",
    "experiments/configs/budgets.yaml",
    "experiments/configs/thesis_reproduction.yaml",
    "analysis/final_report.py",
    "analysis/context_audit.py",
    "analysis/thesis_reproduction.py",
]


def code_cell(text):
    lines = text.splitlines()
    return {"cell_type": "code", "metadata": {},
            "source": [ln + "\n" for ln in lines], "execution_count": None,
            "outputs": []}


def markdown_cell(text):
    lines = text.splitlines()
    return {"cell_type": "markdown", "metadata": {},
            "source": [ln + "\n" for ln in lines]}


def build_notebook():
    cells = []

    cells.append(markdown_cell(
        "# COS-ERL on Google Colab\n\n"
        "Cell-by-cell reconstruction of the research package. Each module below is its "
        "own editable cell, written to disk with `%%writefile`. Run the cells top to "
        "bottom: install dependencies, unpack the source, run a bounded smoke, and plot.\n\n"
        "Knobs in the final cell: `FRAMES` (2000 = 2 Reacher generations; 100000 = the "
        "full 100-generation run), `SEEDS`, and `DEVICE` (`'cuda'` for the Colab GPU)."))

    cells.append(code_cell(
        "!pip install -q gymnasium[mujoco] matplotlib scipy pyyaml"))

    cells.append(code_cell(
        "!mkdir -p cos-erl/environments cos-erl/operators cos-erl/algorithms "
        "cos-erl/evaluation cos-erl/experiments/configs cos-erl/analysis"))

    for rel in FILES:
        content = (ROOT / rel).read_text()
        cells.append(code_cell(f"%%writefile cos-erl/{rel}\n{content}"))

    cells.append(code_cell(
        "import sys, time\n"
        "from pathlib import Path\n"
        "\n"
        "sys.path.insert(0, '/content/cos-erl')\n"
        "\n"
        "import matplotlib.pyplot as plt\n"
        "from algorithms import COSERL, ExperimentConfig\n"
        "from algorithms.contextual_selector import FEATURE_CONFIGS\n"
        "from evaluation import metrics, plots\n"
        "\n"
        "ENV = 'Reacher-v5'\n"
        "FRAMES = 2000      # 2 generations; 100000 gives the full 100-generation run\n"
        "SEEDS = [57]\n"
        "DEVICE = 'cpu'     # set to 'cuda' to train the DDPG learner on the Colab GPU\n"
        "CONDITIONS = [('mutation', None), ('critic', None), ('random', None),\n"
        "              ('linucb', 'full'), ('linucb', 'context_free')]\n"
        "\n"
        "base = Path('/content/cos-erl/run/smoke')\n"
        "curves, finals, offspring = {}, {}, {}\n"
        "for mode, feat in CONDITIONS:\n"
        "    label = mode if feat is None else f'{mode}_{feat}'\n"
        "    curves[label], finals[label], offspring[label] = [], [], []\n"
        "    for seed in SEEDS:\n"
        "        out = base / ENV / label / f'seed{seed}'\n"
        "        cfg = ExperimentConfig(environment=ENV, frames=FRAMES, seed=seed,\n"
        "                               output=out, mode=mode,\n"
        "                               features=FEATURE_CONFIGS[feat] if feat else None,\n"
        "                               device=DEVICE)\n"
        "        t0 = time.time()\n"
        "        COSERL(cfg).run()\n"
        "        run = metrics.load_run(out)\n"
        "        curves[label].append(metrics.checkpoint_returns(run['metrics']))\n"
        "        finals[label].append(metrics.final_score(run['metrics']))\n"
        "        offspring[label].append(run['offspring'])\n"
        "        print(f'{label} seed={seed}: {time.time()-t0:.1f}s '\n"
        "              f'final={finals[label][-1]:.2f}', flush=True)\n"
        "\n"
        "plots.learning_curves(curves).set_title(ENV)\n"
        "plt.show()\n"
        "plots.final_returns(finals).set_title(ENV)\n"
        "plt.show()\n"
        "plots.operator_allocation(offspring, 'critic').set_title(ENV)\n"
        "plt.show()"))

    cells.append(markdown_cell(
        "## Fresh comparison and optional evaluation\n\n"
        "The smoke checks correctness, not performance. Current artifacts stay under "
        "`/content/cos-erl/run/`. From `/content/cos-erl`, launch the fresh baseline "
        "explicitly with `python experiments/launch.py experiments/configs/baselines.yaml "
        "--jobs 4`: five methods (including intercept-only LinUCB), three tasks, seeds "
        "300-309 and 100,000 training frames each, for 150 runs on CPU with one thread "
        "per run. Adjust workers to the hosted runtime. Do not launch a second "
        "context-free grid. Other available configs are `smoke`, `ablations`, "
        "`intervention`, `budgets` and `thesis_reproduction`; none runs automatically.\n\n"
        "Use `python analysis/final_report.py run/baselines/manifest.json --report "
        "run/baselines/analysis/reproducibility_report.md --out "
        "run/baselines/analysis/reproducibility.csv` for paired baseline reports. "
        "Standalone overall report defaults are under `run/analysis/`.\n\n"
        "The optional `thesis_reproduction.yaml` design has 24 runs. Evaluate its "
        "manifest with `python analysis/thesis_reproduction.py --manifest "
        "run/thesis_reproduction/manifest.json --archive-root /content/thesis_archive "
        "--report run/analysis/revised_thesis.md --output run/analysis/revised_thesis.csv`. "
        "Upload the original thesis `runs/` directory to `/content/thesis_archive` "
        "first; historical artifacts are not embedded. Missing archives fail explicitly. "
        "The revised SeedSequence streams differ from the original offset streams. "
        "Archived reconstruction and fresh performance comparison remain separate; "
        "neither a smoke nor an archive match establishes statistical advantage."))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python",
                           "name": "python3"},
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def main():
    notebook = build_notebook()
    out = ROOT / "colab" / "COS_ERL_Colab.ipynb"
    out.write_text(json.dumps(notebook, indent=1) + "\n")
    n_code = sum(1 for c in notebook["cells"] if c["cell_type"] == "code")
    print(f"wrote {out} ({out.stat().st_size} bytes, "
          f"{len(notebook['cells'])} cells, {n_code} code)")


if __name__ == "__main__":
    main()
