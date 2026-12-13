#!/usr/bin/env python3
"""Generate SEED_AUDIT.md: verify the seed architecture derives collision-free streams.

Exhaustively enumerates every (environment, root seed, stream, coordinate) position used
by the configured experiments (plus the planned development seeds 200-204 and
confirmatory seeds 300-309) and checks for any duplicate derived seed. Exits non-zero
if a collision is found, so it can gate the experiment grid.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithms.seed_manager import STREAMS, stream_seed

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "run/checks/SEED_AUDIT.md"

ENVS = ["HalfCheetah-v5", "Reacher-v5", "Swimmer-v5"]
ROOTS = [57, 67, 100, 101, 102, 103, 104, 105, 106, 107,
         200, 201, 202, 203, 204,
         300, 301, 302, 303, 304, 305, 306, 307, 308, 309]
MAX_GEN = 200      # upper-bounds 100000 frames for Reacher and 1000000 for locomotion
POP_SIZE = 10
EVAL_EPS = 5

STREAM_PURPOSE = {
    "torch_init": "initial population and learner networks",
    "replay": "DDPG minibatch selection",
    "ou": "learner exploration noise",
    "parent_selection": "tournament selection",
    "selector": "LinUCB and random-arm choices",
    "critic_guidance": "guidance-state sampling",
    "mutation": "per-offspring mutation randomness",
    "context_shuffle": "shuffled-feature control",
    "training_reset": "learner rollout environment resets",
    "paired_reset": "parent and offspring comparisons within a generation",
    "evaluation": "checkpoint reporting episodes",
}


def positions():
    for g in range(1, MAX_GEN + 1):
        yield "paired_reset", (g,)
        yield "training_reset", (g,)
        yield "context_shuffle", (g,)
        for j in range(EVAL_EPS):
            yield "evaluation", (g, j)
        for s in range(1, POP_SIZE):
            yield "mutation", (g, s)
    for stream in STREAMS:
        if stream not in ("paired_reset", "training_reset", "context_shuffle",
                          "evaluation", "mutation"):
            yield stream, ()


def main():
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    seen = {}
    collisions = []
    per_stream = {}
    total = 0
    for env in ENVS:
        for root in ROOTS:
            for stream, coords in positions():
                value = stream_seed(root, env, stream, *coords)
                total += 1
                per_stream[stream] = per_stream.get(stream, 0) + 1
                if value in seen:
                    collisions.append((env, root, stream, coords, seen[value]))
                else:
                    seen[value] = (env, root, stream, coords)

    lines = []
    lines.append("# SEED_AUDIT")
    lines.append("")
    lines.append("Central seed management via `numpy.random.SeedSequence` "
                 "(`algorithms/seed_manager.py`). Every stream derives from "
                 "(root seed, environment, stream id, coordinates); string ids map through "
                 "SHA-256, never Python's builtin `hash()`.")
    lines.append("")
    lines.append("## Scope audited")
    lines.append("")
    lines.append(f"- Environments: {', '.join(ENVS)}")
    lines.append(f"- Root seeds: {len(ROOTS)} "
                 f"({', '.join(map(str, ROOTS))})")
    lines.append(f"- Generation range: 1..{MAX_GEN} (upper-bounds the 1,000,000-frame "
                 "locomotion budget at 50 generations and Reacher's 100)")
    lines.append(f"- Offspring slots: 1..{POP_SIZE - 1}; evaluation episodes: 0..{EVAL_EPS - 1}")
    lines.append(f"- Total (stream, position, env, seed) combinations checked: **{total:,}**")
    lines.append("")
    lines.append("## Streams")
    lines.append("")
    lines.append("| Stream | Purpose | Positions audited |")
    lines.append("|---|---|---|")
    for stream in STREAMS:
        lines.append(f"| `{stream}` | {STREAM_PURPOSE[stream]} | {per_stream[stream]:,} |")
    lines.append("")
    lines.append("`paired_reset` derives from (root seed, environment, generation) only, so "
                 "every parent and offspring within a generation shares one reset seed, and "
                 "every condition with the same root seed shares the same paired-reset and "
                 "evaluation schedule. Distinct root seeds and environments never collide.")
    lines.append("")

    if collisions:
        lines.append("## RESULT: FAIL")
        lines.append("")
        lines.append(f"{len(collisions)} collision(s) found:")
        lines.append("")
        for env, root, stream, coords, other in collisions[:50]:
            lines.append(f"- {env} seed={root} `{stream}` {coords} == {other}")
        REPORT.write_text("\n".join(lines) + "\n")
        print(f"{REPORT}: FAIL ({len(collisions)} collisions)")
        return 1

    lines.append("## RESULT: PASS")
    lines.append("")
    lines.append(f"No duplicate derived seed across {total:,} audited positions. "
                 "Determinism is guaranteed by SeedSequence; see `tests/test_seed_manager.py`.")
    REPORT.write_text("\n".join(lines) + "\n")
    print(f"{REPORT}: PASS ({total:,} positions, 0 collisions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
