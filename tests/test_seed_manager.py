"""Tests for the central seed manager (SeedSequence stream architecture)."""

from algorithms.seed_manager import STREAMS, stream_rng, stream_seed

ENVS = ["HalfCheetah-v5", "Reacher-v5", "Swimmer-v5"]
ROOTS = [57, 67, 100, 101, 102, 103, 104, 105, 106, 107,
         200, 201, 202, 203, 204,
         300, 301, 302, 303, 304, 305, 306, 307, 308, 309]

INIT_STREAMS = ("torch_init", "replay", "ou", "parent_selection", "selector",
                "critic_guidance")


def _positions():
    for g in range(1, 201):
        yield "paired_reset", (g,)
        yield "training_reset", (g,)
        yield "context_shuffle", (g,)
        for j in range(5):
            yield "evaluation", (g, j)
        for s in range(1, 10):
            yield "mutation", (g, s)
    for stream in STREAMS:
        if stream not in ("paired_reset", "training_reset", "context_shuffle",
                          "evaluation", "mutation"):
            yield stream, ()


def test_identical_args_produce_identical_seeds():
    a = stream_seed(57, "HalfCheetah-v5", "paired_reset", 3)
    b = stream_seed(57, "HalfCheetah-v5", "paired_reset", 3)
    assert a == b


def test_different_root_seeds_differ():
    assert stream_seed(57, "HalfCheetah-v5", "paired_reset", 3) != \
        stream_seed(67, "HalfCheetah-v5", "paired_reset", 3)


def test_different_stream_ids_differ():
    assert stream_seed(57, "HalfCheetah-v5", "paired_reset", 3) != \
        stream_seed(57, "HalfCheetah-v5", "evaluation", 3)


def test_different_coordinates_differ():
    assert stream_seed(57, "HalfCheetah-v5", "mutation", 3, 1) != \
        stream_seed(57, "HalfCheetah-v5", "mutation", 3, 2)


def test_repeated_execution_is_deterministic():
    rng1 = stream_rng(57, "Reacher-v5", "selector")
    rng2 = stream_rng(57, "Reacher-v5", "selector")
    assert rng1.standard_normal(20).tolist() == rng2.standard_normal(20).tolist()


def test_no_duplicate_derived_seeds_across_stream_grid():
    seen = {}
    total = 0
    for env in ENVS:
        for root in ROOTS:
            for stream, coords in _positions():
                key = (env, root, stream, coords)
                value = stream_seed(root, env, stream, *coords)
                total += 1
                assert value not in seen, f"collision at {key} vs {seen[value]}"
                seen[value] = key
    assert total > 100_000  # sanity: we enumerated the full coordinate grid


def test_paired_reset_shared_within_generation_and_env_dependent():
    for root in (57, 300):
        for gen in (1, 5, 200):
            s = stream_seed(root, "HalfCheetah-v5", "paired_reset", gen)
            # identical for any repeated derivation (shared by all parents/offspring)
            assert stream_seed(root, "HalfCheetah-v5", "paired_reset", gen) == s
            # different across environments, same root/generation
            assert stream_seed(root, "Reacher-v5", "paired_reset", gen) != s


def test_distinct_replicates_do_not_share_evaluation_seeds():
    a = stream_seed(57, "Reacher-v5", "evaluation", 1, 0)
    b = stream_seed(67, "Reacher-v5", "evaluation", 1, 0)
    assert a != b
