"""Unit tests for the disjoint LinUCB selector and feature configurations."""

import numpy as np
import pytest

from algorithms.contextual_selector import FEATURE_CONFIGS, FEATURES, OPERATORS, Selector


def test_feature_configs_are_valid_subsets():
    for name, features in FEATURE_CONFIGS.items():
        assert features[0] == "intercept", f"{name} must keep the intercept first"
        assert set(features) <= set(FEATURES), f"{name} uses unknown features"
        assert len(features) == len(set(features)), f"{name} repeats a feature"


def test_forced_exploration_tries_both_arms_first():
    selector = Selector("linucb", FEATURE_CONFIGS["full"], seed=0)
    ctx = [1.0, 0.5, 0.3, 0.1]
    first, _ = selector.choose(ctx)
    selector.update(first, ctx, 0.0)  # feedback lands before the next choice, as in the loop
    second, _ = selector.choose(ctx)
    assert {first, second} == {0, 1}


def test_fixed_and_random_never_update_statistics():
    for mode in ("mutation", "critic", "random"):
        selector = Selector(mode, seed=0)
        before = selector.A.copy()
        selector.update(0, [1.0, 0.5, 0.3, 0.1], 0.5)
        assert np.array_equal(selector.A, before)


def test_linucb_updates_only_selected_arm():
    selector = Selector("linucb", FEATURE_CONFIGS["full"], seed=0)
    ctx = [1.0, 0.5, 0.3, 0.1]
    selector.update(0, ctx, 0.5)
    assert selector.counts[0] == 1 and selector.counts[1] == 0
    assert not np.array_equal(selector.A[0], np.eye(4))
    assert np.array_equal(selector.A[1], np.eye(4))


def test_context_free_uses_only_intercept():
    selector = Selector("linucb", FEATURE_CONFIGS["context_free"], seed=0)
    assert selector.dim == 1
    # The intercept is 1.0 regardless of the other context entries.
    assert np.array_equal(selector.project([1.0, 9.0, 9.0, 9.0]), [1.0])


def test_reward_must_be_bounded():
    selector = Selector("linucb", FEATURE_CONFIGS["full"], seed=0)
    with pytest.raises(ValueError):
        selector.update(0, [1.0, 0.5, 0.3, 0.1], 2.0)


def test_scores_are_finite():
    selector = Selector("linucb", FEATURE_CONFIGS["full"], seed=0)
    ctx = [1.0, 0.5, 0.3, 0.1]
    for _ in range(10):
        _, scores = selector.choose(ctx)
        assert scores is not None and all(np.isfinite(scores))
        selector.update(0, ctx, 0.5)
        selector.update(1, ctx, -0.5)
