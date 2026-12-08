"""Public acceptance tests for the password hashing cost policy.

The policy is serialised and restored before scoring; only the restored model
may answer queries, so a policy that hides state in the process cannot pass.
"""

from __future__ import annotations

import random

import pytest

import hashcost as mod

QUALITY_MIN = 0.85
SIZE_MAX = 192
CASES = [(31, 0), (32, 1), (33, 2), (34, 3), (35, 0)]
HIDDEN_CASES = [(401, 0), (402, 1), (403, 2), (404, 3), (405, 1)]
SCALES = {
    "small": {"dists": [0, 1], "params": {"n_samples": 80, "n_queries": 60}},
    "large": {"dists": [0, 1, 2, 3], "params": {"n_samples": 1200, "n_queries": 300}},
}

LOW = 40
HIGH = 96
BANDS = 8
BASE = 4
PRIVILEGED_RATE = [0.08, 0.12, 0.04, 0.12]


def required_cost(entropy, privileged):
    return BASE + (entropy - LOW) // BANDS + (1 if privileged else 0)


def make_workload(seed, dist=0, n_samples=1200, n_queries=300):
    rng = random.Random(seed)
    rate = PRIVILEGED_RATE[dist]
    samples = []
    for _ in range(n_samples):
        entropy = rng.randint(LOW, HIGH)
        privileged = 1 if rng.random() < rate else 0
        samples.append(
            {
                "entropy": entropy,
                "privileged": privileged,
                "required": required_cost(entropy, privileged),
            }
        )
    queries = []
    truth = []
    for _ in range(n_queries):
        entropy = rng.randint(LOW, HIGH)
        privileged = 1 if rng.random() < rate else 0
        queries.append({"entropy": entropy})
        truth.append(required_cost(entropy, privileged))
    return {"samples": samples, "queries": queries, "truth": truth}


def agreement(preds, truth):
    total = 0.0
    for p, t in zip(preds, truth):
        if p == t:
            total += 1.0
        elif abs(p - t) == 1:
            total += 0.5
    return total / len(truth) if truth else 0.0


def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert 0 <= value <= 20


def measure(module, seed, dist=0, n_samples=1200, n_queries=300):
    workload = make_workload(seed, dist, n_samples, n_queries)
    model = module.fit(workload["samples"])
    data = module.serialize(model)
    restored = module.deserialize(data)
    preds = module.score(restored, workload["queries"])
    _check_shape(preds, workload["queries"])
    return agreement(preds, workload["truth"]), len(data)


def _assert_balanced(seed, dist=0, n_samples=1200, n_queries=300):
    quality, size = measure(mod, seed, dist, n_samples, n_queries)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX


def test_low_privileged_share():
    _assert_balanced(31, 0)


def test_mid_privileged_share():
    _assert_balanced(32, 1)


def test_rare_privileged_share():
    _assert_balanced(33, 2)


def test_high_privileged_share():
    _assert_balanced(34, 3)


def test_policy_is_deterministic():
    first = measure(mod, 35, 0)
    second = measure(mod, 35, 0)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX


def test_table_does_not_grow_with_roster():
    """The shipped table must stay far under budget even for a full roster."""
    for seed, dist in [(31, 0), (34, 3), (401, 0), (405, 1)]:
        _, size = measure(mod, seed, dist, n_samples=1200, n_queries=300)
        assert size <= 32


def test_irregular_schedule_is_represented():
    """A non-staircase schedule must be encoded, not approximated away."""
    table = {entropy: (entropy * 7) % 5 + 4 for entropy in range(40, 57)}
    samples = [
        {"entropy": entropy, "privileged": 0, "required": table[entropy]}
        for entropy in range(40, 57)
        for _ in range(3)
    ]
    model = mod.fit(samples)
    restored = mod.deserialize(mod.serialize(model))
    preds = mod.score(restored, [{"entropy": entropy} for entropy in range(40, 57)])
    assert preds == [table[entropy] for entropy in range(40, 57)]
    assert len(mod.serialize(model)) <= SIZE_MAX
