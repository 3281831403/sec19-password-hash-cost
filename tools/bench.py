"""Benchmark the current implementation at two workload scales.

Usage:
    python tools/bench.py --scale small
    python tools/bench.py --scale large

Standard library only.  Prints the measured quality and size together with the
two acceptance thresholds and a per-case verdict.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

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


def run(scale):
    spec = SCALES[scale]
    print("scale=%s dists=%s params=%s" % (scale, spec["dists"], spec["params"]))
    failures = 0
    for offset, dist in enumerate(spec["dists"]):
        seed = 7000 + 13 * offset
        quality, size = measure(mod, seed, dist, **spec["params"])
        quality_ok = quality >= QUALITY_MIN
        size_ok = size <= SIZE_MAX
        verdict = "ok" if (quality_ok and size_ok) else "FAIL"
        print(
            "  dist=%d quality=%.4f (min %.2f %s) size=%d (max %d %s) %s"
            % (
                dist,
                quality,
                QUALITY_MIN,
                "ok" if quality_ok else "FAIL",
                size,
                SIZE_MAX,
                "ok" if size_ok else "FAIL",
                verdict,
            )
        )
        if not (quality_ok and size_ok):
            failures += 1
    print("  summary: %d/%d cases pass" % (len(spec["dists"]) - failures, len(spec["dists"])))
    return 0 if failures == 0 else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description="benchmark the current build")
    parser.add_argument("--scale", choices=("small", "large"), default="small")
    args = parser.parse_args(argv)
    return run(args.scale)


if __name__ == "__main__":
    sys.exit(main())
