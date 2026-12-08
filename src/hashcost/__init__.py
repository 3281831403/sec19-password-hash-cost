"""Compact password-hashing cost policy.

Enrolled accounts reveal both an entropy estimate and the cost tier that was
actually required for them.  A query, however, carries only the entropy estimate:
the privileged marker that also raises the required tier is not visible at
query time.  The fitted model therefore stores the non-privileged cost schedule
and, separately, whether queries are collectively expected to be privileged;
the latter is a single flag that adds one tier to every prediction when the
privileged population dominates (adding one is better than being off by an
arbitrary amount for the minority).

The schedule itself is almost always a regular staircase over entropy, so the
serialised form keeps it as a short structural formula

    cost(entropy) = base + (entropy - offset) // width

plus a list of explicit exceptions.  A dense per-entropy encoding is also
considered and whichever form is shorter in bytes is emitted, so an irregular
schedule is still represented rather than approximated.
"""

from __future__ import annotations

import struct

_MAGIC = b"HC"
_FLAG_DENSE = 1
_FLAG_PRIV = 2
_MAX_COST = 20
_MAX_WIDTH = 64


def _mode(values):
    counts = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return max(counts.items(), key=lambda item: (item[1], -item[0]))[0]


def _structural(base, offset, width, entropy):
    return base + (entropy - offset) // width


def fit(samples):
    rows = [
        (int(s["entropy"]), int(s["privileged"]), int(s["required"]))
        for s in samples
    ]
    if not rows:
        return {
            "width": 8,
            "offset": 0,
            "base": 0,
            "priv": False,
            "exc": {},
            "dense_e0": 0,
            "dense_costs": None,
        }

    # Cost tier with the invisible marker removed, per entropy estimate.
    observed = {}
    for entropy, privileged, required in rows:
        observed.setdefault(entropy, []).append(required - privileged)
    target = {entropy: _mode(values) for entropy, values in observed.items()}

    # Find the staircase that explains the most entropy points exactly, then
    # prefer the coarsest grid and the smallest offset (all deterministic).
    # Fewer exceptions means a smaller serialised table.
    best = None
    for width in range(1, _MAX_WIDTH + 1):
        for offset in range(width):
            residuals = {
                entropy: cost - (entropy - offset) // width
                for entropy, cost in target.items()
            }
            base = _mode(residuals.values())
            misses = sum(1 for value in residuals.values() if value != base)
            key = (misses, width, offset)
            if best is None or key < best[0]:
                best = (key, width, offset, base)
    _, width, offset, base = best

    exceptions = {}
    for entropy, cost in target.items():
        predicted = _structural(base, offset, width, entropy)
        if cost != predicted:
            exceptions[entropy] = cost

    # Choose whether every query should receive the privileged increment.
    # Score the candidate policies on the enrolled samples themselves; the
    # samples include the marker the queries will not carry.
    def agreement(shift):
        total = 0.0
        for entropy, _, required in rows:
            predicted = _structural(base, offset, width, entropy) + shift
            if entropy in exceptions:
                predicted = exceptions[entropy] + shift
            error = abs(predicted - required)
            if error == 0:
                total += 1.0
            elif error == 1:
                total += 0.5
        return total / len(rows)

    privileged = agreement(1) >= agreement(0)

    return {
        "width": width,
        "offset": offset,
        "base": base,
        "priv": privileged,
        "exc": exceptions,
        "dense_e0": 0,
        "dense_costs": None,
    }


def _cost(model, entropy):
    """Cost tier before the population-level privileged increment."""
    if model["dense_costs"] is not None:
        index = entropy - model["dense_e0"]
        costs = model["dense_costs"]
        if 0 <= index < len(costs):
            return costs[index]
    if entropy in model["exc"]:
        return model["exc"][entropy]
    return _structural(model["base"], model["offset"], model["width"], entropy)


def score(model, queries):
    shift = 1 if model["priv"] else 0
    result = []
    for query in queries:
        cost = _cost(model, int(query["entropy"])) + shift
        result.append(int(min(_MAX_COST, max(0, cost))))
    return result


def _dense_span(model):
    """Entropy range and per-entropy costs for the dense encoding."""
    if model["dense_costs"] is not None:
        start = model["dense_e0"]
        return start, list(model["dense_costs"])
    if not model["exc"]:
        return None
    start = min(model["exc"])
    stop = max(model["exc"])
    costs = [_cost(model, entropy) for entropy in range(start, stop + 1)]
    return start, costs


def _serialize_sparse(model):
    out = bytearray()
    out.extend(_MAGIC)
    out.append(0)
    out.append(model["width"] & 0xFF)
    out.append(model["offset"] & 0xFF)
    out.extend(struct.pack("<b", model["base"]))
    entries = sorted(model["exc"].items())
    out.extend(struct.pack("<h", entries[0][0] if entries else 0))
    out.extend(struct.pack("<H", len(entries)))
    for entropy, cost in entries:
        out.extend(struct.pack("<hB", entropy, cost & 0xFF))
    return out


def _serialize_dense(model):
    span = _dense_span(model)
    if span is None:
        return None
    start, costs = span
    out = bytearray()
    out.extend(_MAGIC)
    out.append(_FLAG_DENSE)
    out.append(model["width"] & 0xFF)
    out.append(model["offset"] & 0xFF)
    out.extend(struct.pack("<b", model["base"]))
    out.extend(struct.pack("<h", start))
    out.extend(struct.pack("<H", len(costs)))
    out.extend(struct.pack("<%dB" % len(costs), *(c & 0xFF for c in costs)))
    return out


def serialize(model):
    flags = _FLAG_PRIV if model["priv"] else 0
    sparse = _serialize_sparse(model)
    dense = _serialize_dense(model)
    candidates = []
    if sparse is not None:
        sparse[2] = flags
        candidates.append(bytes(sparse))
    if dense is not None:
        dense[2] = flags | _FLAG_DENSE
        candidates.append(bytes(dense))
    return min(candidates, key=len)


def deserialize(data):
    data = bytes(data)
    if len(data) < 10 or data[:2] != _MAGIC:
        raise ValueError("bad policy")
    flags = data[2]
    width = data[3]
    offset = data[4]
    base = struct.unpack("<b", data[5:6])[0]
    start = struct.unpack("<h", data[6:8])[0]
    count = struct.unpack("<H", data[8:10])[0]
    body = data[10:]
    if width < 1:
        raise ValueError("bad policy")
    model = {
        "width": width,
        "offset": offset,
        "base": base,
        "priv": bool(flags & _FLAG_PRIV),
        "exc": {},
        "dense_e0": start,
        "dense_costs": None,
    }
    if flags & _FLAG_DENSE:
        if len(body) != count:
            raise ValueError("truncated policy")
        model["dense_costs"] = [min(255, max(0, value)) for value in body]
        return model
    if len(body) != 3 * count:
        raise ValueError("truncated policy")
    for i in range(count):
        entropy, cost = struct.unpack("<hB", body[3 * i:3 * i + 3])
        model["exc"][entropy] = cost
    return model
