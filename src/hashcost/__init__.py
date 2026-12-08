"""Password hashing cost policy (current build).

The policy keeps one entry per enrolled account and answers a query with the
entry closest to the account's entropy estimate.  The table is compact, but on a
full roster it outgrows the space reserved inside the login service.
"""

from __future__ import annotations

import struct

_MAGIC = b"HC0"
_ENTRY = "<BB"


def fit(samples):
    rows = []
    for s in samples:
        rows.append((int(s["entropy"]), int(s["required"])))
    rows.sort()
    return {"rows": rows}


def _decide(query, rows):
    entropy = int(query["entropy"])
    best = rows[0][1]
    best_d = None
    for row in rows:
        d = abs(row[0] - entropy)
        if best_d is None or d < best_d:
            best_d = d
            best = row[1]
    return best


def score(model, queries):
    rows = model["rows"]
    return [_decide(q, rows) for q in queries]


def serialize(model):
    rows = model["rows"]
    body = bytearray()
    for entropy, cost in rows:
        body.extend(struct.pack(_ENTRY, entropy & 0xFF, cost & 0xFF))
    return _MAGIC + struct.pack("<H", len(rows)) + bytes(body)


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 2:
        raise ValueError("bad policy")
    total = struct.unpack("<H", data[len(_MAGIC):len(_MAGIC) + 2])[0]
    body = data[len(_MAGIC) + 2:]
    size = struct.calcsize(_ENTRY)
    if len(body) != total * size:
        raise ValueError("truncated policy")
    rows = [struct.unpack(_ENTRY, body[i:i + size]) for i in range(0, len(body), size)]
    return {"rows": rows}