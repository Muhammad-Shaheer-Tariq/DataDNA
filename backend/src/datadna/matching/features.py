"""Shared inference features. Value sets live only during analysis."""

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import combinations, product

import numpy as np

from datadna.profiling.embeddings import embed_column
from datadna.profiling.profiler import profile_dataset
from datadna.profiling.sketches import approximate_jaccard, sketch_column


@dataclass
class Column:
    name: str
    stats: dict
    features: dict
    values: set = field(repr=False)
    compact: set = field(repr=False)
    sketch: object = field(repr=False)
    vector: object = field(repr=False)
    label: str = ""
    confidence: float = 0


def rule(c):
    h = c["header_tokens"]
    for token, label in {
        "id": "id",
        "no": "id",
        "code": "id",
        "city": "city",
        "town": "city",
        "address": "address",
        "phone": "phone",
        "country": "country",
        "email": "email",
        "name": "person_name",
        "date": "date",
        "price": "amount",
        "total": "amount",
        "units": "quantity",
        "postal": "postal_code",
    }.items():
        if token in h:
            return label
    for pattern in ("email", "url", "date", "postal", "uuid", "id", "phone", "currency"):
        if c["pattern_shares"][pattern] > 0.8:
            return {"postal": "postal_code", "uuid": "id", "currency": "amount"}.get(
                pattern, pattern
            )
    return "boolean" if c["dtype"] == "boolean" else "other"


def columns(data, cfg, encoder=None):
    result = {}
    for i, c in enumerate(profile_dataset(data)["columns"]):
        raw = [row[i] for row in data.rows if row[i] is not None]
        vals = {x.strip().casefold() for x in raw}
        length = c["length"] or {"mean": 0}
        features = {
            "length": min(length["mean"], 100) / 20,
            "null": c["null_ratio"],
            "distinct": c["distinct_ratio"],
            "percent": sum(x.endswith("%") for x in raw) / max(1, len(raw)),
            "timestamp": sum("T" in x and ":" in x for x in raw) / max(1, len(raw)),
            "dtype": c["dtype"],
            "rule": rule(c),
            **c["pattern_shares"],
            **c["character_shares"],
            **{"h_" + t: 1 for t in c["header_tokens"]},
        }
        v = embed_column(c["name"], [], encoder)[0].vector
        if encoder and v is None:
            raise RuntimeError("Local header encoder unavailable")
        result[c["name"]] = Column(
            c["name"],
            c,
            features,
            vals,
            {re.sub("[-_ ]", "", x) for x in vals},
            sketch_column(raw, cfg.seed, cfg.sketches),
            v,
        )
    return result


def overlap(a, b):
    return len(a & b) / max(1, len(a | b))


def pair(a, b):
    h, k = (" ".join(x.stats["header_tokens"]) for x in (a, b))
    name = SequenceMatcher(None, h, k).ratio()
    emb = max(0.0, min(1.0, float(np.dot(a.vector, b.vector)))) if a.vector and b.vector else 0.0
    jac = approximate_jaccard(a.sketch, b.sketch)
    return {
        "exact": int(h == k),
        "name": name,
        "embedding": emb,
        "has_embedding": int(a.vector is not None),
        "value": overlap(a.values, b.values),
        "compact": overlap(a.compact, b.compact),
        "minhash": jac if jac is not None else -1,
        "gram": float(np.dot(a.sketch.histogram, b.sketch.histogram))
        if a.sketch.histogram and b.sketch.histogram
        else -1,
        "agreement": int(a.label == b.label),
        "distinct_gap": abs(a.stats["distinct_ratio"] - b.stats["distinct_ratio"]),
        "length_gap": abs(a.features["length"] - b.features["length"]),
    }


def partial(a, b):
    def city(c):
        return c.label == "city" or bool(
            set(c.stats["header_tokens"]) & {"town", "city", "locality"}
        )

    def address(c):
        return "address" in c.stats["header_tokens"] or c.label == "address"

    return (city(a) and address(b)) or (city(b) and address(a))


def candidates(tables):
    for left, right in combinations(tables, 2):
        for a, b in product(tables[left], tables[right]):
            yield f"{left}.{a}", f"{right}.{b}"
