"""Internal sample-based sketches. No containment or join inference."""

import heapq
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from hashlib import blake2b, shake_256
from struct import iter_unpack

from datadna.config import SketchConfig


@dataclass(frozen=True)
class Sketch:
    seed: int
    config: SketchConfig
    sample_count: int
    capped: bool
    signature: tuple[int, ...] | None
    histogram: tuple[float, ...] | None
    version: str = "bottom-k-v1"


def _sample(values: Iterable[str | None], seed: int, limit: int) -> tuple[list[str], bool]:
    """Keep the lowest seeded ranks. The rejection threshold only decreases."""
    heap: list[tuple[int, str]] = []
    selected: set[str] = set()
    capped = False
    for raw in values:
        # Only trim and case-fold. Never parse numbers or remove punctuation.
        value = (raw or "").strip().casefold()
        if not value or value in selected:
            continue
        digest = blake2b(f"sample:{seed}:{value}".encode(), digest_size=16).digest()
        item = (-int.from_bytes(digest, "big"), value)
        if len(heap) == limit:
            capped = True
            if item <= heap[0]:
                continue
            selected.remove(heapq.heapreplace(heap, item)[1])
        else:
            heapq.heappush(heap, item)
        selected.add(value)
    return [v for _, v in sorted(heap, reverse=True)], capped


def _signature(values: Sequence[str], seed: int, size: int) -> tuple[int, ...] | None:
    if not values:
        return None
    minima = [2**64 - 1] * size
    for value in values:
        # Each disjoint 64-bit output lane supplies a pseudorandom permutation rank.
        ranks = shake_256(f"minhash:{seed}:{value}".encode()).digest(8 * size)
        for index, (rank,) in enumerate(iter_unpack(">Q", ranks)):
            if rank < minima[index]:
                minima[index] = rank
    return tuple(minima)


def _histogram(values: Sequence[str], seed: int, bins: int) -> tuple[float, ...] | None:
    counts = [0] * bins
    prefix = blake2b(f"grams:{seed}:".encode(), digest_size=8)
    for value in values:
        for n in (2, 3, 4):
            for i in range(len(value) - n + 1):
                digest = prefix.copy()
                digest.update(value[i : i + n].encode())
                counts[int.from_bytes(digest.digest(), "big") % bins] += 1
    norm = math.hypot(*counts)
    return tuple(x / norm for x in counts) if norm else None


def _build(values: Sequence[str], capped: bool, seed: int, config: SketchConfig) -> Sketch:
    return Sketch(
        seed,
        config,
        len(values),
        capped,
        _signature(values, seed, config.permutations),
        _histogram(values, seed, config.bins),
    )


def sketch_column(values: Iterable[str | None], seed: int, config: SketchConfig) -> Sketch:
    """Build a sketch without retaining sampled strings."""
    sample, capped = _sample(values, seed, config.max_distinct)
    return _build(sample, capped, seed, config)


def approximate_jaccard(left: Sketch, right: Sketch) -> float | None:
    """Estimate Jaccard of sampled distinct sets only. None means unavailable."""
    if (left.version, left.seed, left.config) != (right.version, right.seed, right.config):
        return None
    if not left.signature or not right.signature:
        return None
    return sum(a == b for a, b in zip(left.signature, right.signature, strict=True)) / len(
        left.signature
    )
