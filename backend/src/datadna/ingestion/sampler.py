"""Uniform reservoir sampling of validated records, retaining input order."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from random import Random

Row = tuple[str | None, ...]


@dataclass(frozen=True)
class Dataset:
    headers: tuple[str, ...]
    total_rows: int
    rows: tuple[Row, ...] = field(repr=False)

    @property
    def sampled_rows(self) -> int:
        return len(self.rows)


def sample(names: tuple[str, ...], rows: Iterable[Row], limit: int, seed: int) -> Dataset:
    """Consume every record even after the reservoir fills."""
    if limit < 1:
        raise ValueError("Sample size must be positive")
    rng = Random(seed)
    kept: list[tuple[int, Row]] = []
    total = 0
    for total, row in enumerate(rows, 1):
        if total <= limit:
            kept.append((total, row))
        else:
            index = rng.randrange(total)
            if index < limit:
                kept[index] = (total, row)
    return Dataset(names, total, tuple(row for _, row in sorted(kept)))
