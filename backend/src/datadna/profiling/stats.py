"""Physical statistics on sampled strings, with no parsing of dates or identifiers."""

import math
import re
from collections import Counter
from collections.abc import Sequence
from statistics import mean, pstdev

NUMBER = re.compile(r"[+-]?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?")
IDENTIFIER = {"id", "identifier", "code", "zip", "postal", "postcode", "zipcode", "phone", "key"}


def numeric_summary(values: Sequence[str], tokens: list[str]) -> tuple[str, dict | None]:
    """Require consistent decimal syntax and avoid padded or identifier-like fields."""
    if not values:
        return "empty", None
    if all(v.casefold() in {"true", "false"} for v in values):
        return "boolean", None
    if IDENTIFIER.intersection(tokens) or not all(NUMBER.fullmatch(v) for v in values):
        return "string", None
    numbers = [float(v) for v in values]
    if not all(map(math.isfinite, numbers)):
        return "string", None
    dtype = "float" if any("." in v for v in values) else "integer"
    return dtype, {
        "min": min(numbers),
        "max": max(numbers),
        "mean": mean(numbers),
        "std": pstdev(numbers),
    }


def summarize(column: Sequence[str | None], tokens: list[str]) -> dict:
    """Distinct and singleton ratios use non-null observations as denominator."""
    counts = Counter(v for v in column if v is not None)
    n = counts.total()
    dtype, numeric = numeric_summary(list(counts.elements()), tokens)
    sizes = [len(v) for v in counts.elements()]
    return {
        "dtype": dtype,
        "non_null_count": n,
        "null_ratio": (len(column) - n) / len(column) if column else 0.0,
        "distinct_count": len(counts),
        "distinct_ratio": len(counts) / (n or 1),
        "uniqueness": sum(freq == 1 for freq in counts.values()) / (n or 1),
        "numeric": numeric,
        "length": {"min": min(sizes), "max": max(sizes), "mean": mean(sizes)} if n else None,
    }
