"""Overlapping shape evidence. No semantic classification."""

import re
from collections.abc import Sequence

PATTERNS = {
    "email": r"[^@\s]+@[^@\s]+\.[^@\s]+",
    "phone": r"(?=(?:\D*\d){7,15}\D*$)\+?[\d ().-]+",
    "url": r"https?://[^\s]+",
    "postal": r"\d{5}(?:-\d{4})?|[A-Z]\d[A-Z] ?\d[A-Z]\d",
    "date": (
        r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}[-/]\d{1,2}[-/]\d{4})"
        r"(?:[ T]\d{2}:\d{2}(?::\d{2}Z?)?)?"
    ),
    "currency": r"(?:[$£€¥]|USD|EUR|GBP)\s*[+-]?\d[\d,]*(?:\.\d{1,2})?",
    "uuid": r"[a-f\d]{8}-(?:[a-f\d]{4}-){3}[a-f\d]{12}",
    "id": r"(?:[a-z]{1,12}[-_]?)?\d{3,}",
}


def header_tokens(header: str) -> list[str]:
    """Split snake case, camel case and acronym boundaries."""
    separated = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", header)
    return re.findall(r"[^\W_]+", separated.casefold())


def pattern_shares(values: Sequence[str]) -> dict[str, float]:
    result = {}
    for name, pattern in PATTERNS.items():
        matches = re.compile(pattern, re.IGNORECASE).fullmatch
        result[name] = sum(bool(matches(v)) for v in values) / (len(values) or 1)
    return result


def character_shares(values: Sequence[str]) -> dict[str, float]:
    """Partition original characters, including internal and surrounding spaces."""
    counts = dict(letters=0, digits=0, whitespace=0, other=0)
    for value in values:
        for char in value:
            if char.isalpha():
                counts["letters"] += 1
            elif char.isdigit():
                counts["digits"] += 1
            elif char.isspace():
                counts["whitespace"] += 1
            else:
                counts["other"] += 1
    total = sum(counts.values())
    return {key: n / (total or 1) for key, n in counts.items()}
