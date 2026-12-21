"""Check development cases without loading artifacts or public test data."""

from collections import Counter
from pathlib import Path


def test_dev_relationships(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "scripts"))
    from release_eval import cases

    panel = list(cases())
    assert Counter(r[0] for r in panel) == {
        "unrelated": 9,
        "low_cardinality": 3,
        "padded_fk": 3,
        "fk": 3,
        "subset_fk": 3,
    }
    for group, truth, _, left, _, right in panel:
        if group == "unrelated":
            assert not truth and set(left) & set(right)
            assert len(left) == len(set(left)) == len(set(right))
        elif group == "low_cardinality":
            assert not truth and len(set(left)) == len(set(right)) == 4
        else:
            assert truth and len(set(left)) == len(left) and len(set(right)) < len(right)
            assert set(map(int, right)) <= set(map(int, left))
            assert set(left).isdisjoint(right) == (group == "padded_fk")
