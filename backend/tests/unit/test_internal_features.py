"""Offline tests for sample sketches and the private encoder boundary."""

import json
import math
from pathlib import Path

import pytest

from datadna.config import SketchConfig, load_config
from datadna.ingestion.sampler import Dataset
from datadna.profiling.embeddings import LocalMiniLM, embed_column
from datadna.profiling.profiler import internal_features, profile_dataset
from datadna.profiling.sketches import approximate_jaccard, sketch_column


class FakeEncoder:
    version = "unit-test-only"

    def __init__(self):
        self.calls = []

    def encode(self, text: str) -> list[float]:
        self.calls.append(text)
        return [float(len(text)), 1.0] + [0.0] * 382


def test_stable_and_distinct():
    cfg = SketchConfig()
    items = [None, " ", " 001 ", "001", "aBc", "ABC", "01/02/03", "$1.00"]
    sketch = sketch_column(items, 42, cfg)
    assert sketch == sketch_column(reversed(items), 42, cfg)
    assert sketch == sketch_column(["001", "abc", "01/02/03", "$1.00"], 42, cfg)
    assert sketch.sample_count == 4 and not sketch.capped
    assert len(sketch.signature) == 128
    assert len(sketch.histogram) == 512 and math.hypot(*sketch.histogram) == pytest.approx(1)
    assert sketch_column(["001"], 42, cfg) != sketch_column(["1"], 42, cfg)


def test_cap_and_compatibility():
    items = [str(i) for i in range(2000)]
    cfg = SketchConfig()
    first = sketch_column(items * 2, 42, cfg)
    assert first.sample_count == 1000 and first.capped
    assert first == sketch_column(reversed(items), 42, cfg)
    other = sketch_column(items, 43, cfg)
    assert other.signature != first.signature and approximate_jaccard(first, other) is None
    small = sketch_column(items, 42, SketchConfig(max_distinct=10, bins=64, permutations=16))
    assert len(small.signature) == 16 and len(small.histogram) == 64 and small.sample_count == 10
    assert approximate_jaccard(first, small) is None
    empty = sketch_column([None, " "], 42, cfg)
    assert empty.signature is empty.histogram is None
    assert approximate_jaccard(empty, empty) is None
    assert sketch_column(["a"], 42, cfg).histogram is None


@pytest.mark.parametrize(("offset", "expected"), [(0, 1), (100, 0), (50, 1 / 3)])
def test_overlap(offset, expected):
    def make(start):
        return sketch_column(map(str, range(start, start + 100)), 42, SketchConfig())

    assert approximate_jaccard(make(0), make(offset)) == pytest.approx(
        expected, abs=0.12 if offset == 50 else 0
    )


def test_missing_and_disabled(tmp_path: Path):
    local = LocalMiniLM(tmp_path)
    assert embed_column("name", [], local)[0].status == "model_missing"
    assert embed_column("name", [], None)[0].status == "disabled"
    fake = FakeEncoder()
    assert all(
        v.status == "empty_input" and v.vector is None
        for v in embed_column("", [], fake, approved_benchmark=True)
    )
    assert not fake.calls


def test_private_features(caplog, capsys):
    marker = "sensitive-sentinel"
    data = Dataset(("CustomerID",), 2, ((marker,), (None,)))
    basic = json.dumps(profile_dataset(data), allow_nan=False)
    cfg = load_config(load_env=False)
    fake = FakeEncoder()
    default = internal_features(data, cfg, fake)[0]
    assert fake.calls == ["customer id"]
    assert default.values.status == "values_disabled" and default.values.vector is None
    result = internal_features(data, cfg, fake, approved_benchmark=True)[0]
    assert result.encoder_version == fake.version and fake.calls[-1] == marker
    for item in (result.header, result.values):
        assert len(item.vector) == 384 and math.hypot(*item.vector) == pytest.approx(1)
    assert result.header.vector != result.values.vector
    assert json.dumps(profile_dataset(data), allow_nan=False) == basic
    assert not any(word in basic for word in ("signature", "histogram", "embedding"))
    assert marker not in repr(result) + basic + caplog.text + str(capsys.readouterr())


def test_prompt_limit():
    fake = FakeEncoder()
    embed_column("col", ["x" * 1000] * 1000, fake, approved_benchmark=True)
    assert len(fake.calls[1]) <= 512


@pytest.mark.parametrize("bad", [[0.0] * 384, [math.nan] * 384, [math.inf] * 384, [1.0]])
def test_bad_vector(bad):
    class Bad(FakeEncoder):
        def encode(self, text):
            return bad

    assert embed_column("col", [], Bad())[0].status == "invalid_vector"


def test_lazy_local_adapter(tmp_path: Path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from unittest.mock import Mock

    from datadna.profiling.embeddings import FILES

    factory = Mock()
    factory.return_value.encode.return_value = [1.0] * 384
    monkeypatch.setitem(
        sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=factory)
    )
    local = LocalMiniLM(tmp_path)
    for filename in FILES:
        path = local.path / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    factory.assert_not_called()
    vectors = embed_column("col", ["example"], local, approved_benchmark=True)
    assert all(v.status == "available" for v in vectors)
    factory.assert_called_once_with(
        str(local.path.resolve()),
        device="cpu",
        local_files_only=True,
        trust_remote_code=False,
        model_kwargs={"use_safetensors": True},
    )
