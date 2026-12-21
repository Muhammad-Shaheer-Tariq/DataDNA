"""Optional local-only embeddings. No model retrieval or sample cache."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Protocol

from datadna.profiling.patterns import header_tokens

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
DIMENSIONS = 384
FILES = (
    "modules.json",
    "config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
    "1_Pooling/config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.txt",
)


class Encoder(Protocol):
    version: str

    def encode(self, text: str) -> Sequence[float]: ...


class LocalMiniLM:
    """One lazy CPU model per instance, from an explicitly provisioned directory."""

    version = f"{MODEL}@{REVISION}"

    def __init__(self, root: Path):
        self.path = root / "models" / "all-MiniLM-L6-v2" / REVISION

    @cached_property
    def model(self):
        if not all((self.path / file).is_file() for file in FILES):
            raise FileNotFoundError("Local MiniLM checkpoint missing")
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(
            str(self.path.resolve()),
            device="cpu",
            local_files_only=True,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True},
        )

    def encode(self, text: str) -> Sequence[float]:
        return self.model.encode(text, show_progress_bar=False, convert_to_numpy=True)


@dataclass(frozen=True)
class Embedding:
    status: str
    vector: tuple[float, ...] | None = None


def _embed(encoder: Encoder | None, text: str) -> Embedding:
    if encoder is None:
        return Embedding("disabled")
    if not text:
        return Embedding("empty_input")
    try:
        vector = tuple(map(float, encoder.encode(text)))
        norm = math.hypot(*vector)
        if len(vector) != DIMENSIONS or not math.isfinite(norm) or not norm:
            return Embedding("invalid_vector")
        return Embedding("available", tuple(x / norm for x in vector))
    except FileNotFoundError:
        return Embedding("model_missing")
    except ImportError:
        return Embedding("dependency_missing")
    except Exception:
        # Third-party exceptions may include input text. Do not relay or log them.
        return Embedding("encoder_error")


def embed_column(
    header: str, sample: Sequence[str], encoder: Encoder | None, *, approved_benchmark: bool = False
) -> tuple[Embedding, Embedding]:
    """Never construct a value prompt for arbitrary uploads."""
    name = _embed(encoder, " ".join(header_tokens(header))[:128])
    if not approved_benchmark:
        return name, Embedding("values_disabled")
    text = " | ".join(v[:64] for v in sample[:16])[:512]
    return name, _embed(encoder, text)
