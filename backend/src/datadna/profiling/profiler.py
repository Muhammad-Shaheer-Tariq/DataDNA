"""Aggregate sample statistics without retaining or emitting observations."""

from dataclasses import dataclass

from datadna.config import AppConfig
from datadna.ingestion.sampler import Dataset
from datadna.profiling.embeddings import Embedding, Encoder, embed_column
from datadna.profiling.patterns import character_shares, header_tokens, pattern_shares
from datadna.profiling.sketches import Sketch, _build, _sample
from datadna.profiling.stats import summarize


def profile_dataset(dataset: Dataset) -> dict:
    """Compute one column at a time. Only schema names and aggregates are returned."""
    columns = []
    for index, name in enumerate(dataset.headers):
        tokens = header_tokens(name)
        column = [row[index] for row in dataset.rows]
        present = [v for v in column if v is not None]
        columns.append(
            {
                "name": name,
                "header_tokens": tokens,
                **summarize(column, tokens),
                "pattern_shares": pattern_shares(present),
                "character_shares": character_shares(present),
            }
        )
    return {
        "total_rows": dataset.total_rows,
        "sampled_rows": dataset.sampled_rows,
        "sampled": dataset.sampled_rows < dataset.total_rows,
        "columns": columns,
    }


@dataclass(frozen=True)
class ColumnFeatures:
    """Internal only. Column position in the result identifies its source."""

    sketch: Sketch
    header: Embedding
    values: Embedding
    encoder_version: str | None
    row_limit: int
    version: str = "column-v1"


def internal_features(
    dataset: Dataset,
    config: AppConfig,
    encoder: Encoder | None = None,
    *,
    approved_benchmark: bool = False,
) -> tuple[ColumnFeatures, ...]:
    """Use the same config as ingestion. Share one ephemeral sample per column."""
    features = []
    for i, name in enumerate(dataset.headers):
        values, capped = _sample(
            (row[i] for row in dataset.rows), config.seed, config.sketches.max_distinct
        )
        sketch = _build(values, capped, config.seed, config.sketches)
        header, value = embed_column(name, values, encoder, approved_benchmark=approved_benchmark)
        features.append(
            ColumnFeatures(
                sketch, header, value, encoder.version if encoder else None, config.max_rows
            )
        )
    return tuple(features)
