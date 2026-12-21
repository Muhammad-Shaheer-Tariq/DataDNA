"""DataDNA v0.1 document and shared wire types."""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, NonNegativeInt

from datadna.semantic_types.taxonomy import SemanticType

Score = Annotated[float, Field(ge=0, le=1, strict=True)]
DatasetId = Annotated[str, Field(pattern=r"^[^.]+$")]


def split_column_ref(value: str) -> tuple[str, str]:
    """Split only the dataset prefix, preserving dots in the column name."""
    dataset, _, column = value.partition(".")
    if not dataset.strip() or not column.strip():
        raise ValueError("Expected <dataset_id>.<column>")
    return dataset, column


def _validate_ref(value: str) -> str:
    split_column_ref(value)
    return value


ColumnRef = Annotated[str, AfterValidator(_validate_ref)]


class Cardinality(StrEnum):
    ONE_TO_ONE = "1:1"
    ONE_TO_MANY = "1:N"
    MANY_TO_ONE = "N:1"
    MANY_TO_MANY = "N:M"


class SuggestionStatus(StrEnum):
    SUGGESTED = "suggested"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    UNSURE = "unsure"


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid", serialize_by_alias=True)


class ModelVersions(WireModel):
    type_clf: str
    matcher: str
    join_scorer: str


class ProfileStats(WireModel):
    null_ratio: Score
    distinct_ratio: Score


class ExportColumn(WireModel):
    name: str
    semantic_type: SemanticType
    type_confidence: Score
    profile: ProfileStats


class ExportDataset(WireModel):
    id: DatasetId
    rows: NonNegativeInt
    columns: list[ExportColumn]


class ConceptCluster(WireModel):
    concept: str
    members: list[ColumnRef]
    confidence: Score


class ColumnPair(WireModel):
    from_: ColumnRef = Field(alias="from")
    to: ColumnRef
    status: SuggestionStatus


class JoinEvidence(WireModel):
    containment_from_to: Score
    containment_to_from: Score
    uniqueness_from: Score
    uniqueness_to: Score


class JoinPair(ColumnPair):
    cardinality: Cardinality
    viability: Score
    evidence: JoinEvidence


class Relationship(JoinPair):
    reviewed_by_human: bool


class QualityFlag(WireModel):
    column: ColumnRef
    issue: str


class DataDNAExport(WireModel):
    datadna_version: Literal["0.1"]
    generated_at: datetime
    model_versions: ModelVersions
    datasets: list[ExportDataset]
    concept_clusters: list[ConceptCluster]
    relationships: list[Relationship]
    quality_flags: list[QualityFlag]
