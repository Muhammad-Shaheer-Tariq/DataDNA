"""HTTP v0.1 JSON schemas. POST /datasets uses repeated multipart files fields."""

from datetime import datetime
from enum import StrEnum

from pydantic import Field, NonNegativeInt

from datadna.export.schema import (
    ColumnPair,
    ConceptCluster,
    DataDNAExport,
    DatasetId,
    ExportColumn,
    JoinPair,
    QualityFlag,
    Score,
    WireModel,
)

DNAResponse = DataDNAExport


class SuggestionType(StrEnum):
    MATCH = "match"
    JOIN = "join"


class Decision(StrEnum):
    ACCEPT = "accept"
    REJECT = "reject"
    UNSURE = "unsure"


class MatchKind(StrEnum):
    EQUIVALENT = "equivalent"
    PARTIAL = "partial"


class ProfileRequest(WireModel):
    dataset_ids: list[DatasetId] = Field(min_length=1)


DNARequest = ProfileRequest


class MatchRequest(WireModel):
    dataset_ids: list[DatasetId] = Field(min_length=2)


JoinsRequest = MatchRequest


class HealthResponse(WireModel):
    status: str
    version: str
    models_loaded: bool


class ModelInfo(WireModel):
    name: str
    version: str
    alias: str
    trained_at: datetime
    metrics: dict[str, float]


class ModelInfoResponse(WireModel):
    models: list[ModelInfo]


class DatasetSummary(WireModel):
    id: DatasetId
    name: str
    rows: NonNegativeInt
    columns: NonNegativeInt


class DatasetsResponse(WireModel):
    datasets: list[DatasetSummary]


class ProfileColumn(ExportColumn):
    dtype: str
    abstained: bool


class DatasetProfile(WireModel):
    id: DatasetId
    name: str
    rows: NonNegativeInt
    columns: list[ProfileColumn]


class ProfileResponse(WireModel):
    datasets: list[DatasetProfile]
    quality_flags: list[QualityFlag]


class MatchEvidence(WireModel):
    name_sim: Score
    value_sim: Score
    embedding_sim: Score
    type_agreement: bool


class MatchSuggestion(ColumnPair):
    suggestion_id: str
    probability: Score
    match_kind: MatchKind
    evidence: MatchEvidence


class MatchResponse(WireModel):
    matches: list[MatchSuggestion]
    concept_clusters: list[ConceptCluster]


class JoinSuggestion(JoinPair):
    suggestion_id: str
    risks: list[str]
    explanation: str


class JoinsResponse(WireModel):
    joins: list[JoinSuggestion]


class FeedbackRequest(WireModel):
    suggestion_id: str
    suggestion_type: SuggestionType
    decision: Decision
    reviewer_id: str


class FeedbackResponse(WireModel):
    feedback_id: str
    status: str


class FeedbackSummaryResponse(WireModel):
    total: NonNegativeInt
    accept: NonNegativeInt
    reject: NonNegativeInt
    unsure: NonNegativeInt


class DriftResponse(WireModel):
    generated_at: datetime | None
    status: str
    drifted_features: NonNegativeInt
    total_features: NonNegativeInt


class ErrorDetail(WireModel):
    code: str
    message: str


class ErrorResponse(WireModel):
    error: ErrorDetail
