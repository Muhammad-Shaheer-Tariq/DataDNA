"""Validate the shared fixtures and v0.1 contract boundaries."""

import json

import pytest
from pydantic import ValidationError

from api import schemas
from datadna.config import find_repo_root
from datadna.export.schema import DataDNAExport, split_column_ref
from datadna.semantic_types.taxonomy import SemanticType

MOCKS = find_repo_root() / "contracts" / "mocks"
MODELS = {
    "health": schemas.HealthResponse,
    "model_info": schemas.ModelInfoResponse,
    "datasets": schemas.DatasetsResponse,
    "profile": schemas.ProfileResponse,
    "match": schemas.MatchResponse,
    "joins": schemas.JoinsResponse,
    "dna": schemas.DNAResponse,
    "feedback": schemas.FeedbackResponse,
    "feedback_summary": schemas.FeedbackSummaryResponse,
    "drift": schemas.DriftResponse,
}


def read_mock(name: str) -> dict:
    return json.loads((MOCKS / f"{name}.json").read_text(encoding="utf-8"))


def test_mock_coverage():
    assert {path.stem for path in MOCKS.glob("*.json")} == MODELS.keys()
    assert schemas.DNAResponse is DataDNAExport


@pytest.mark.parametrize(("name", "model"), MODELS.items())
def test_mock_round_trip(name, model):
    payload = read_mock(name)
    result = model.model_validate(payload)
    assert json.loads(result.model_dump_json()) == payload


@pytest.mark.parametrize(
    ("name", "path", "invalid"),
    [
        ("match", ("matches", 0, "probability"), 1.01),
        ("joins", ("joins", 0, "evidence", "uniqueness_to"), -0.1),
        ("profile", ("datasets", 0, "columns", 0, "profile", "null_ratio"), 1.1),
        ("datasets", ("datasets", 0, "rows"), -1),
        ("profile", ("datasets", 0, "columns", 0, "semantic_type"), "unknown"),
        ("dna", ("datasets", 0, "columns", 0, "semantic_type"), "abstain"),
        ("dna", ("datadna_version",), "0.2"),
        ("joins", ("joins", 0, "cardinality"), "M:1"),
        ("match", ("matches", 0, "from"), "missing_separator"),
        ("dna", ("relationships", 0, "to"), ".column"),
        ("profile", ("quality_flags", 0, "column"), "ds_a."),
    ],
)
def test_invalid_response(name, path, invalid):
    payload = read_mock(name)
    target = payload
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = invalid
    with pytest.raises(ValidationError) as error:
        MODELS[name].model_validate(payload)
    assert error.value.errors()[0]["loc"] == path


@pytest.mark.parametrize("model", [schemas.MatchRequest, schemas.JoinsRequest])
@pytest.mark.parametrize("ids", [[], ["a"], ["a", "b.c"]])
def test_invalid_comparison_request(model, ids):
    with pytest.raises(ValidationError):
        model(dataset_ids=ids)


def test_feedback_decision():
    fields = dict(suggestion_id="j_001", suggestion_type="join", reviewer_id="r1")
    assert schemas.FeedbackRequest(**fields, decision="unsure").decision == "unsure"
    with pytest.raises(ValidationError):
        schemas.FeedbackRequest(**fields, decision="accepted")


@pytest.mark.parametrize("cardinality", ["1:N", "N:1"])
def test_dotted_reference_and_direction(cardinality):
    payload = read_mock("joins")["joins"][0]
    payload["from"] = "ds_a.contact.phone"
    payload["cardinality"] = cardinality
    join = schemas.JoinSuggestion.model_validate(payload)
    assert split_column_ref(join.from_) == ("ds_a", "contact.phone")
    assert json.loads(join.model_dump_json()) == payload


def test_taxonomy():
    assert set(SemanticType) == set(
        [
            "person_name",
            "id",
            "email",
            "phone",
            "address",
            "city",
            "country",
            "postal_code",
            "date",
            "datetime",
            "amount",
            "quantity",
            "percentage",
            "category",
            "boolean",
            "free_text",
            "url",
            "other",
        ]
    )
