"""Thin HTTP v0.1 adapter for a local single-worker demo."""

from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from mlflow.exceptions import MlflowException
from starlette.exceptions import HTTPException as StarletteHTTPException

from api import schemas as s
from datadna.config import load_config
from datadna.ingestion.reader import read_dataset
from datadna.ingestion.validator import IngestionError
from datadna.service import load_service


def create_app(factory=load_service):
    @asynccontextmanager
    async def lifespan(app):
        try:
            app.state.service = factory(load_config())
        except (FileNotFoundError, MlflowException):
            app.state.service = None
        yield

    app = FastAPI(version="0.1.0", lifespan=lifespan)

    def service():
        if not app.state.service:
            raise HTTPException(503, "Models not loaded")
        return app.state.service

    @app.exception_handler(RequestValidationError)
    @app.exception_handler(StarletteHTTPException)
    async def error(request, exc):
        status = getattr(exc, "status_code", 422)
        code = {
            400: "bad_file",
            404: "not_found",
            413: "too_large",
            422: "invalid_request",
            503: "model_unavailable",
        }.get(status, "request_error")
        message = exc.detail if isinstance(exc, HTTPException) else "Invalid request"
        return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)

    @app.get("/health")
    def health() -> s.HealthResponse:
        loaded = app.state.service is not None
        return dict(status="ok" if loaded else "unavailable", version="0.1.0", models_loaded=loaded)

    @app.get("/model-info")
    def info() -> s.ModelInfoResponse:
        return dict(models=service().info)

    @app.get("/datasets")
    def listing() -> s.DatasetsResponse:
        return dict(datasets=[r[0] for r in service().datasets.copy().values()])

    @app.post("/datasets")
    def upload(files: list[UploadFile]) -> s.DatasetsResponse:
        svc = service()
        if not 1 <= len(files) <= min(10, svc.cfg.max_files):
            raise HTTPException(422, "Expected one to ten files")
        batch = []
        with TemporaryDirectory() as tmp:
            for item in files:
                name = Path(item.filename or "").name
                suffix = Path(name).suffix.lower()
                if suffix not in {".csv", ".xlsx"}:
                    raise HTTPException(400, "Expected CSV or XLSX")
                path = Path(tmp) / ("upload" + suffix)
                with path.open("wb") as stream:
                    while chunk := item.file.read(1024**2):
                        if stream.tell() + len(chunk) > min(50, svc.cfg.max_file_mb) * 1024**2:
                            raise HTTPException(413, "File too large")
                        stream.write(chunk)
                try:
                    batch.append(svc.prepare(name, read_dataset(path, svc.cfg)))
                except IngestionError as exc:
                    raise HTTPException(400, str(exc)) from None
                except RuntimeError:
                    raise HTTPException(503, "Model unavailable") from None
        svc.datasets.update({v[0]["id"]: v for v in batch})
        return dict(datasets=[v[0] for v in batch])

    def analyze(payload, action):
        svc = service()
        ids = payload.dataset_ids
        if len(set(ids)) != len(ids):
            raise HTTPException(422, "Duplicate dataset IDs")
        if not set(ids) <= svc.datasets.keys():
            raise HTTPException(404, "Unknown dataset")
        widths = [len(svc.datasets[i][1]) for i in ids]
        if action != "profile" and sum(n * sum(widths[:i]) for i, n in enumerate(widths)) > 50000:
            raise HTTPException(413, "Too many column pairs for local analysis")
        return svc.analyze(ids, action)

    @app.post("/profile")
    def profile(payload: s.ProfileRequest) -> s.ProfileResponse:
        return analyze(payload, "profile")

    @app.post("/match")
    def match(payload: s.MatchRequest) -> s.MatchResponse:
        return analyze(payload, "match")

    @app.post("/joins")
    def joins(payload: s.JoinsRequest) -> s.JoinsResponse:
        return analyze(payload, "joins")

    @app.post("/dna")
    def dna(payload: s.DNARequest) -> s.DNAResponse:
        return analyze(payload, "dna")

    @app.post("/feedback")
    def feedback(payload: s.FeedbackRequest) -> s.FeedbackResponse:
        try:
            return service().store.record(payload)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None

    @app.get("/feedback/summary")
    def summary() -> s.FeedbackSummaryResponse:
        return service().store.summary()

    @app.get("/monitoring/drift")
    def drift() -> s.DriftResponse:
        return service().drift()

    return app


app = create_app()
