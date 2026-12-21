"""Load and expose project configuration from params.yaml and environment variables."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root without relying on the current working directory."""
    origin = (start or Path(__file__)).resolve()
    search_dir = origin if origin.is_dir() else origin.parent
    for candidate in (search_dir, *search_dir.parents):
        if (candidate / "params.yaml").is_file() and (candidate / "CLAUDE.md").is_file():
            return candidate
    raise FileNotFoundError(f"Could not locate repository root starting from {origin}")


class DataPathsConfig(BaseModel):
    """Relative directory paths for pipeline data folders."""

    model_config = ConfigDict(extra="forbid")

    raw: str = "data/raw"
    processed: str = "data/processed"
    synthetic: str = "data/synthetic"
    feedback: str = "data/feedback"


class MLflowConfig(BaseModel):
    """MLflow experiment and tracking settings."""

    model_config = ConfigDict(extra="forbid")

    experiment_name: str = Field(default="datadna", min_length=1)


class SyntheticConfig(BaseModel):
    """Minimum sizes allow repeated groups and a many-side key."""

    model_config = ConfigDict(extra="forbid")
    entities: int = Field(default=200, ge=2)
    children: int = Field(default=600, ge=2)


class SketchConfig(BaseModel):
    """Versioned column feature dimensions and sampling budget."""

    model_config = ConfigDict(extra="forbid", frozen=True)
    max_distinct: int = Field(default=1000, ge=1, le=1000)
    permutations: int = Field(default=128, ge=1, le=1024)
    bins: int = Field(default=512, ge=1, le=65536)


class AppConfig(BaseModel):
    """Validated DataDNA configuration loaded from params.yaml and environment variables."""

    model_config = ConfigDict(extra="forbid")

    repo_root: Path
    seed: int = Field(ge=0)
    max_rows: int = Field(gt=0)
    max_file_mb: int = Field(gt=0)
    max_files: int = Field(gt=0)
    sketches: SketchConfig = Field(default_factory=SketchConfig)
    synthetic: SyntheticConfig = Field(default_factory=SyntheticConfig)
    data: DataPathsConfig = Field(default_factory=DataPathsConfig)
    mlflow: MLflowConfig = Field(default_factory=MLflowConfig)
    mlflow_tracking_uri: str = Field(min_length=1)

    def resolve_path(self, relative_path: str) -> Path:
        """Resolve a repository-relative path against repo_root."""
        path = Path(relative_path)
        return path if path.is_absolute() else (self.repo_root / path).resolve()


def default_mlflow_tracking_uri(repo_root: Path) -> str:
    """Return the default SQLite MLflow tracking URI located in the repository root."""
    db_path = (repo_root / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{db_path}"


def load_config(
    params_path: Path | None = None,
    *,
    repo_root: Path | None = None,
    load_env: bool = True,
) -> AppConfig:
    """Load and validate configuration from params.yaml with env var overrides."""
    resolved_root = (repo_root or find_repo_root()).resolve()
    if load_env:
        load_dotenv(resolved_root / ".env", override=False)

    yaml_path = params_path.resolve() if params_path is not None else resolved_root / "params.yaml"
    if not yaml_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")

    raw_data: Any = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Expected a YAML mapping in {yaml_path}, got {type(raw_data).__name__}")

    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI") or default_mlflow_tracking_uri(
        resolved_root
    )

    return AppConfig.model_validate(
        {
            **raw_data,
            "repo_root": resolved_root,
            "mlflow_tracking_uri": tracking_uri,
        }
    )
