"""Unit tests for DataDNA configuration loading and validation."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from datadna.config import default_mlflow_tracking_uri, find_repo_root, load_config


def test_load_config_from_repo_params(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default params.yaml loads cleanly with expected values."""
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    config = load_config(load_env=False)

    assert config.seed == 42
    assert config.max_rows == 200000
    assert config.max_file_mb == 50
    assert config.max_files == 10
    assert config.data.raw == "data/raw"
    assert config.data.processed == "data/processed"
    assert config.data.synthetic == "data/synthetic"
    assert config.data.feedback == "data/feedback"
    assert config.mlflow_tracking_uri == default_mlflow_tracking_uri(config.repo_root)


def test_find_repo_root_independent_of_cwd(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """find_repo_root and load_config succeed regardless of current working directory."""
    expected_root = find_repo_root()
    monkeypatch.chdir(tmp_path)

    assert find_repo_root() == expected_root
    config = load_config(load_env=False)
    assert config.repo_root == expected_root


def test_mlflow_tracking_uri_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """MLFLOW_TRACKING_URI overrides the default sqlite tracking URI."""
    override_uri = "sqlite:///custom-test-mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", override_uri)

    config = load_config(load_env=False)
    assert config.mlflow_tracking_uri == override_uri


def test_bad_config_value_fails_validation(tmp_path: Path) -> None:
    """Invalid values in params.yaml fail Pydantic validation."""
    bad_params = tmp_path / "params.yaml"
    bad_params.write_text(
        "seed: 42\nmax_rows: -5\nmax_file_mb: 50\nmax_files: 10\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(params_path=bad_params, repo_root=tmp_path, load_env=False)


def test_unknown_config_key_fails_validation(tmp_path: Path) -> None:
    """Unexpected keys in params.yaml are rejected."""
    bad_params = tmp_path / "params.yaml"
    bad_params.write_text(
        "seed: 42\nmax_rows: 100\nmax_file_mb: 50\nmax_files: 10\nunknown_key: true\n",
        encoding="utf-8",
    )

    with pytest.raises(ValidationError):
        load_config(params_path=bad_params, repo_root=tmp_path, load_env=False)
