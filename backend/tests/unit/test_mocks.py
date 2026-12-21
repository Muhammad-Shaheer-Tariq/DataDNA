"""Unit tests validating shared mock JSON contracts."""

from __future__ import annotations

import json

from datadna.config import find_repo_root


def test_all_contract_mocks_parse_as_json() -> None:
    """Every JSON file under contracts/mocks parses without error."""
    mocks_dir = find_repo_root() / "contracts" / "mocks"
    mock_files = sorted(mocks_dir.glob("*.json"))

    assert mock_files, f"No mock JSON files found in {mocks_dir}"
    for mock_file in mock_files:
        parsed = json.loads(mock_file.read_text(encoding="utf-8"))
        assert isinstance(parsed, dict), f"Expected JSON object in {mock_file.name}"
