"""Provide cross-platform CLI tasks for testing, linting, and MLflow utilities."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend"


def _run(cmd: list[str]) -> int:
    """Run a subprocess from the repository root and return its exit code."""
    completed = subprocess.run(cmd, cwd=REPO_ROOT, check=False)
    return completed.returncode


def cmd_test() -> int:
    """Run pytest on backend/tests."""
    return _run([sys.executable, "-m", "pytest", str(BACKEND_DIR / "tests")])


def cmd_lint() -> int:
    """Run ruff lint checks on backend and scripts."""
    return _run(
        [
            sys.executable,
            "-m",
            "ruff",
            "check",
            str(BACKEND_DIR),
            str(REPO_ROOT / "scripts"),
        ]
    )


def cmd_mlflow_smoke() -> int:
    """Run the MLflow smoke run logging only the seed parameter."""
    from datadna.registry.mlflow_registry import run_smoke_test

    run_id = run_smoke_test()
    print(f"MLflow smoke run completed: run_id={run_id}")
    return 0


def cmd_mlflow_ui() -> int:
    """Launch the MLflow tracking UI against the configured tracking URI."""
    from datadna.config import load_config

    cfg = load_config()
    return _run(
        [
            sys.executable,
            "-m",
            "mlflow",
            "ui",
            "--backend-store-uri",
            cfg.mlflow_tracking_uri,
        ]
    )


def main(argv: list[str] | None = None) -> int:
    """Parse task arguments and dispatch to the matching handler."""
    parser = argparse.ArgumentParser(description="DataDNA developer task runner.")
    parser.add_argument(
        "task",
        choices=("test", "lint", "mlflow-smoke", "mlflow-ui"),
        help="Task to execute.",
    )
    args = parser.parse_args(argv)

    handlers = {
        "test": cmd_test,
        "lint": cmd_lint,
        "mlflow-smoke": cmd_mlflow_smoke,
        "mlflow-ui": cmd_mlflow_ui,
    }
    return handlers[args.task]()


if __name__ == "__main__":
    raise SystemExit(main())
