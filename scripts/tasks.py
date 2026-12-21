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


def cmd_generate(output_dir: Path | None) -> int:
    """Write the synthetic benchmark and report only its manifest path."""
    from datadna.config import load_config
    from datadna.synthetic.generator import generate

    print(generate(load_config(), output_dir))
    return 0


def cmd_features_smoke(real_model: bool = False) -> int:
    """Run only on newly generated synthetic CSVs, reporting aggregate counts."""
    from tempfile import TemporaryDirectory

    from datadna.config import load_config
    from datadna.ingestion.reader import read_dataset
    from datadna.profiling.embeddings import LocalMiniLM
    from datadna.profiling.profiler import internal_features
    from datadna.synthetic.generator import generate

    cfg = load_config()
    encoder = LocalMiniLM(cfg.repo_root) if real_model else None
    columns = 0
    with TemporaryDirectory() as folder:
        generate(cfg, Path(folder))
        paths = sorted(Path(folder).glob("*/*/*.csv"))
        if not paths:
            raise RuntimeError("No synthetic tables")
        for path in paths:
            data = read_dataset(path, cfg)
            features = internal_features(
                data, cfg, encoder, approved_benchmark=real_model
            )
            for col in features:
                if col.sketch.signature is None:
                    raise RuntimeError("Missing synthetic signature")
                if real_model:
                    for vector in (col.header, col.values):
                        if vector.vector is None:
                            print(f"Local embeddings unavailable: {vector.status}")
                            return 1
            columns += len(features)
    print(
        f"Synthetic tables={len(paths)}, columns={columns}, local MiniLM={real_model}"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse task arguments and dispatch to the matching handler."""
    parser = argparse.ArgumentParser(description="DataDNA developer task runner.")
    parser.add_argument(
        "task",
        choices=(
            "test",
            "lint",
            "mlflow-smoke",
            "mlflow-ui",
            "generate",
            "features-smoke",
            "minilm-smoke",
        ),
        help="Task to execute.",
    )
    parser.add_argument(
        "--output-dir", type=Path, help="Override synthetic output directory"
    )
    args = parser.parse_args(argv)
    if args.task == "generate":
        return cmd_generate(args.output_dir)
    if args.output_dir:
        parser.error("--output-dir applies only to generate")

    handlers = {
        "features-smoke": cmd_features_smoke,
        "minilm-smoke": lambda: cmd_features_smoke(True),
        "test": cmd_test,
        "lint": cmd_lint,
        "mlflow-smoke": cmd_mlflow_smoke,
        "mlflow-ui": cmd_mlflow_ui,
    }
    return handlers[args.task]()


if __name__ == "__main__":
    raise SystemExit(main())
