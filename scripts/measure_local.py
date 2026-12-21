"""Single-process Linux resource observations, excluding HTTP serialization."""

import resource
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from datadna.config import load_config
from datadna.evaluation.evaluate import REPORT, dump
from datadna.ingestion.reader import read_dataset
from datadna.service import load_service


def main():
    cfg = load_config()
    with TemporaryDirectory() as folder:
        cfg.data.feedback = folder
        start = perf_counter()
        svc = load_service(cfg)
        timing = {"registry_seconds": perf_counter() - start}
        start = perf_counter()
        total = 0
        for path in sorted(Path("contracts/sample_data").glob("*.csv")):
            data = read_dataset(path, cfg)
            total += data.total_rows
            batch = svc.prepare(path.name, data)
            svc.datasets[batch[0]["id"]] = batch
        timing["cold_prepare_seconds"] = perf_counter() - start
        timing["rows"] = total
        timing["datasets"] = len(svc.datasets)
        for task in ("profile", "match", "joins", "dna"):
            start = perf_counter()
            svc.analyze(list(svc.datasets), task)
            timing[task + "_seconds"] = perf_counter() - start
        timing["peak_rss_mib"] = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
        dump(REPORT / "resources.json", timing)


if __name__ == "__main__":
    main()
