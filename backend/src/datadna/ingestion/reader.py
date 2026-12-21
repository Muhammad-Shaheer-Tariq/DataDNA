"""Local CSV and single-sheet XLSX ingestion. Only blank cells become null.

CSV uses strict UTF-8 (optional BOM), then Windows-1252 for BOM-less files.
Excel text survives verbatim. Numeric display masks are unavailable after
decoding, and Excel date cells use the library's decoded representation.
"""

import csv
import re
from codecs import BOM_UTF8
from collections.abc import Iterator
from pathlib import Path

from openpyxl import load_workbook

from datadna.config import AppConfig, load_config
from datadna.ingestion.sampler import Dataset, Row, sample
from datadna.ingestion.validator import (
    MAX_CELLS,
    MAX_COLUMNS,
    IngestionError,
    check_archive,
    check_file,
    headers,
)

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _encoding(path: Path) -> str:
    with path.open("rb") as file:
        bom = file.read(3) == BOM_UTF8
    try:
        with path.open(encoding="utf-8-sig") as stream:
            while stream.read(65536):
                pass
        return "utf-8-sig"
    except UnicodeDecodeError:
        if bom:
            raise IngestionError("Invalid UTF-8 after BOM") from None
        return "cp1252"


def _checked_lines(stream: Iterator[str], delimiter: str) -> Iterator[str]:
    """Reject bare quotes that Python's strict CSV dialect still permits."""
    quoted = False
    for line in stream:
        if CONTROL.search(line):
            raise IngestionError("Unexpected control characters in CSV")
        for hit in re.finditer('"', line):
            pos = hit.start()
            if not quoted and pos and line[pos - 1] not in (delimiter, '"'):
                raise IngestionError("Malformed CSV quoting")
            quoted = not quoted
        yield line


def _csv_rows(path: Path) -> Iterator[Row]:
    with path.open(encoding=_encoding(path), newline="") as stream:
        # Prefer the delimiter yielding the widest strictly parsed header.
        candidates = {}
        for delimiter in ",;\t|":
            stream.seek(0)
            try:
                first = next(
                    csv.reader(_checked_lines(stream, delimiter), delimiter=delimiter, strict=True),
                    [],
                )
            except (csv.Error, IngestionError):
                continue
            candidates[delimiter] = len(first)
        if not candidates:
            raise IngestionError("Malformed CSV header")
        stream.seek(0)
        delimiter = max(candidates, key=candidates.get)
        for row in csv.reader(_checked_lines(stream, delimiter), delimiter=delimiter, strict=True):
            yield tuple(row) or (None,)


def _excel_rows(path: Path) -> Iterator[Row]:
    check_archive(path)
    with path.open("rb") as stream:
        book = load_workbook(stream, read_only=True, data_only=False, keep_links=False)
        try:
            if len(book.sheetnames) != 1 or len(book.worksheets) != 1:
                raise IngestionError("Expected exactly one worksheet")
            sheet = book.worksheets[0]
            # Never trust cached dimensions to delimit the underlying data.
            sheet.reset_dimensions()
            width = 0
            decoded_chars = 0
            for number, cells in enumerate(sheet.iter_rows(), 1):
                if number == 1:
                    width = len(cells)
                if len(cells) > MAX_COLUMNS or number * width > MAX_CELLS or number > 1048576:
                    raise IngestionError("Worksheet exceeds supported dimensions")
                if any(c.data_type in {"f", "e"} for c in cells):
                    raise IngestionError("Formula and error cells unsupported")
                values = tuple(None if c.value is None else str(c.value) for c in cells)
                decoded_chars += sum(len(v) for v in values if v)
                if decoded_chars > 64 * 1024**2:
                    raise IngestionError("Expanded worksheet text exceeds safety limit")
                yield values + (None,) * max(0, width - len(values))
        finally:
            book.close()


def _validated(rows: Iterator[Row], width: int) -> Iterator[Row]:
    for index, row in enumerate(rows, 2):
        if len(row) != width:
            raise IngestionError(f"Wrong field count at record {index}")
        yield tuple(v if v and v.strip() else None for v in row)


def read_dataset(path: Path, config: AppConfig | None = None) -> Dataset:
    """Validate all records before accepting a sample, bounded by config.max_rows."""
    cfg = config or load_config()
    check_file(path, cfg.max_file_mb)
    excel = path.suffix.lower() == ".xlsx"
    rows = _excel_rows(path) if excel else _csv_rows(path)
    try:
        names = headers(next(rows, ()))
        return sample(
            names,
            _validated(rows, len(names)),
            min(cfg.max_rows, MAX_CELLS // len(names)),
            cfg.seed,
        )
    except IngestionError:
        raise
    except (UnicodeError, csv.Error):
        raise IngestionError("Malformed CSV or unsupported encoding") from None
    except Exception:
        if not excel:
            raise
        raise IngestionError("Invalid or unsupported XLSX workbook") from None
    finally:
        rows.close()
