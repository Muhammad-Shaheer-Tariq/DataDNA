"""Limits and validation shared by the streaming readers."""

from collections.abc import Sequence
from pathlib import Path
from zipfile import ZipFile

from defusedxml.ElementTree import iterparse

MAX_COLUMNS = 1024
MAX_CELLS = 4_000_000


class IngestionError(ValueError):
    """Invalid or unsupported input. Messages must never echo cell contents."""


def check_file(path: Path, max_mb: int) -> None:
    if path.suffix.lower() not in {".csv", ".xlsx"}:
        raise IngestionError("Expected a .csv or .xlsx file")
    if not path.is_file():
        raise IngestionError("Expected a regular file")
    if path.stat().st_size > min(50, max_mb) * 1024**2:
        raise IngestionError("File exceeds configured size limit")


def headers(row: Sequence[str | None]) -> tuple[str, ...]:
    names = tuple((v or "").strip() for v in row)
    if not names or not all(names):
        raise IngestionError("Missing or blank header")
    if len(names) > MAX_COLUMNS:
        raise IngestionError("Too many columns")
    if len(set(n.casefold() for n in names)) != len(names):
        raise IngestionError("Duplicate header")
    return names


def check_archive(path: Path) -> None:
    """Bound decompression and metadata before openpyxl loads shared objects."""
    with ZipFile(path) as archive:
        parts = archive.infolist()
        if (
            len(parts) > 512
            or len(set(archive.namelist())) != len(parts)
            or sum(p.file_size for p in parts) > 128 * 1024**2
        ):
            raise IngestionError("Duplicate or oversized XLSX archive")
        metadata = 0
        for part in parts:
            name = part.filename.lower()
            if part.flag_bits & 1 or name.endswith(".bin") or name.startswith("xl/externallinks/"):
                raise IngestionError("Encrypted workbooks, macros and external links unsupported")
            if not name.startswith("xl/worksheets/"):
                metadata += part.file_size
                if metadata > 16 * 1024**2:
                    raise IngestionError("Oversized XLSX metadata")
            if name.startswith("xl/worksheets/") and name.endswith(".xml"):
                # Bound sparse expansion before the library materializes missing rows.
                with archive.open(part) as stream:
                    last_row = 0
                    for _, node in iterparse(stream, forbid_dtd=True):
                        if node.tag.rsplit("}", 1)[-1] == "row":
                            number = int(node.get("r", last_row + 1))
                            if not last_row < number <= 1048576 or len(node) > MAX_COLUMNS:
                                raise IngestionError("Invalid or oversized worksheet row")
                            last_row = number
                        node.clear()
            if name.endswith(".rels"):
                with archive.open(part) as stream:
                    for _, node in iterparse(stream, forbid_dtd=True):
                        if node.get("TargetMode", "").lower() == "external":
                            raise IngestionError("External links unsupported")
