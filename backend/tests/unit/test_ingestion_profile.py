"""Exercise the public file-to-profile boundary using only temporary inputs."""

import json
from pathlib import Path

import pytest
from openpyxl import Workbook

from datadna.config import SyntheticConfig, load_config
from datadna.ingestion.reader import read_dataset
from datadna.ingestion.validator import IngestionError
from datadna.profiling.profiler import profile_dataset
from datadna.synthetic.generator import generate


def test_text_preservation(tmp_path: Path) -> None:
    path = tmp_path / "text.csv"
    path.write_text(
        ' customerID ;Postal_Code;notes;when\n001;01234;" café;bar ";03/04/2020\nNA; ;NA;\n',
        encoding="utf-8-sig",
    )
    data = read_dataset(path)
    assert data.headers == ("customerID", "Postal_Code", "notes", "when")
    assert data.rows[0] == ("001", "01234", " café;bar ", "03/04/2020")
    assert data.rows[1] == ("NA", None, "NA", None)
    result = profile_dataset(data)
    assert "café" not in json.dumps(result, ensure_ascii=False, allow_nan=False)
    a, b, c, d = result["columns"]
    assert a["header_tokens"] == ["customer", "id"]
    assert b["header_tokens"] == ["postal", "code"]
    assert b["pattern_shares"]["postal"] == d["pattern_shares"]["date"] == 1
    assert all(col["dtype"] == "string" for col in (a, b, c, d))


@pytest.mark.parametrize("delimiter", ["|", ",", "\t", ";"])
def test_fallback(tmp_path: Path, delimiter: str) -> None:
    path = tmp_path / "text.csv"
    path.write_bytes(f'a{delimiter}b\n"é{delimiter}é"{delimiter}2'.encode("cp1252"))
    assert read_dataset(path).rows == ((f"é{delimiter}é", "2"),)


@pytest.mark.parametrize(
    "text", ["", "a,  ", " a,A", "a,b\n1", "a,b\n1,2,3", 'a,b\n1,"oops', "x\x00"]
)
def test_reject_invalid(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(IngestionError):
        read_dataset(path)


def test_limits(tmp_path: Path) -> None:
    with pytest.raises(IngestionError, match="Expected"):
        read_dataset(tmp_path / "input.xls")
    path = tmp_path / "large.csv"
    with path.open("wb") as stream:
        stream.truncate(50 * 1024**2 + 1)
    with pytest.raises(IngestionError, match="size"):
        read_dataset(path)


def test_empty_and_numeric(tmp_path: Path) -> None:
    path = tmp_path / "stats.csv"
    path.write_text("a,b,c,d\n")
    result = profile_dataset(read_dataset(path))
    assert result["total_rows"] == 0
    assert all(c["null_ratio"] == 0 and c["dtype"] == "empty" for c in result["columns"])
    path.write_text("a,b,c,d\n,1,1,yes\n ,3,1,2\n,,2,3\n,,,4\n")
    result = profile_dataset(read_dataset(path))
    json.dumps(result, allow_nan=False)
    a, b, c, d = result["columns"]
    assert a["null_ratio"] == 1 and a["numeric"] is a["length"] is None
    assert a["distinct_ratio"] == a["uniqueness"] == 0
    assert b["numeric"] == {"min": 1, "max": 3, "mean": 2, "std": 1}
    assert b["dtype"] == "integer" and d["dtype"] == "string"
    assert c["distinct_count"] == 2 and c["distinct_ratio"] == 2 / 3 and c["uniqueness"] == 1 / 3
    assert c["character_shares"]["digits"] == 1 and c["length"]["mean"] == 1


def test_shapes_and_finite_output(tmp_path: Path) -> None:
    path = tmp_path / "shapes.csv"
    path.write_text(
        "contact,tel,link,cost,token,code,n\na@example.org,+1-202-555-0111,https://example.org,$2.50,12345678-1234-1234-1234-123456789012,A-123,"
        + "9" * 400
        + "\n"
    )
    result = profile_dataset(read_dataset(path))
    json.dumps(result, allow_nan=False)
    for col, key in zip(
        result["columns"][:-1], ["email", "phone", "url", "currency", "uuid", "id"], strict=True
    ):
        assert col["pattern_shares"][key] == 1


def test_sample_and_late_error(tmp_path: Path) -> None:
    cfg = load_config(load_env=False)
    cfg.max_rows = 7
    path = tmp_path / "many.csv"
    path.write_text("n\n" + "".join(f"{i}\n" for i in range(100)))
    data = read_dataset(path, cfg)
    assert read_dataset(path, cfg) == data
    assert data.total_rows == 100 and data.sampled_rows == len(set(data.rows)) == 7
    assert profile_dataset(data)["sampled"]
    cfg.seed += 1
    assert read_dataset(path, cfg) != data
    with path.open("a") as stream:
        stream.write("extra,field\n")
    with pytest.raises(IngestionError):
        read_dataset(path, cfg)


def test_excel(tmp_path: Path) -> None:
    path = tmp_path / "single.xlsx"
    book = Workbook()
    sheet = book.active
    sheet.append(["code", "count"])
    sheet.append(["001", 2])
    sheet.append(["NA"])
    book.save(path)
    assert read_dataset(path).rows == (("001", "2"), ("NA", None))
    sheet["B3"] = "=1+1"
    book.save(path)
    with pytest.raises(IngestionError, match="Formula"):
        read_dataset(path)
    sheet["B3"] = None
    sheet["A2"].hyperlink = "https://example.org"
    book.save(path)
    with pytest.raises(IngestionError, match="External"):
        read_dataset(path)
    sheet["A2"].hyperlink = None
    book.create_sheet()
    book.save(path)
    with pytest.raises(IngestionError, match="exactly one"):
        read_dataset(path)


def test_generated_csv_profiles(tmp_path: Path) -> None:
    cfg = load_config(load_env=False)
    cfg.synthetic = SyntheticConfig(entities=12, children=30)
    generate(cfg, tmp_path)
    paths = sorted(tmp_path.glob("*/*/*.csv"))
    assert len(paths) == 27
    for path in paths:
        result = profile_dataset(read_dataset(path, cfg))
        json.dumps(result, allow_nan=False)
        assert result["total_rows"] == result["sampled_rows"] > 0
        if path.stem.endswith("_views"):
            hard = path.parent.name == "hard"
            assert len(result["columns"]) == (5 if hard else 3)
            assert any(c["null_ratio"] > 0 for c in result["columns"]) == (
                path.parent.name != "easy"
            )


def test_multiline_and_quotes(tmp_path: Path) -> None:
    path = tmp_path / "quoted.csv"
    path.write_text('a,b\n"one, ""two""\nthree",2\n')
    assert read_dataset(path).total_rows == 1
    path.write_text('a,b\nx"y,2\n')
    with pytest.raises(IngestionError):
        read_dataset(path)


def test_excel_width_limit(tmp_path: Path) -> None:
    path = tmp_path / "wide.xlsx"
    book = Workbook()
    book.active.append([str(i) for i in range(1025)])
    book.save(path)
    with pytest.raises(IngestionError, match="oversized"):
        read_dataset(path)
