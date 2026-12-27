"""Tests for scripts/load_database.py (run on SQLite, so no server is needed)."""

import importlib.util
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from database import read_raw_table  # noqa: E402

spec = importlib.util.spec_from_file_location("load_database", ROOT / "scripts" / "load_database.py")
load_database = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_database)

CSV_TEXT = (
    "Row ID,Order ID,Order Date,Ship Date,Ship Mode,Customer ID,Segment,Region,"
    "Postal Code,Category,Sub-Category,Product Name,Sales,Quantity,Discount,Profit\n"
    "1,CA-1,11/8/2016,11/11/2016,Second Class,C1,Consumer,West,1841,Furniture,Chairs,Chair,261.96,2,0.0,41.91\n"
    "2,CA-2,6/12/2016,6/16/2016,Standard Class,C2,Corporate,East,10024,Technology,Phones,Phone,14.62,2,0.0,6.87\n"
)


def _setup():
    folder = Path(tempfile.mkdtemp())
    csv = folder / "mini.csv"
    csv.write_bytes(CSV_TEXT.encode("cp1252"))
    return csv, f"sqlite:///{folder / 'test.db'}"


def test_script_loads_the_csv_into_the_database(capsys):
    csv, url = _setup()

    code = load_database.main(["--csv", str(csv), "--url", url])

    assert code == 0
    assert len(read_raw_table(url)) == 2
    assert "Wrote 2 rows" in capsys.readouterr().out


def test_script_can_be_run_twice(capsys):
    csv, url = _setup()

    assert load_database.main(["--csv", str(csv), "--url", url]) == 0
    assert load_database.main(["--csv", str(csv), "--url", url]) == 0
    assert len(read_raw_table(url)) == 2


def test_script_reads_the_address_from_the_environment(monkeypatch):
    csv, url = _setup()
    monkeypatch.setenv("DATABASE_URL", url)

    assert load_database.main(["--csv", str(csv)]) == 0


def test_script_explains_a_missing_address(monkeypatch, capsys):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    csv, _ = _setup()

    assert load_database.main(["--csv", str(csv)]) == 1
    assert "DATABASE_URL" in capsys.readouterr().out


def test_script_reports_a_missing_csv(capsys):
    _, url = _setup()

    assert load_database.main(["--csv", "no_such_file.csv", "--url", url]) == 1
    assert "not found" in capsys.readouterr().out


def test_script_reports_an_unusable_database(capsys):
    csv, _ = _setup()
    bad_url = "sqlite:////no/such/folder/x.db"  # cannot be opened

    assert load_database.main(["--csv", str(csv), "--url", bad_url]) == 1
    out = capsys.readouterr().out
    assert "Could not use the database" in out
