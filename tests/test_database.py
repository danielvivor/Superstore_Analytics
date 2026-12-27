"""Tests for the optional database support (run on SQLite, so no server is needed)."""

import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data_processing import clean_data, load_data  # noqa: E402
from database import (  # noqa: E402
    describe_url,
    get_database_url,
    load_raw,
    normalise_url,
    read_raw_table,
    write_raw_table,
)

CSV_TEXT = (
    "Row ID,Order ID,Order Date,Ship Date,Ship Mode,Customer ID,Segment,Region,"
    "Postal Code,Category,Sub-Category,Product Name,Sales,Quantity,Discount,Profit\n"
    '1,CA-1,11/8/2016,11/11/2016,Second Class,C1,Consumer,West,1841,Furniture,Chairs,'
    '"Hon \u201cPillow Soft\u201d Chair",261.96,2,0.0,41.91\n'
    "2,CA-1,11/8/2016,11/11/2016,Second Class,C1,Consumer,West,1841,Furniture,Tables,"
    "Oak Table,731.94,3,0.2,-30.0\n"
    "3,CA-2,6/12/2016,6/16/2016,Standard Class,C2,Corporate,East,10024,Technology,Phones,"
    "Phone X,14.62,2,0.0,6.87\n"
)


def _paths():
    folder = Path(tempfile.mkdtemp())
    csv = folder / "mini.csv"
    csv.write_bytes(CSV_TEXT.encode("cp1252"))
    return csv, f"sqlite:///{folder / 'test.db'}"


# ----------------------------------------------------------------------
# URL helpers
# ----------------------------------------------------------------------

def test_url_is_none_when_unset_or_blank():
    assert get_database_url({}) is None
    assert get_database_url({"DATABASE_URL": "   "}) is None


def test_url_is_read_from_environment():
    assert get_database_url({"DATABASE_URL": " sqlite:///x.db "}) == "sqlite:///x.db"


def test_plain_postgres_urls_use_the_psycopg3_driver():
    assert normalise_url("postgres://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalise_url("postgresql://u:p@h/db") == "postgresql+psycopg://u:p@h/db"


def test_url_with_a_driver_or_other_kind_is_left_alone():
    assert normalise_url("postgresql+psycopg://u:p@h/db") == "postgresql+psycopg://u:p@h/db"
    assert normalise_url("sqlite:///x.db") == "sqlite:///x.db"


def test_password_is_hidden_when_describing_a_url():
    text = describe_url("postgresql://user:secret@localhost:5432/db")
    assert "secret" not in text
    assert "user" in text and "localhost" in text


# ----------------------------------------------------------------------
# Round trip
# ----------------------------------------------------------------------

def test_table_round_trip_matches_the_csv_frame():
    csv, url = _paths()
    raw = load_data(csv)

    assert write_raw_table(raw, url) == 3

    pd.testing.assert_frame_equal(read_raw_table(url), raw)


def test_rows_come_back_in_csv_order():
    csv, url = _paths()
    raw = load_data(csv).iloc[::-1].reset_index(drop=True)  # not sorted by Row ID

    write_raw_table(raw, url)

    assert list(read_raw_table(url)["Row ID"]) == [3, 2, 1]


def test_cleaning_gives_the_same_result_from_database_and_csv():
    csv, url = _paths()
    write_raw_table(load_data(csv), url)

    from_csv = clean_data(load_data(csv), verbose=False)
    from_database = clean_data(read_raw_table(url), verbose=False)

    pd.testing.assert_frame_equal(from_database, from_csv)


def test_writing_again_replaces_the_table():
    csv, url = _paths()
    raw = load_data(csv)

    write_raw_table(raw, url)
    write_raw_table(raw.iloc[:2], url)

    assert len(read_raw_table(url)) == 2


# ----------------------------------------------------------------------
# Choosing the source, and failures
# ----------------------------------------------------------------------

def test_csv_is_used_when_no_url_is_given():
    csv, _ = _paths()
    df, source = load_raw(csv)

    assert source == "csv"
    assert len(df) == 3


def test_database_is_used_when_a_url_is_given():
    csv, url = _paths()
    write_raw_table(load_data(csv), url)

    df, source = load_raw(csv, url)

    assert source == "database"
    assert len(df) == 3


def test_missing_table_gives_a_helpful_error():
    _, url = _paths()

    try:
        read_raw_table(url)
    except RuntimeError as error:
        assert "load_database.py" in str(error)
    else:
        raise AssertionError("expected an error for a missing table")


def test_unsafe_table_names_are_rejected():
    _, url = _paths()

    for bad in ('x"; DROP TABLE y; --', "a b", "1abc", ""):
        try:
            read_raw_table(url, table=bad)
        except ValueError:
            continue
        raise AssertionError(f"table name {bad!r} should have been rejected")
