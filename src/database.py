"""
database.py

Optional PostgreSQL support.

The project works from the CSV by default. If a database URL is supplied
(the ``DATABASE_URL`` environment variable), the raw order lines are read
from a database table instead. Everything after loading is identical,
because the table holds the raw CSV rows unchanged: ``clean_data`` runs on
them exactly as it does on the CSV.

Two kinds of URL are supported:

- ``postgresql://user:password@host:5432/dbname``  (needs the packages in
  ``requirements-db.txt``)
- ``sqlite:///path/to/file.db``  (standard library only; used by the tests
  so they need no database server)
"""

import os
import re
import sqlite3

import pandas as pd

from data_processing import load_data

TABLE_NAME = "superstore_raw"
LINE_NUMBER_COLUMN = "line_no"
URL_ENVIRONMENT_VARIABLE = "DATABASE_URL"

_VALID_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------

def get_database_url(environ=None):
    """
    Return the configured database URL, or None when none is set.

    Blank values count as not set, so an empty ``DATABASE_URL=`` line in an
    environment file does not switch the database on by accident.
    """
    environ = os.environ if environ is None else environ
    value = (environ.get(URL_ENVIRONMENT_VARIABLE) or "").strip()

    return value or None


def normalise_url(url):
    """
    Point plain PostgreSQL URLs at the psycopg 3 driver.

    ``postgres://`` and ``postgresql://`` are what hosting providers hand
    out; SQLAlchemy would otherwise look for the older psycopg2 driver.
    A URL that already names a driver (``postgresql+psycopg://``) is kept.
    """
    for prefix in ("postgres://", "postgresql://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix):]

    return url


def describe_url(url):
    """The URL with any password hidden, safe to show or log."""
    return re.sub(r"(://[^:/@]+):[^@]*@", r"\1:***@", url)


def _check_table_name(table):
    """Table names are placed in SQL text, so only plain identifiers pass."""
    if not _VALID_NAME.match(table):
        raise ValueError(
            f"Invalid table name {table!r}: use letters, digits and underscores, "
            "starting with a letter or underscore."
        )

    return table


def _connect(url):
    """
    Open a connection pandas can use.

    SQLite uses the standard library. Anything else goes through SQLAlchemy,
    imported only here so the rest of the project does not need it.
    """
    if url.startswith("sqlite:///"):
        return sqlite3.connect(url[len("sqlite:///"):])

    try:
        from sqlalchemy import create_engine
    except ImportError as error:
        raise ImportError(
            "Reading from PostgreSQL needs extra packages. "
            "Install them with: pip install -r requirements-db.txt"
        ) from error

    return create_engine(normalise_url(url))


def _close(connection):
    """Close a sqlite3 connection or dispose of a SQLAlchemy engine."""
    if hasattr(connection, "dispose"):
        connection.dispose()
    else:
        connection.close()


# ----------------------------------------------------------------------
# Reading and writing
# ----------------------------------------------------------------------

def write_raw_table(df, url, table=TABLE_NAME):
    """
    Store the raw order lines in a database table, replacing any old copy.

    A ``line_no`` column records the original row order, so reading the
    table back returns the lines in the same order as the CSV.

    Returns
    -------
    int
        Number of rows written.
    """
    table = _check_table_name(table)
    connection = _connect(url)

    try:
        df.to_sql(
            table,
            connection,
            if_exists="replace",
            index=True,
            index_label=LINE_NUMBER_COLUMN,
        )
    finally:
        _close(connection)

    return len(df)


def read_raw_table(url, table=TABLE_NAME):
    """
    Read the raw order lines back, in their original order.

    The result matches what ``load_data`` returns for the CSV, so it can be
    passed to ``clean_data`` unchanged.
    """
    table = _check_table_name(table)
    connection = _connect(url)

    try:
        query = f'SELECT * FROM "{table}" ORDER BY "{LINE_NUMBER_COLUMN}"'

        try:
            df = pd.read_sql_query(query, connection)
        except Exception as error:
            raise RuntimeError(
                f"Could not read table '{table}' from {describe_url(url)}. "
                "Has it been created? Load it with: python scripts/load_database.py"
            ) from error
    finally:
        _close(connection)

    return df.drop(columns=[LINE_NUMBER_COLUMN])


def load_raw(csv_path, url=None):
    """
    Raw order lines from the database when a URL is given, else the CSV.

    Returns
    -------
    (pd.DataFrame, str)
        The raw data and its source, ``"database"`` or ``"csv"``.
    """
    if url:
        return read_raw_table(url), "database"

    return load_data(csv_path), "csv"


def load_raw_safely(csv_path, url=None):
    """
    Like ``load_raw``, but a database problem falls back to the CSV.

    A dashboard that cannot reach its database should still open, and say so,
    rather than show an error page. The fallback is never silent: the third
    value explains what happened.

    Returns
    -------
    (pd.DataFrame, str, str or None)
        The raw data, its source (``"database"`` or ``"csv"``), and a notice
        when the database was wanted but could not be used. Any password in
        the notice is hidden.
    """
    if not url:
        df, source = load_raw(csv_path)
        return df, source, None

    try:
        df, source = load_raw(csv_path, url)
        return df, source, None
    except Exception as error:
        # Never show the password, even if an error message quotes the address.
        reason = str(error).replace(url, describe_url(url))
        notice = f"The database could not be used, so the CSV file is shown instead. {reason}"

    df, source = load_raw(csv_path)

    return df, source, notice


def describe_source(source, url=None, csv_name="superstore.csv"):
    """One line saying where the data came from, with no password."""
    if source == "database" and url:
        return f"Database table `{TABLE_NAME}` at {describe_url(url)}"

    return f"CSV file `{csv_name}`"
