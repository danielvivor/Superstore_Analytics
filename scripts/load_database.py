"""
Copy the raw Superstore CSV into a database table.

Run from the repository root, after starting a database (see docs/database.md):

    export DATABASE_URL=postgresql://superstore:superstore@localhost:5432/superstore
    python scripts/load_database.py

or pass the address directly:

    python scripts/load_database.py --url postgresql://user:password@host:5432/dbname

The table is replaced each time, so the script is safe to rerun. Once it has
run, the dashboard reads from the database whenever DATABASE_URL is set.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_processing import load_data  # noqa: E402
from database import (  # noqa: E402
    TABLE_NAME,
    describe_url,
    get_database_url,
    read_raw_table,
    write_raw_table,
)

DEFAULT_CSV = ROOT / "data" / "superstore.csv"


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description="Load the Superstore CSV into a database table.")
    parser.add_argument("--url", help="database address; defaults to the DATABASE_URL environment variable")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="path to the CSV file")
    parser.add_argument("--table", default=TABLE_NAME, help=f"table name (default {TABLE_NAME})")

    return parser.parse_args(argv)


def main(argv=None):
    """Load the CSV and check the copy. Returns 0 on success, 1 on a problem."""
    args = parse_arguments(argv)
    url = (args.url or "").strip() or get_database_url()

    if not url:
        print("No database address. Set DATABASE_URL or pass --url (see docs/database.md).")
        return 1

    csv_path = Path(args.csv)

    if not csv_path.exists():
        print(f"CSV file not found: {csv_path}")
        return 1

    raw = load_data(str(csv_path))
    print(f"Read {len(raw):,} rows from {csv_path.name}.")

    try:
        written = write_raw_table(raw, url, table=args.table)
        stored = read_raw_table(url, table=args.table)
    except Exception as error:  # a clear message beats a long traceback for connection problems
        print(f"Could not use the database at {describe_url(url)}: {error}")
        return 1

    if len(stored) != written:
        print(f"Check failed: wrote {written:,} rows but the table holds {len(stored):,}.")
        return 1

    print(f"Wrote {written:,} rows to table '{args.table}' at {describe_url(url)} and read them back.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
