"""
Keeps docs/data_dictionary.md honest: every column that the code produces
must be documented in the matching section.

Run with:  python -m pytest tests/
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analysis import customer_rfm, monthly_summary, order_table  # noqa: E402
from data_processing import clean_data  # noqa: E402
from features import add_history_features  # noqa: E402
from modeling import add_model_columns  # noqa: E402

DICTIONARY = ROOT / "docs" / "data_dictionary.md"

RAW_COLUMNS = [
    "Row ID", "Order ID", "Order Date", "Ship Date", "Ship Mode", "Customer ID", "Customer Name",
    "Segment", "Country", "City", "State", "Postal Code", "Region", "Product ID", "Category",
    "Sub-Category", "Product Name", "Sales", "Quantity", "Discount", "Profit"
]


def documented_columns():
    """Map each '## n. title' heading to the set of `column` names in its table rows."""
    sections = {}
    current = None

    for line in DICTIONARY.read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            current = line[3:].strip()
            sections[current] = set()
        elif current is not None:
            match = re.match(r"^\| `([a-z_0-9]+)` \|", line)
            if match:
                sections[current].add(match.group(1))

    return sections


def section(sections, prefix):
    matches = [name for name in sections if name.startswith(prefix)]
    assert len(matches) == 1, f"expected one section starting with {prefix!r}, found {matches}"
    return sections[matches[0]]


def sample_raw():
    """A small file with the standard headers, enough for every builder to run."""
    rows = []

    for number in range(8):
        rows.append(
            {
                "Row ID": number + 1,
                "Order ID": f"CA-2020-{100 + number // 2}",
                "Order Date": f"0{1 + number // 4}/1{number % 3}/2020",
                "Ship Date": f"0{1 + number // 4}/1{number % 3 + 2}/2020",
                "Ship Mode": "Standard Class",
                "Customer ID": f"CU-{number % 3}",
                "Customer Name": "Some One",
                "Segment": "Consumer",
                "Country": "United States",
                "City": "Town",
                "State": "State",
                "Postal Code": 1841,
                "Region": "West",
                "Product ID": f"FUR-TA-{number % 4}",
                "Category": "Furniture",
                "Sub-Category": "Tables",
                "Product Name": "A table",
                "Sales": 100.0 + number,
                "Quantity": 2,
                "Discount": 0.1 * (number % 3),
                "Profit": 10.0 - 4 * (number % 4)
            }
        )

    return pd.DataFrame(rows)


def test_the_raw_headers_used_here_match_the_documented_source_columns():
    cleaned = {
        header.strip().lower().replace(" ", "_").replace("-", "_") for header in RAW_COLUMNS
    }

    assert cleaned == section(documented_columns(), "1.")


def test_every_cleaned_column_is_documented():
    cleaned = clean_data(sample_raw(), verbose=False)

    documented = section(documented_columns(), "1.") | section(documented_columns(), "2.")

    assert set(cleaned.columns) <= documented, set(cleaned.columns) - documented


def test_modelling_and_history_columns_are_documented():
    sections = documented_columns()

    cleaned = clean_data(sample_raw(), verbose=False)
    modelled = add_model_columns(cleaned)
    history = add_history_features(modelled)

    added_by_model = set(modelled.columns) - set(cleaned.columns)
    added_by_history = set(history.columns) - set(modelled.columns)

    assert added_by_model == section(sections, "3.")
    assert added_by_history == section(sections, "4.")


def test_order_customer_and_monthly_tables_are_documented():
    sections = documented_columns()

    cleaned = clean_data(sample_raw(), verbose=False)

    assert set(order_table(cleaned).columns) == section(sections, "5.")
    assert set(customer_rfm(cleaned).columns) == section(sections, "6.")
    assert set(monthly_summary(cleaned).columns) == section(sections, "7.")


def test_the_dictionary_documents_no_column_that_the_code_does_not_produce():
    """Guards against stale entries: every documented source and cleaning column must exist."""
    cleaned = clean_data(sample_raw(), verbose=False)

    documented = section(documented_columns(), "1.") | section(documented_columns(), "2.")

    assert documented == set(cleaned.columns)
