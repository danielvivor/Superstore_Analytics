"""
data_processing.py

Load, clean, validate and prepare the Superstore dataset for exploratory
analysis, statistical testing, machine learning and the dashboard.

Definitions follow the Business Requirements Document (v2), section 4:

- One row of the dataset is an ORDER LINE; an ORDER is a distinct order_id.
- A LOSS-MAKING LINE is an order line with profit < 0.
"""

import pandas as pd

DATE_COLUMNS = ["order_date", "ship_date"]
NUMERIC_COLUMNS = ["sales", "profit", "quantity", "discount"]

# Columns that identify a row rather than describe it; ignored when
# looking for duplicate order lines.
ROW_IDENTIFIER_COLUMNS = ["row_id"]


# ----------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------

def load_data(filepath, encoding="latin1"):
    """
    Load the raw dataset (CSV file).

    Parameters
    ----------
    filepath : str
        Path to the CSV file.
    encoding : str
        File encoding. The classic Superstore CSV needs 'latin1'.

    Returns
    -------
    pd.DataFrame
    """
    return pd.read_csv(filepath, encoding=encoding)


# ----------------------------------------------------------------------
# Cleaning helpers
# ----------------------------------------------------------------------

def _clean_postal_code(series):
    """
    Return postal codes as clean strings.

    - Removes a trailing '.0' left over from float parsing.
    - Restores leading zeros on short numeric codes (e.g. 1841 -> '01841').
    - Replaces missing values with 'Unknown'.
    """
    codes = (
        series.astype("string")
        .str.strip()
        .str.replace(r"\.0+$", "", regex=True)
    )

    codes = codes.replace(
        {"": pd.NA, "nan": pd.NA, "None": pd.NA, "<NA>": pd.NA}
    )

    short_numeric = codes.str.fullmatch(r"\d{1,4}").fillna(False).astype(bool)
    codes = codes.mask(short_numeric, codes.str.zfill(5))

    return codes.fillna("Unknown")


def duplicate_mask(df, keep="first"):
    """
    Boolean mask of duplicated order lines, ignoring row identifiers.

    The raw Superstore file has a unique 'Row ID', so comparing whole rows
    can never find a duplicate. This compares every column except the
    row identifiers.

    Parameters
    ----------
    keep : {'first', 'last', False}
        'first' marks every repeat after the first occurrence.
        False marks all copies (useful for inspecting duplicates).
    """
    subset = [c for c in df.columns if c not in ROW_IDENTIFIER_COLUMNS]
    return df.duplicated(subset=subset, keep=keep)


# ----------------------------------------------------------------------
# Cleaning
# ----------------------------------------------------------------------

def clean_data(df, drop_duplicates=True, verbose=True):
    """
    Clean and standardise the dataset.

    Steps
    -----
    1. Standardise column names (lower case, underscores).
    2. Strip whitespace from text columns.
    3. Clean postal codes.
    4. Parse dates and derive ``days_to_ship``.
    5. Enforce numeric types (reporting any values that could not be parsed).
    6. Optionally remove duplicate order lines (row identifiers ignored).
    7. Derive ``is_loss_making`` (profit < 0).

    Parameters
    ----------
    df : pd.DataFrame
        Raw data. It is not modified; a cleaned copy is returned.
    drop_duplicates : bool
        If False, duplicates are kept so they can be inspected
        (see ``duplicate_mask``).
    verbose : bool
        Print a short summary of what was changed.

    Returns
    -------
    pd.DataFrame
    """
    df = df.copy()

    # 1. Standardise headers
    df.columns = (
        df.columns.str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
    )

    # 2. Strip whitespace from text columns (missing values stay missing)
    for col in df.columns:
        if col != "postal_code" and pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].str.strip()

    # 3. Postal codes
    if "postal_code" in df.columns:
        df["postal_code"] = _clean_postal_code(df["postal_code"])

    # 4. Dates and shipping duration
    for col in DATE_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    df["days_to_ship"] = (df["ship_date"] - df["order_date"]).dt.days

    # 5. Numeric type enforcement
    for col in NUMERIC_COLUMNS:
        missing_before = df[col].isna().sum()
        df[col] = pd.to_numeric(df[col], errors="coerce")
        coerced = int(df[col].isna().sum() - missing_before)

        if verbose and coerced:
            print(f"Warning: {coerced} value(s) in '{col}' could not be parsed.")

    # 6. Duplicate order lines
    if drop_duplicates:
        before_rows = len(df)
        df = df[~duplicate_mask(df)].reset_index(drop=True)

        if verbose:
            print(f"Removed {before_rows - len(df)} duplicate rows.")

    # 7. Derived flag used consistently across the project
    df["is_loss_making"] = df["profit"] < 0

    return df


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------

def validate_data(df, verbose=True):
    """
    Run data-quality checks and return them as a table.

    Returns
    -------
    pd.DataFrame
        Columns: check, count, meaning. A count of 0 means no issue found,
        except for rows marked 'info', which are context rather than problems.
    """
    checks = [
        (
            "missing_cells",
            int(df.isna().sum().sum()),
            "Empty cells across the whole table",
        ),
        (
            "duplicate_lines",
            int(duplicate_mask(df).sum()),
            "Repeated order lines (row identifiers ignored)",
        ),
        (
            "unparseable_dates",
            int(df[DATE_COLUMNS].isna().sum().sum()),
            "Order or ship dates that could not be parsed",
        ),
        (
            "negative_shipping_days",
            int((df["days_to_ship"] < 0).sum()),
            "Ship date earlier than order date",
        ),
        (
            "invalid_discounts",
            int(((df["discount"] < 0) | (df["discount"] > 1)).sum()),
            "Discount outside the 0-1 range",
        ),
        (
            "non_positive_sales",
            int((df["sales"] <= 0).sum()),
            "Sales values of zero or below",
        ),
        (
            "non_positive_quantity",
            int((df["quantity"] <= 0).sum()),
            "Quantity of zero or below",
        ),
        (
            "same_day_shipments (info)",
            int((df["days_to_ship"] == 0).sum()),
            "Ship date equal to order date; plausible, not an error",
        ),
        (
            "zero_profit_lines (info)",
            int((df["profit"] == 0).sum()),
            "Excluded from classification per BRD definitions",
        ),
    ]

    report = pd.DataFrame(checks, columns=["check", "count", "meaning"])

    if verbose:
        print(report.to_string(index=False))

    return report


if __name__ == "__main__":
    FILE_PATH = "data/superstore.csv"

    raw = load_data(FILE_PATH)
    df = clean_data(raw)

    print()
    validate_data(df)

    print("\nDataset is ready for analysis.")
