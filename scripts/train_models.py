"""
Train the models once and save the results the dashboard shows.

Run from the repository root:

    python scripts/train_models.py

This reads data/superstore.csv, trains on all but the final calendar year,
tests on the final year, and writes outputs/model_report.json. Rerun it when
the data or the models change; the dashboard's Models page reads that file.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_processing import clean_data, load_data  # noqa: E402
from model_reports import describe_model_report, run_model_report, save_model_report  # noqa: E402

DATA_PATH = ROOT / "data" / "superstore.csv"
REPORT_PATH = ROOT / "outputs" / "model_report.json"


def main():
    df = clean_data(load_data(str(DATA_PATH)))

    print(f"Training on {len(df):,} order lines...")

    report = run_model_report(df)

    save_model_report(report, REPORT_PATH)

    print(f"Saved {REPORT_PATH}")

    for sentence in describe_model_report(report):
        print("-", sentence)


if __name__ == "__main__":
    main()
