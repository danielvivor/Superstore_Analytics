"""
Tests for src/model_reports.py.

Run with:  python -m pytest tests/
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from model_reports import (  # noqa: E402
    describe_model_report,
    load_model_report,
    run_model_report,
    save_model_report
)


def make_orders(years=(2018, 2019, 2020, 2021), orders_per_year=500, seed=0):
    """
    Order lines where margin = 20% - 60% x discount plus noise, so deep
    discounts lose money. Nothing about a product's past helps, so history
    features should add nothing.
    """
    rng = np.random.default_rng(seed)
    rows = []
    number = 0

    for year in years:
        for _ in range(orders_per_year):
            date = pd.Timestamp(year=year, month=1, day=1) + pd.Timedelta(days=int(rng.integers(0, 360)))
            customer = f"C{int(rng.integers(0, 150))}"
            region = str(rng.choice(["West", "East", "South", "Central"]))
            mode = str(rng.choice(["Standard Class", "Second Class", "First Class"]))
            segment = ["Consumer", "Corporate", "Home Office"][int(customer[1:]) % 3]

            for _line in range(int(rng.integers(1, 3))):
                discount = float(rng.choice([0.0, 0.0, 0.1, 0.2, 0.4, 0.5]))
                sub = str(rng.choice(["Tables", "Chairs", "Phones", "Paper"]))
                sales = float(np.exp(rng.normal(4, 0.5)))
                margin = 0.20 - 0.6 * discount + float(rng.normal(0, 0.04))

                rows.append(
                    {
                        "order_id": f"O{number}", "customer_id": customer, "order_date": date,
                        "region": region, "ship_mode": mode, "segment": segment,
                        "category": "Furniture" if sub in ("Tables", "Chairs") else "Other",
                        "sub_category": sub,
                        "product_id": f"{sub[:3].upper()}-{int(rng.integers(1, 15)):03d}",
                        "product_name": f"{sub} item",
                        "quantity": int(rng.integers(1, 6)),
                        "sales": sales, "discount": discount, "profit": sales * margin
                    }
                )

            number += 1

    return pd.DataFrame(rows)


def test_split_is_by_time_and_nothing_is_lost():
    df = make_orders()
    report = run_model_report(df, n_boot=200)

    meta = report["meta"]

    assert meta["train_end"] < meta["test_start"]
    assert meta["test_start"].startswith("2021")
    assert meta["train_lines"] + meta["test_lines"] == len(df)


def test_models_find_the_planted_discount_effect_and_beat_the_mean():
    report = run_model_report(make_orders(), n_boot=200)

    results = {(row["model"], row["feature_set"]): row for row in report["regression"]["results"]}

    assert results[("Mean baseline", "none")]["r2"] < 0.02
    assert results[("Linear regression", "A: BRD features")]["r2"] > 0.8
    assert results[("Gradient boosting", "A: BRD features")]["r2"] > 0.8

    comparisons = {row["comparison"]: row for row in report["regression"]["comparisons"]}

    assert comparisons["Boosting (A) vs Mean baseline"]["ci_high"] < 0
    assert len(report["regression"]["results"]) == 6


def test_history_without_a_planted_signal_does_not_count_as_material():
    report = run_model_report(make_orders(), n_boot=200)

    assert report["regression"]["profit_history_material"] is False


def test_the_loss_classifier_meets_the_targets_on_a_clear_signal():
    classification = run_model_report(make_orders(), n_boot=200)["classification"]

    interval = classification["interval"]

    assert interval["recall"] >= 0.6 and interval["precision"] >= 0.6
    assert 0 < classification["threshold"] < 1
    assert classification["best_model"] in {"Logistic regression", "Gradient boosting"}

    names = [row["model"] for row in classification["results"]]
    assert "Majority class (never flags)" in names
    assert any(name.startswith("Rule: discount") for name in names)

    majority = next(row for row in classification["results"] if row["model"].startswith("Majority"))
    assert majority["recall"] == 0

    curve = classification["curves"]["best"]
    assert len(curve["precision"]) == len(curve["recall"]) <= 150


def test_the_report_is_valid_json_without_nan_and_round_trips():
    report = run_model_report(make_orders(), n_boot=100)

    text = json.dumps(report, allow_nan=False)           # raises if any NaN or inf remains

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "nested" / "report.json"
        save_model_report(report, path)

        assert load_model_report(path) == json.loads(text)


def test_a_missing_report_file_loads_as_none():
    assert load_model_report(Path(tempfile.gettempdir()) / "no_such_report_12345.json") is None


def test_captions_state_the_split_the_verdicts_and_the_targets():
    text = " ".join(describe_model_report(run_model_report(make_orders(), n_boot=200)))

    assert "Nothing was chosen on the test period" in text
    assert "clearly beats the mean baseline" in text
    assert "Loss classifier (" in text
    assert "both met on the point estimates" in text
    assert "Profit-based history does not help materially" in text


def test_two_years_cannot_validate_the_classifier():
    report = run_model_report(make_orders(years=(2020, 2021)), n_boot=100)

    assert report["classification"] is None
    assert "too few calendar years" in " ".join(describe_model_report(report))


def test_one_year_cannot_be_split():
    try:
        run_model_report(make_orders(years=(2021,)), n_boot=50)
        assert False, "expected a ValueError"
    except ValueError as error:
        assert "two calendar years" in str(error)
