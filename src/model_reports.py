"""
model_reports.py

Trains the project's models once, on the full dataset with a time-based
split, and summarises the results in a JSON-friendly dict that the
dashboard can show without retraining.

Split: lines ordered before the final calendar year train; the final year
tests. Nothing is chosen on the test year: the loss-classifier threshold
and the better of two classifiers are picked on validation years inside the
training period (expanding windows by calendar year).

Models use fixed, modest settings (no search), so they are a transparent
snapshot, not the tuned results of Notebook 11.
"""

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import discount_threshold
from features import (
    HISTORY_FEATURES_NO_PROFIT,
    HISTORY_FEATURES_PROFIT,
    add_history_features
)
from modeling import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    add_model_columns,
    bootstrap_classification_ci,
    bootstrap_rmse_difference,
    choose_threshold,
    expanding_year_folds,
    latest_year_cutoff,
    loss_class_metrics,
    make_pipeline,
    regression_metrics,
    time_split
)

TARGET_RECALL = 0.60
TARGET_PRECISION = 0.60


def _plain(value):
    """Recursively turn numpy and pandas values into JSON-safe Python values (NaN becomes None)."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}

    if isinstance(value, np.ndarray):
        return _plain(value.tolist())

    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) or np.isinf(value) else float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, (pd.Timestamp, datetime.date)):
        return value.isoformat()

    return value


def _feature_sets():
    base = list(NUMERIC_FEATURES)

    return {
        "A: BRD features": base,
        "B: + history without profit": base + HISTORY_FEATURES_NO_PROFIT,
        "C: + history with profit": base + HISTORY_FEATURES_NO_PROFIT + HISTORY_FEATURES_PROFIT
    }


def run_model_report(df, seed=42, n_boot=1000):
    """
    Train and evaluate the models; return a JSON-friendly report dict.

    ``df`` is a cleaned dataset (see data_processing.clean_data). The report
    has meta, regression and classification sections; classification is
    None if the training period has too few calendar years for validation.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import LinearRegression, LogisticRegression
    from sklearn.metrics import precision_recall_curve
    import sklearn

    data = add_history_features(add_model_columns(df))
    data = data.sort_values(["order_date", "order_id"]).reset_index(drop=True)

    cutoff = latest_year_cutoff(data)
    train_idx, test_idx = time_split(data, cutoff)

    train, test = data.iloc[train_idx], data.iloc[test_idx]

    if len(train) == 0 or len(test) == 0:
        raise ValueError("The data needs at least two calendar years to split into training and test periods.")

    sets = _feature_sets()
    categorical = list(CATEGORICAL_FEATURES)

    meta = {
        "trained_at": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "train_start": train["order_date"].min(),
        "train_end": train["order_date"].max(),
        "test_start": test["order_date"].min(),
        "test_end": test["order_date"].max(),
        "cutoff": cutoff,
        "train_lines": len(train),
        "test_lines": len(test),
        "train_loss_share_pct": float((train["profit"] < 0).mean() * 100),
        "test_loss_share_pct": float((test["profit"] < 0).mean() * 100),
        "seed": seed,
        "scikit_learn": sklearn.__version__
    }

    # ------------------------------------------------------------------
    # Regression on line margin
    # ------------------------------------------------------------------
    target = "line_margin"
    y_train, y_test = train[target], test[target]

    def linear(numeric):
        return make_pipeline(LinearRegression(), numeric, categorical, scale=True, impute=True)

    def forest(numeric):
        return make_pipeline(
            RandomForestRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=-1),
            numeric, categorical, impute=True
        )

    def boosting(numeric):
        return make_pipeline(
            HistGradientBoostingRegressor(
                learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, max_iter=300, random_state=seed
            ),
            numeric, categorical
        )

    predictions = {("Mean baseline", "none"): np.full(len(test), y_train.mean())}

    for name, builder, set_name in [
        ("Linear regression", linear, "A: BRD features"),
        ("Random forest", forest, "A: BRD features"),
        ("Gradient boosting", boosting, "A: BRD features"),
        ("Gradient boosting", boosting, "B: + history without profit"),
        ("Gradient boosting", boosting, "C: + history with profit")
    ]:
        numeric = sets[set_name]
        columns = numeric + categorical

        model = builder(numeric).fit(train[columns], y_train)
        predictions[(name, set_name)] = model.predict(test[columns])

    results = [
        {"model": model, "feature_set": set_name, **regression_metrics(y_test, predicted)}
        for (model, set_name), predicted in predictions.items()
    ]

    groups = test["order_id"].to_numpy()

    def compare(label_a, key_a, label_b, key_b):
        outcome = bootstrap_rmse_difference(
            y_test, predictions[key_a], predictions[key_b], groups=groups, n_boot=n_boot, seed=seed
        )
        return {"comparison": f"{label_a} vs {label_b}", **outcome}

    boost_a = ("Gradient boosting", "A: BRD features")
    boost_b = ("Gradient boosting", "B: + history without profit")
    boost_c = ("Gradient boosting", "C: + history with profit")

    comparisons = [
        compare("Boosting (A)", boost_a, "Mean baseline", ("Mean baseline", "none")),
        compare("Boosting (A)", boost_a, "Linear (A)", ("Linear regression", "A: BRD features")),
        compare("Boosting (A)", boost_a, "Random forest (A)", ("Random forest", "A: BRD features")),
        compare("Boosting (B)", boost_b, "Boosting (A)", boost_a),
        compare("Boosting (C)", boost_c, "Boosting (B)", boost_b)
    ]

    profit_step = comparisons[-1]

    regression = {
        "target": "profit margin per order line (profit / sales)",
        "results": results,
        "comparisons": comparisons,
        "profit_history_material": bool(
            profit_step["ci_high"] < 0 and profit_step["relative_change_pct"] <= -2
        )
    }

    # ------------------------------------------------------------------
    # Loss classification
    # ------------------------------------------------------------------
    classification = None

    train_c = train[train["profit"] != 0]
    test_c = test[test["profit"] != 0]

    training_years = train_c["order_date"].dt.year.nunique()

    if training_years >= 2 and len(test_c) > 0 and train_c["profit"].lt(0).any() and (train_c["profit"] > 0).any():
        n_folds = min(3, training_years - 1)
        folds = expanding_year_folds(train_c, n_folds=n_folds)

        y_tr = (train_c["profit"] < 0).astype(int).to_numpy()
        y_te = (test_c["profit"] < 0).astype(int).to_numpy()

        numeric = sets["A: BRD features"]
        columns = numeric + categorical

        def logistic():
            return make_pipeline(
                LogisticRegression(max_iter=2000, random_state=seed), numeric, categorical, scale=True, impute=True
            )

        def boosted():
            return make_pipeline(
                HistGradientBoostingClassifier(
                    learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=20, max_iter=200, random_state=seed
                ),
                numeric, categorical
            )

        rows = []
        test_scores = {}
        thresholds = {}
        validation_auc = {}

        for name, builder in [("Logistic regression", logistic), ("Gradient boosting", boosted)]:
            truth, scores = [], []

            for tr, va in folds:
                fitted = builder().fit(train_c.iloc[tr][columns], y_tr[tr])
                scores.append(fitted.predict_proba(train_c.iloc[va][columns])[:, 1])
                truth.append(y_tr[va])

            truth, scores = np.concatenate(truth), np.concatenate(scores)

            threshold, _ = choose_threshold(truth, scores, min_precision=TARGET_PRECISION)
            validation_auc[name] = loss_class_metrics(truth, scores, threshold)["pr_auc"]
            thresholds[name] = threshold

            final = builder().fit(train_c[columns], y_tr)
            test_scores[name] = final.predict_proba(test_c[columns])[:, 1]

            rows.append(
                {"model": name, "validation_pr_auc": validation_auc[name],
                 **loss_class_metrics(y_te, test_scores[name], threshold)}
            )

        rule_level = discount_threshold(train_c)["threshold_level"]
        rule_from = rule_level if rule_level is not None else 0.30

        prevalence = float(y_te.mean())

        rows.append(
            {"model": "Majority class (never flags)", "validation_pr_auc": None,
             **loss_class_metrics(y_te, np.zeros(len(y_te)), 0.5), "pr_auc": prevalence, "roc_auc": 0.5}
        )
        rows.append(
            {"model": f"Rule: discount >= {rule_from:.0%}", "validation_pr_auc": None,
             **loss_class_metrics(y_te, test_c["discount"].to_numpy(), rule_from)}
        )

        best = max(validation_auc, key=validation_auc.get)

        interval = bootstrap_classification_ci(
            y_te, test_scores[best], test_c["order_id"].to_numpy(), thresholds[best], n_boot=n_boot, seed=seed
        )

        def curve(name):
            precision, recall, _ = precision_recall_curve(y_te, test_scores[name])
            keep = np.unique(np.linspace(0, len(precision) - 1, min(150, len(precision))).astype(int))
            return {"precision": precision[keep], "recall": recall[keep]}

        classification = {
            "results": rows,
            "best_model": best,
            "threshold": thresholds[best],
            "interval": interval,
            "targets": {"recall": TARGET_RECALL, "precision": TARGET_PRECISION},
            "prevalence_test": prevalence,
            "rule_from": float(rule_from),
            "curves": {"best": curve(best), "logistic": curve("Logistic regression")},
            "folds": int(n_folds)
        }

    return _plain({"meta": meta, "regression": regression, "classification": classification})


def save_model_report(report, path):
    """Write a report to a JSON file (folders are created)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")


def load_model_report(path):
    """Read a report from a JSON file, or None if it does not exist."""
    path = Path(path)

    if not path.exists():
        return None

    return json.loads(path.read_text(encoding="utf-8"))


def describe_model_report(report):
    """Plain-English sentences summarising a report."""
    meta = report["meta"]
    regression = report["regression"]
    sentences = [
        f"Trained on orders from {meta['train_start'][:10]} to {meta['train_end'][:10]} "
        f"({meta['train_lines']:,} lines) and tested on {meta['test_start'][:10]} to {meta['test_end'][:10]} "
        f"({meta['test_lines']:,} lines). Nothing was chosen on the test period."
    ]

    comparisons = {row["comparison"]: row for row in regression["comparisons"]}
    results = {(row["model"], row["feature_set"]): row for row in regression["results"]}

    boost = results[("Gradient boosting", "A: BRD features")]

    def verdict(label):
        row = comparisons[label]
        return "clearly beats" if row["ci_high"] < 0 else "does not clearly beat"

    sentences.append(
        f"Profit margin model: gradient boosting on the BRD features has an R-squared of {boost['r2']:.3f} on the "
        f"test period. It {verdict('Boosting (A) vs Mean baseline')} the mean baseline, "
        f"{verdict('Boosting (A) vs Linear (A)')} the linear model and "
        f"{verdict('Boosting (A) vs Random forest (A)')} the Random Forest (95% intervals from resampling test orders)."
    )

    history_b = comparisons["Boosting (B) vs Boosting (A)"]
    history_c = comparisons["Boosting (C) vs Boosting (B)"]

    sentences.append(
        f"History without profit changes the error by {history_b['relative_change_pct']:+.1f}%; adding "
        f"profit-based history changes it by a further {history_c['relative_change_pct']:+.1f}%. "
        + (
            "Profit-based history helps materially, so the requirement on profit-derived features would need amending."
            if regression["profit_history_material"]
            else "Profit-based history does not help materially, so the requirement can stay as written."
        )
    )

    classification = report["classification"]

    if classification is None:
        sentences.append("The loss classifier was not trained: the training period has too few calendar years to validate it.")
        return sentences

    interval = classification["interval"]
    targets = classification["targets"]

    met = interval["recall"] >= targets["recall"] and interval["precision"] >= targets["precision"]

    sentences.append(
        f"Loss classifier ({classification['best_model']}, chosen on validation years): recall "
        f"{interval['recall']:.2f} (95% interval {interval['recall_ci_low']:.2f} to {interval['recall_ci_high']:.2f}) "
        f"and precision {interval['precision']:.2f} ({interval['precision_ci_low']:.2f} to {interval['precision_ci_high']:.2f}) "
        f"on the test period, against targets of {targets['recall']:.2f} for both: "
        + ("both met on the point estimates" if met else "not both met")
        + "."
    )

    rows = {row["model"]: row for row in classification["results"]}
    rule = next(row for name, row in rows.items() if name.startswith("Rule"))
    best = rows[classification["best_model"]]

    sentences.append(
        "The model "
        + ("improves on" if best["f1"] > rule["f1"] else "does no better than")
        + f" a simple discount rule (F1 {best['f1']:.2f} against {rule['f1']:.2f})"
        + ("." if best["f1"] > rule["f1"] else ", which is easier to explain and enforce.")
    )

    return sentences
