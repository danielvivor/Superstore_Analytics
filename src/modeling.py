"""
modeling.py

Shared helpers for the machine-learning notebooks (09 to 11).

Scikit-learn is imported inside the functions, so importing this module
(or analysis.py) does not require it.

Feature rule (BRD v2, R-ML-06): a model may only use information known when
the order is placed. Nothing derived from profit is allowed, and neither is
anything that only exists after the order has shipped (such as days to
ship).
"""

import numpy as np
import pandas as pd

# Features named in the BRD
NUMERIC_FEATURES = ["sales", "quantity", "discount"]
CATEGORICAL_FEATURES = ["category", "sub_category", "region", "segment", "ship_mode"]


def add_model_columns(df):
    """
    Return a copy of ``df`` with columns used for modelling.

    line_margin : profit / sales for the order line. A modelling target
                  only; project reporting still uses sum(profit)/sum(sales).
    list_price  : sales / (quantity * (1 - discount)), the implied price per
                  unit before discount. Built from sales, quantity and
                  discount only, so it is known at order time and does not
                  use profit.
    """
    out = df.copy()

    out["line_margin"] = out["profit"] / out["sales"]

    denominator = out["quantity"] * (1 - out["discount"])
    out["list_price"] = out["sales"] / denominator.where(denominator > 0)

    return out


def build_preprocessor(numeric, categorical, scale=False):
    """
    ColumnTransformer: numeric columns pass through (or are standardised),
    categorical columns are one-hot encoded; unseen categories are ignored.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    numeric_step = StandardScaler() if scale else "passthrough"

    return ColumnTransformer(
        [
            ("num", numeric_step, list(numeric)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical))
        ]
    )


def make_pipeline(model, numeric, categorical, scale=False):
    """Preprocessing plus model in one estimator, so no step sees test data."""
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("prep", build_preprocessor(numeric, categorical, scale=scale)),
            ("model", model)
        ]
    )


def grouped_split(df, group_col="order_id", test_size=0.2, seed=42):
    """
    Train/test split that keeps every group (default: order) on one side.

    Lines of the same order share ship mode, region and customer, so a
    random split would put near-copies of a test line into training and
    flatter the model.

    Returns (train_positions, test_positions) as integer positions.
    """
    from sklearn.model_selection import GroupShuffleSplit

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)

    train_idx, test_idx = next(splitter.split(df, groups=df[group_col]))

    return train_idx, test_idx


def regression_metrics(y_true, y_pred):
    """RMSE, MAE and R-squared."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    return {
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "r2": float(r2_score(y_true, y_pred))
    }


def stratified_grouped_split(
    y,
    groups,
    test_size=0.2,
    seed=42
):
    """
    Train/test split that is stratified on ``y`` and keeps every group
    (default use: order) on one side.

    Implemented with StratifiedGroupKFold: with k = round(1 / test_size)
    folds, the first fold is the test set, so the test share is about
    1 / k. Returns (train_positions, test_positions).
    """
    from sklearn.model_selection import StratifiedGroupKFold

    folds = max(2, int(round(1 / test_size)))

    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=seed
    )

    positions = np.arange(len(y))

    train_idx, test_idx = next(splitter.split(positions, y, groups=groups))

    return train_idx, test_idx


def choose_threshold(y_true, scores, min_precision=0.60):
    """
    Pick a decision threshold for the positive class from predicted scores.

    Rule: among thresholds whose precision is at least ``min_precision``,
    take the one with the highest F1. If none reaches that precision, take
    the threshold with the highest F1 overall.

    Use out-of-fold scores from the training data, never the test set.

    Returns (threshold, precision_target_met).
    """
    from sklearn.metrics import precision_recall_curve

    precision, recall, thresholds = precision_recall_curve(y_true, scores)

    precision, recall = precision[:-1], recall[:-1]

    f1 = 2 * precision * recall / (precision + recall + 1e-12)

    acceptable = precision >= min_precision

    if acceptable.any():
        index = int(np.argmax(np.where(acceptable, f1, -1)))
        return float(thresholds[index]), True

    return float(thresholds[int(np.argmax(f1))]), False


def loss_class_metrics(y_true, scores, threshold):
    """
    Metrics for the positive (loss-making) class at a given threshold.

    precision, recall and f1 refer to the positive class. pr_auc
    (average precision) and roc_auc do not depend on the threshold.
    flagged_pct is the share of all lines predicted positive.
    """
    from sklearn.metrics import (
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score
    )

    predicted = (np.asarray(scores) >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "flagged_pct": float(predicted.mean() * 100)
    }


def latest_year_cutoff(df, date_col="order_date"):
    """
    Date on which the final calendar year in the data begins (1 January).

    Using it as the cutoff in ``time_split`` makes the last year the test
    period.
    """
    return pd.Timestamp(year=int(df[date_col].max().year), month=1, day=1)


def time_split(df, cutoff, date_col="order_date"):
    """
    Split by date: lines ordered before ``cutoff`` train, the rest test.

    All lines of an order share one order date, so an order can never end
    up on both sides. Returns (train_positions, test_positions).
    """
    dates = df[date_col]

    train_idx = np.flatnonzero((dates < cutoff).to_numpy())
    test_idx = np.flatnonzero((dates >= cutoff).to_numpy())

    return train_idx, test_idx


def expanding_year_folds(df, n_folds=3, date_col="order_date"):
    """
    Expanding-window cross-validation folds by calendar year.

    For each of the last ``n_folds`` years in ``df``, train on every earlier
    year and validate on that year. Pass only the training period so the
    final test period is never touched.

    Returns a list of (train_positions, validation_positions) that can be
    given to scikit-learn as ``cv=``.
    """
    years = df[date_col].dt.year.to_numpy()
    distinct = np.sort(np.unique(years))

    if len(distinct) < n_folds + 1:
        raise ValueError(
            f"Need at least {n_folds + 1} calendar years, found {len(distinct)}."
        )

    folds = []

    for year in distinct[-n_folds:]:
        folds.append(
            (np.flatnonzero(years < year), np.flatnonzero(years == year))
        )

    return folds
