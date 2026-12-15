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


def build_preprocessor(numeric, categorical, scale=False, impute=False):
    """
    ColumnTransformer: numeric columns pass through (or are standardised),
    categorical columns are one-hot encoded; unseen categories are ignored.

    impute=True fills missing numeric values with the median and adds a
    "was missing" indicator column, for models that cannot take NaN. Output
    is always a dense array.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    if impute:
        steps = [("impute", SimpleImputer(strategy="median", add_indicator=True))]

        if scale:
            steps.append(("scale", StandardScaler()))

        numeric_step = Pipeline(steps)

    elif scale:
        numeric_step = StandardScaler()

    else:
        numeric_step = "passthrough"

    return ColumnTransformer(
        [
            ("num", numeric_step, list(numeric)),
            ("cat", OneHotEncoder(handle_unknown="ignore"), list(categorical))
        ],
        sparse_threshold=0
    )


def make_pipeline(model, numeric, categorical, scale=False, impute=False):
    """Preprocessing plus model in one estimator, so no step sees test data."""
    from sklearn.pipeline import Pipeline

    return Pipeline(
        [
            ("prep", build_preprocessor(numeric, categorical, scale=scale, impute=impute)),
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


def bootstrap_rmse_difference(
    y_true,
    pred_a,
    pred_b,
    groups,
    n_boot=2000,
    confidence=0.95,
    seed=42
):
    """
    Is model A's RMSE really different from model B's on the same test data?

    Whole groups (orders) are resampled with replacement, so lines of one
    order stay together, and RMSE(A) - RMSE(B) is recomputed each time.

    A negative difference means A has the lower error (A is better). If the
    interval excludes zero, the gap is unlikely to be chance.

    Returns a dict: rmse_a, rmse_b, difference, relative_change_pct
    (difference as % of RMSE(B)), ci_low, ci_high, n_groups.
    """
    y = np.asarray(y_true, dtype=float)
    a = np.asarray(pred_a, dtype=float)
    b = np.asarray(pred_b, dtype=float)

    codes, uniques = pd.factorize(np.asarray(groups))
    k = len(uniques)

    counts = np.bincount(codes, minlength=k).astype(float)
    sse_a = np.bincount(codes, weights=(y - a) ** 2, minlength=k)
    sse_b = np.bincount(codes, weights=(y - b) ** 2, minlength=k)

    rmse_a = float(np.sqrt(sse_a.sum() / counts.sum()))
    rmse_b = float(np.sqrt(sse_b.sum() / counts.sum()))

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, k, size=(n_boot, k))

    total = counts[picks].sum(axis=1)
    boot_a = np.sqrt(sse_a[picks].sum(axis=1) / total)
    boot_b = np.sqrt(sse_b[picks].sum(axis=1) / total)

    lower = (1 - confidence) / 2 * 100
    upper = (1 + confidence) / 2 * 100
    low, high = np.percentile(boot_a - boot_b, [lower, upper])

    return {
        "rmse_a": rmse_a,
        "rmse_b": rmse_b,
        "difference": rmse_a - rmse_b,
        "relative_change_pct": (rmse_a - rmse_b) / rmse_b * 100,
        "ci_low": float(low),
        "ci_high": float(high),
        "n_groups": k
    }


def bootstrap_classification_ci(
    y_true,
    scores,
    groups,
    threshold,
    n_boot=2000,
    confidence=0.95,
    seed=42
):
    """
    Confidence intervals for precision and recall of the positive class.

    Whole groups (orders) are resampled with replacement, so lines of one
    order stay together. Predictions are positive where score >= threshold.

    Returns a dict with precision, precision_ci_low, precision_ci_high,
    recall, recall_ci_low, recall_ci_high and n_groups.
    """
    y = np.asarray(y_true).astype(int)
    predicted = (np.asarray(scores) >= threshold).astype(int)

    codes, uniques = pd.factorize(np.asarray(groups))
    k = len(uniques)

    tp = np.bincount(codes, weights=((predicted == 1) & (y == 1)).astype(float), minlength=k)
    fp = np.bincount(codes, weights=((predicted == 1) & (y == 0)).astype(float), minlength=k)
    fn = np.bincount(codes, weights=((predicted == 0) & (y == 1)).astype(float), minlength=k)

    def ratio(numerator, denominator):
        return numerator / np.maximum(denominator, 1)

    rng = np.random.default_rng(seed)
    picks = rng.integers(0, k, size=(n_boot, k))

    tp_b, fp_b, fn_b = tp[picks].sum(axis=1), fp[picks].sum(axis=1), fn[picks].sum(axis=1)

    precision_b = ratio(tp_b, tp_b + fp_b)
    recall_b = ratio(tp_b, tp_b + fn_b)

    lower = (1 - confidence) / 2 * 100
    upper = (1 + confidence) / 2 * 100

    p_low, p_high = np.percentile(precision_b, [lower, upper])
    r_low, r_high = np.percentile(recall_b, [lower, upper])

    return {
        "precision": float(ratio(tp.sum(), tp.sum() + fp.sum())),
        "precision_ci_low": float(p_low),
        "precision_ci_high": float(p_high),
        "recall": float(ratio(tp.sum(), tp.sum() + fn.sum())),
        "recall_ci_low": float(r_low),
        "recall_ci_high": float(r_high),
        "n_groups": k
    }
