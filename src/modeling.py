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
