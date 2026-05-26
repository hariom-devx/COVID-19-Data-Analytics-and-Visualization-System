"""
Machine learning module — simple regression for case trend forecasting.

Models:
  - Linear Regression
  - Polynomial Regression (degree 2 or 3)

We predict cumulative cases over time (day index as feature).
Train/test split is chronological (no shuffle) to avoid data leakage.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
from typing import Any, Dict, Tuple

from src.config import ML_MIN_ROWS, ML_TEST_SIZE, ML_MAX_FORECAST_DAYS


def _prepare_state_series(
    df: pd.DataFrame, state: str
) -> Tuple[np.ndarray, np.ndarray, pd.Series]:
    """
    Build feature matrix X (day index) and target y (cumulative cases).

    Day index is used as a simple feature for trend fitting over time.
    This is not a production epidemiology model.
    """
    state_df = df[df["state"] == state].sort_values("date").copy()
    state_df = state_df.dropna(subset=["positive"])

    if len(state_df) < ML_MIN_ROWS:
        raise ValueError(
            f"Not enough data for '{state}' (need at least {ML_MIN_ROWS} rows)."
        )

    state_df["day_index"] = (state_df["date"] - state_df["date"].min()).dt.days
    X = state_df["day_index"].values.reshape(-1, 1)
    y = state_df["positive"].values.astype(float)
    dates = state_df["date"].reset_index(drop=True)
    return X, y, dates


def _evaluate_and_package(
    model,
    model_type: str,
    X: np.ndarray,
    y: np.ndarray,
    dates: pd.Series,
    test_size: float,
) -> Dict[str, Any]:
    """
    Chronological train/test split, fit model, return metrics and plot data.
    """
    # Time-ordered split: first (1 - test_size) for training, rest for testing.
    X_train, X_test, y_train, y_test, dates_train, dates_test = train_test_split(
        X, y, dates, test_size=test_size, shuffle=False
    )

    model.fit(X_train, y_train)
    y_pred = np.clip(model.predict(X_test), 0, None)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    return {
        "model": model,
        "model_type": model_type,
        "r2": round(float(r2), 4),
        "mae": round(float(mae), 2),
        "df_actual": pd.DataFrame({"date": dates, "actual": y}),
        "df_pred": pd.DataFrame({"date": dates_test, "predicted": y_pred}),
        "train_size": len(X_train),
        "test_size": len(X_test),
    }


def train_linear_regression(
    df: pd.DataFrame,
    state: str,
    test_size: float = ML_TEST_SIZE,
) -> Dict[str, Any]:
    """Train ordinary least-squares linear regression on day index."""
    X, y, dates = _prepare_state_series(df, state)
    model = LinearRegression()
    return _evaluate_and_package(
        model, "Linear Regression", X, y, dates, test_size
    )


def train_polynomial_regression(
    df: pd.DataFrame,
    state: str,
    degree: int = 2,
    test_size: float = ML_TEST_SIZE,
) -> Dict[str, Any]:
    """Train polynomial regression (Pipeline: expand features → linear fit)."""
    if degree < 2 or degree > 3:
        raise ValueError("Polynomial degree must be 2 or 3 for this project.")

    X, y, dates = _prepare_state_series(df, state)
    model = Pipeline(
        [
            ("poly", PolynomialFeatures(degree=degree, include_bias=False)),
            ("linear", LinearRegression()),
        ]
    )
    label = f"Polynomial Regression (degree={degree})"
    return _evaluate_and_package(model, label, X, y, dates, test_size)


def forecast_future(
    result: Dict[str, Any],
    df: pd.DataFrame,
    state: str,
    days_ahead: int = 14,
) -> pd.DataFrame:
    """
    Project cumulative cases for the next N days using the fitted model.

    Short-term projections only; use dedicated epidemiological models for real planning.
    """
    days_ahead = min(max(1, days_ahead), ML_MAX_FORECAST_DAYS)

    state_df = df[df["state"] == state].sort_values("date")
    origin = state_df["date"].min()
    last_index = (state_df["date"].max() - origin).days

    future_indices = np.arange(
        last_index + 1, last_index + 1 + days_ahead
    ).reshape(-1, 1)
    future_dates = [
        state_df["date"].max() + pd.Timedelta(days=i)
        for i in range(1, days_ahead + 1)
    ]

    preds = np.clip(result["model"].predict(future_indices), 0, None)
    return pd.DataFrame({"date": future_dates, "predicted": preds})


def compare_models(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """Train linear and polynomial models; return an R² / MAE comparison table."""
    configs = [
        ("Linear Regression", lambda: train_linear_regression(df, state)),
        ("Polynomial (degree=2)", lambda: train_polynomial_regression(df, state, 2)),
        ("Polynomial (degree=3)", lambda: train_polynomial_regression(df, state, 3)),
    ]

    rows = []
    for label, train_fn in configs:
        try:
            result = train_fn()
            rows.append(
                {
                    "Model": label,
                    "R² Score": result["r2"],
                    "MAE": result["mae"],
                    "Train Rows": result["train_size"],
                    "Test Rows": result["test_size"],
                }
            )
        except ValueError as exc:
            rows.append(
                {"Model": label, "R² Score": "—", "MAE": str(exc), "Train Rows": "—", "Test Rows": "—"}
            )

    return pd.DataFrame(rows)
