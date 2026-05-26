"""
Data preprocessing pipeline.

Loads raw CSV data, standardizes column names, cleans values, and builds
features used across analytics, charts, and ML modules.

Supports two common CSV formats:
  1. Case data  — Date, State, Confirmed, Deceased, Recovered, State_Name
  2. Test data  — Date, State, Total Samples, Negative, Positive
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

from src.config import (
    RISK_GROWTH_LOW,
    RISK_GROWTH_HIGH,
    RISK_POSITIVITY_LOW,
    RISK_POSITIVITY_HIGH,
    ROLLING_WINDOW_DAYS,
)


def load_data(filepath: str | Path) -> pd.DataFrame:
    """Load a CSV file. Raises FileNotFoundError if the path is invalid."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    return pd.read_csv(path)


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Convert headers to lowercase snake_case for consistent access."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _map_columns(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Map flexible column names to a standard schema.

    Returns:
        (dataframe, data_profile) where profile is 'cases' or 'testing'.
    """
    df = _normalize_column_names(df)
    rename_map = {}

    for col in df.columns:
        if col in ("date", "state", "state_name", "state_code"):
            continue
        if "date" in col:
            rename_map[col] = "date"
        elif col in ("state_name", "statename"):
            rename_map[col] = "state_name"
        elif col == "state" or (col.endswith("_state") and col != "state_name"):
            rename_map[col] = "state_code"
        elif "confirm" in col:
            rename_map[col] = "positive"
        elif col == "positive" or "positive" in col:
            rename_map[col] = "positive"
        elif "deceas" in col or "death" in col:
            rename_map[col] = "deceased"
        elif "recover" in col:
            rename_map[col] = "recovered"
        elif "total" in col and "sample" in col:
            rename_map[col] = "total_samples"
        elif "negative" in col:
            rename_map[col] = "negative"

    df = df.rename(columns=rename_map)

    # If only a single "state" column exists, treat it as the display name.
    if "state_code" not in df.columns and "state" in df.columns:
        df = df.rename(columns={"state": "state_code"})

    has_testing = "total_samples" in df.columns and "positive" in df.columns
    has_cases = "positive" in df.columns or "confirmed" in df.columns

    if "positive" not in df.columns and "confirmed" in df.columns:
        df = df.rename(columns={"confirmed": "positive"})

    if not has_testing and has_cases:
        profile = "cases"
    elif has_testing:
        profile = "testing"
    else:
        raise ValueError(
            "Unrecognized CSV format. Expected columns such as "
            "'Confirmed' or 'Positive' plus 'Date' and 'State'."
        )

    return df, profile


def clean_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """
    Clean and validate the dataset.

    - Parse dates
    - Choose readable state labels
    - Enforce numeric types
    - Remove duplicates and invalid rows
    """
    df, profile = _map_columns(df)

    required = ["date", "positive"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns after mapping: {missing}")

    # Prefer full state names in charts when available.
    if "state_name" in df.columns:
        df["state"] = df["state_name"].astype(str).str.strip()
    elif "state_code" in df.columns:
        df["state"] = df["state_code"].astype(str).str.strip()
    else:
        raise ValueError("CSV must include a State or State_Name column.")

    # Sample data uses formats like 01-Apr-20; fall back for other CSVs.
    parsed = pd.to_datetime(df["date"], format="%d-%b-%y", errors="coerce")
    if parsed.isna().mean() > 0.5:
        parsed = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    df["date"] = parsed

    numeric_cols = ["positive", "deceased", "recovered", "total_samples", "negative"]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)

    # Drop rows missing critical fields.
    df = df.dropna(subset=["date", "state", "positive"])
    df = df[df["state"].str.len() > 0]

    # One row per state per day.
    df = df.drop_duplicates(subset=["date", "state"], keep="last")
    df = df.sort_values(["state", "date"]).reset_index(drop=True)

    df.attrs["data_profile"] = profile
    return df, profile


def engineer_features(df: pd.DataFrame, profile: str) -> pd.DataFrame:
    """
    Build analytics features per state.

    Common metrics:
      - daily_cases, growth_rate, rolling_avg_cases
      - active_cases, recovery_rate, fatality_rate (case datasets)
      - positivity_rate (testing datasets)
      - risk_level
    """
    df = df.copy()
    window = ROLLING_WINDOW_DAYS

    # Daily new cases from cumulative confirmed counts.
    df["daily_cases"] = (
        df.groupby("state")["positive"]
        .diff()
        .fillna(0)
        .clip(lower=0)
    )

    if "recovered" in df.columns:
        df["daily_recoveries"] = (
            df.groupby("state")["recovered"].diff().fillna(0).clip(lower=0)
        )
    if "deceased" in df.columns:
        df["daily_deaths"] = (
            df.groupby("state")["deceased"].diff().fillna(0).clip(lower=0)
        )

    # Active cases = confirmed − recovered − deaths (cannot be negative).
    if {"recovered", "deceased"}.issubset(df.columns):
        df["active_cases"] = (
            df["positive"] - df["recovered"] - df["deceased"]
        ).clip(lower=0)
        df["recovery_rate"] = np.where(
            df["positive"] > 0,
            df["recovered"] / df["positive"],
            np.nan,
        )
        df["fatality_rate"] = np.where(
            df["positive"] > 0,
            df["deceased"] / df["positive"],
            np.nan,
        )

    # Week-over-week style growth in cumulative cases (%).
    df["growth_rate"] = (
        df.groupby("state")["positive"].pct_change().fillna(0) * 100
    )

    # Smoothed trend for charts and risk scoring.
    df["rolling_avg_cases"] = (
        df.groupby("state")["daily_cases"]
        .transform(lambda s: s.rolling(window=window, min_periods=1).mean())
    )

    if profile == "testing":
        df["daily_tests"] = (
            df.groupby("state")["total_samples"].diff().fillna(0).clip(lower=0)
        )
        df["positivity_rate"] = np.where(
            df["total_samples"] > 0,
            df["positive"] / df["total_samples"],
            np.nan,
        )
        df["risk_level"] = pd.cut(
            df["positivity_rate"],
            bins=[-np.inf, RISK_POSITIVITY_LOW, RISK_POSITIVITY_HIGH, np.inf],
            labels=["Low", "Medium", "High"],
        )
    else:
        # Case-only data: classify risk from short-term case growth.
        df["positivity_rate"] = np.nan
        df["risk_level"] = pd.cut(
            df["growth_rate"],
            bins=[-np.inf, RISK_GROWTH_LOW, RISK_GROWTH_HIGH, np.inf],
            labels=["Low", "Medium", "High"],
        )

    df.attrs["data_profile"] = profile
    return df


def get_state_data(df: pd.DataFrame, state: str) -> pd.DataFrame:
    """Return all rows for one state."""
    return df[df["state"] == state].copy()


def get_date_filtered(
    df: pd.DataFrame, start_date, end_date
) -> pd.DataFrame:
    """Filter rows inside an inclusive date range."""
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    return df[(df["date"] >= start) & (df["date"] <= end)].copy()


def get_data_profile(df: pd.DataFrame) -> str:
    """Return 'cases' or 'testing' based on pipeline metadata."""
    return df.attrs.get("data_profile", "cases")


def run_pipeline(filepath: str | Path) -> pd.DataFrame:
    """Run the full load → clean → feature engineering pipeline."""
    raw = load_data(filepath)
    cleaned, profile = clean_data(raw)
    return engineer_features(cleaned, profile)
