"""
Shared utility helpers used by the CLI and dashboard.
"""

from __future__ import annotations

import pandas as pd
from pathlib import Path
from typing import Any, Dict, Optional


def format_number(value: float, decimals: int = 0) -> str:
    """Format numbers with thousands separators."""
    if pd.isna(value):
        return "N/A"
    if decimals == 0:
        return f"{int(value):,}"
    return f"{value:,.{decimals}f}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format a 0–1 fraction as a percentage string."""
    if pd.isna(value):
        return "N/A"
    return f"{value * 100:.{decimals}f}%"


def get_risk_color(risk_level: str) -> str:
    """Hex color for risk badges."""
    return {
        "High": "#ef4444",
        "Medium": "#eab308",
        "Low": "#22c55e",
    }.get(str(risk_level), "#6b7280")


def get_risk_emoji(risk_level: str) -> str:
    """Emoji indicator for risk level."""
    return {
        "High": "🔴",
        "Medium": "🟡",
        "Low": "🟢",
    }.get(str(risk_level), "⚪")


def validate_state(df: pd.DataFrame, state: str) -> bool:
    """Return True if the state exists in the dataframe."""
    return state in df["state"].unique()


def get_sorted_states(df: pd.DataFrame) -> list:
    """Alphabetical list of state names."""
    return sorted(df["state"].dropna().unique().tolist())


def get_date_range(df: pd.DataFrame):
    """Inclusive min and max dates in the dataset."""
    return df["date"].min(), df["date"].max()


def safe_divide(
    numerator: float, denominator: float, default: float = 0.0
) -> float:
    """Division that returns a default instead of raising ZeroDivisionError."""
    if denominator == 0 or pd.isna(denominator):
        return default
    return numerator / denominator


def compute_peak(df: pd.DataFrame, state: str) -> Dict[str, Optional[Any]]:
    """Date and value of the highest daily new-case count for a state."""
    subset = df[df["state"] == state].dropna(subset=["daily_cases"])
    if subset.empty:
        return {"date": None, "value": None}

    row = subset.loc[subset["daily_cases"].idxmax()]
    return {"date": row["date"].date(), "value": int(row["daily_cases"])}


def get_comparison_metrics(df: pd.DataFrame) -> list:
    """Metrics available in the state comparison dropdown."""
    base = ["positive", "daily_cases", "rolling_avg_cases", "growth_rate"]
    if "recovered" in df.columns:
        base.append("recovered")
    if "deceased" in df.columns:
        base.append("deceased")
    if "positivity_rate" in df.columns and df["positivity_rate"].notna().any():
        base.append("positivity_rate")
    return base


METRIC_LABELS = {
    "positive": "Cumulative Cases",
    "daily_cases": "Daily New Cases",
    "rolling_avg_cases": "7-Day Rolling Average",
    "growth_rate": "Growth Rate (%)",
    "recovered": "Recovered",
    "deceased": "Deceased",
    "positivity_rate": "Positivity Rate (%)",
}
