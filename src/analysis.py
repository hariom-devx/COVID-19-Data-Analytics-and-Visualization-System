"""
Statistical analysis module.

Computes KPIs, rankings, descriptive statistics, and plain-language insights
used by the CLI and Streamlit dashboard.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
from typing import Any, Dict

from src.preprocessing import get_data_profile


def total_cases_per_state(df: pd.DataFrame) -> pd.DataFrame:
    """Latest cumulative confirmed cases for each state."""
    latest = df.sort_values("date").groupby("state").last().reset_index()
    return (
        latest[["state", "positive"]]
        .rename(columns={"positive": "total_cases"})
        .sort_values("total_cases", ascending=False)
        .reset_index(drop=True)
    )


def top_n_states(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Top N states ranked by total confirmed cases."""
    return total_cases_per_state(df).head(n)


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Pearson correlation matrix for available numeric features."""
    numeric_cols = [
        "positive",
        "deceased",
        "recovered",
        "active_cases",
        "daily_cases",
        "daily_recoveries",
        "daily_deaths",
        "growth_rate",
        "rolling_avg_cases",
        "recovery_rate",
        "fatality_rate",
        "positivity_rate",
        "total_samples",
    ]
    available = [c for c in numeric_cols if c in df.columns]
    if len(available) < 2:
        return pd.DataFrame()
    return df[available].corr()


def descriptive_stats(
    df: pd.DataFrame, state: str | None = None
) -> Dict[str, Dict[str, float]]:
    """
    Mean, median, variance, std dev, min, and max for key metrics.
    """
    subset = df[df["state"] == state] if state else df
    metrics = [
        "positive",
        "daily_cases",
        "rolling_avg_cases",
        "growth_rate",
        "recovery_rate",
        "fatality_rate",
        "positivity_rate",
    ]

    stats: Dict[str, Dict[str, float]] = {}
    for col in metrics:
        if col not in subset.columns:
            continue
        series = subset[col].replace([np.inf, -np.inf], np.nan).dropna()
        if series.empty:
            continue
        stats[col] = {
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "variance": round(float(series.var()), 4),
            "std_dev": round(float(series.std()), 4),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
        }
    return stats


def overall_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """National-level summary metrics for the dashboard overview."""
    latest = df.sort_values("date").groupby("state").last().reset_index()

    total_cases = int(latest["positive"].sum())
    total_recovered = int(latest["recovered"].sum()) if "recovered" in latest else 0
    total_deceased = int(latest["deceased"].sum()) if "deceased" in latest else 0
    states_tracked = int(latest["state"].nunique())
    avg_daily = round(float(df["daily_cases"].mean()), 1)

    result = {
        "total_cases": total_cases,
        "total_recovered": total_recovered,
        "total_deceased": total_deceased,
        "states_tracked": states_tracked,
        "avg_daily_cases": avg_daily,
        "data_profile": get_data_profile(df),
    }

    if get_data_profile(df) == "testing" and "total_samples" in latest.columns:
        total_tests = int(latest["total_samples"].sum())
        avg_positivity = (
            latest["positive"].sum() / total_tests if total_tests > 0 else 0
        )
        result["total_tests"] = total_tests
        result["avg_positivity_rate"] = round(avg_positivity * 100, 2)
    else:
        result["avg_growth_rate"] = round(float(df["growth_rate"].mean()), 2)

    return result


def state_kpis(df: pd.DataFrame, state: str) -> Dict[str, Any]:
    """Summary metrics for a single state."""
    state_df = df[df["state"] == state]
    if state_df.empty:
        return {}

    latest = state_df.sort_values("date").iloc[-1]
    kpis: Dict[str, Any] = {
        "total_cases": int(latest["positive"]),
        "avg_daily_cases": round(float(state_df["daily_cases"].mean()), 1),
        "growth_rate": round(float(latest["growth_rate"]), 2),
        "risk_level": str(latest["risk_level"])
        if pd.notna(latest.get("risk_level"))
        else "Unknown",
        "data_profile": get_data_profile(df),
    }

    if "recovered" in latest:
        kpis["total_recovered"] = int(latest["recovered"])
    if "deceased" in latest:
        kpis["total_deceased"] = int(latest["deceased"])
    if "active_cases" in latest:
        kpis["active_cases"] = int(latest["active_cases"])
    if "recovery_rate" in latest and pd.notna(latest["recovery_rate"]):
        kpis["recovery_rate"] = round(float(latest["recovery_rate"]) * 100, 2)
    if "fatality_rate" in latest and pd.notna(latest["fatality_rate"]):
        kpis["fatality_rate"] = round(float(latest["fatality_rate"]) * 100, 2)

    if get_data_profile(df) == "testing" and pd.notna(latest.get("positivity_rate")):
        kpis["positivity_rate"] = round(float(latest["positivity_rate"]) * 100, 2)
        kpis["total_tests"] = int(latest["total_samples"])

    return kpis


def generate_insight(state: str, kpis: Dict[str, Any]) -> str:
    """Short markdown insight card text for the selected state."""
    risk = kpis.get("risk_level", "Unknown")
    avg_daily = kpis.get("avg_daily_cases", 0)
    growth = kpis.get("growth_rate", 0)
    profile = kpis.get("data_profile", "cases")

    if profile == "testing":
        positivity = kpis.get("positivity_rate", 0)
        if risk == "High":
            return (
                f"**{state}** is at **High Risk** based on a positivity rate of "
                f"**{positivity}%** (above 10%). Average daily new cases: **{avg_daily:,.1f}**."
            )
        if risk == "Medium":
            return (
                f"**{state}** is at **Medium Risk** with a positivity rate of "
                f"**{positivity}%** (5–10%). Keep monitoring testing trends."
            )
        return (
            f"**{state}** is at **Low Risk** with a positivity rate of "
            f"**{positivity}%** (below 5%). Average daily new cases: **{avg_daily:,.1f}**."
        )

    # Case-based dataset: explain risk using growth rate.
    if risk == "High":
        return (
            f"**{state}** shows **High** case momentum — growth rate is **{growth}%**, "
            f"above {8}%. Average daily new cases: **{avg_daily:,.1f}**."
        )
    if risk == "Medium":
        return (
            f"**{state}** shows **Medium** case momentum — growth rate is **{growth}%**. "
            f"Track the 7-day rolling average for early signals."
        )
    return (
        f"**{state}** shows **Low** case momentum — growth rate is **{growth}%**. "
        f"Average daily new cases: **{avg_daily:,.1f}**."
    )
