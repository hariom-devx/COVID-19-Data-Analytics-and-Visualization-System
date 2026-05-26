"""
Plotly chart builders for the Streamlit dashboard.

Each function returns a styled figure with consistent dark-theme layout.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from typing import Optional

from src.preprocessing import get_data_profile

# Color palette (dark dashboard friendly)
PALETTE = {
    "primary": "#3b82f6",
    "secondary": "#f59e0b",
    "success": "#22c55e",
    "danger": "#ef4444",
    "warning": "#eab308",
    "muted": "#6b7280",
}

RISK_COLORS = {"Low": "#22c55e", "Medium": "#eab308", "High": "#ef4444"}


def _base_layout(
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 420,
) -> dict:
    """Shared Plotly layout for a consistent dashboard look."""
    return dict(
        title=dict(text=title, font=dict(size=17, color="#f9fafb")),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e5e7eb", size=12),
        height=height,
        xaxis=dict(
            title=xaxis_title,
            gridcolor="#374151",
            zerolinecolor="#374151",
            showgrid=True,
        ),
        yaxis=dict(
            title=yaxis_title,
            gridcolor="#374151",
            zerolinecolor="#374151",
            showgrid=True,
        ),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            bordercolor="#4b5563",
            font=dict(color="#e5e7eb"),
        ),
        margin=dict(l=56, r=24, t=56, b=48),
        hovermode="x unified",
    )


def line_cases_over_time(df: pd.DataFrame, state: str) -> go.Figure:
    """Cumulative confirmed cases over time."""
    state_df = df[df["state"] == state].sort_values("date")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=state_df["date"],
            y=state_df["positive"],
            mode="lines",
            name="Cumulative Cases",
            line=dict(color=PALETTE["primary"], width=2.5),
            fill="tozeroy",
            fillcolor="rgba(59,130,246,0.12)",
        )
    )
    fig.update_layout(
        **_base_layout(
            f"Cumulative Confirmed Cases — {state}",
            "Date",
            "Cases",
        )
    )
    return fig


def line_recovery_and_deaths(df: pd.DataFrame, state: str) -> go.Figure:
    """Recovered and deceased counts over time (when available)."""
    state_df = df[df["state"] == state].sort_values("date")
    fig = go.Figure()

    if "recovered" in state_df.columns:
        fig.add_trace(
            go.Scatter(
                x=state_df["date"],
                y=state_df["recovered"],
                mode="lines",
                name="Recovered",
                line=dict(color=PALETTE["success"], width=2),
            )
        )
    if "deceased" in state_df.columns:
        fig.add_trace(
            go.Scatter(
                x=state_df["date"],
                y=state_df["deceased"],
                mode="lines",
                name="Deceased",
                line=dict(color=PALETTE["danger"], width=2),
            )
        )

    fig.update_layout(
        **_base_layout(
            f"Recovery & Mortality Trend — {state}",
            "Date",
            "Count",
        )
    )
    return fig


def line_positivity_rate(df: pd.DataFrame, state: str) -> go.Figure:
    """Positivity rate with reference thresholds (testing datasets only)."""
    state_df = df[df["state"] == state].sort_values("date")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=state_df["date"],
            y=state_df["positivity_rate"] * 100,
            mode="lines",
            name="Positivity Rate (%)",
            line=dict(color=PALETTE["warning"], width=2),
        )
    )
    fig.add_hline(
        y=5,
        line_dash="dash",
        line_color=PALETTE["warning"],
        annotation_text="Medium (5%)",
    )
    fig.add_hline(
        y=10,
        line_dash="dash",
        line_color=PALETTE["danger"],
        annotation_text="High (10%)",
    )
    fig.update_layout(
        **_base_layout(
            f"Positivity Rate — {state}",
            "Date",
            "Positivity (%)",
        )
    )
    return fig


def line_growth_rate(df: pd.DataFrame, state: str) -> go.Figure:
    """Day-over-day growth in cumulative cases (%)."""
    state_df = df[df["state"] == state].sort_values("date")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=state_df["date"],
            y=state_df["growth_rate"],
            mode="lines",
            name="Growth Rate (%)",
            line=dict(color=PALETTE["secondary"], width=2),
        )
    )
    fig.add_hline(y=2, line_dash="dot", line_color=PALETTE["success"], annotation_text="Low")
    fig.add_hline(y=8, line_dash="dot", line_color=PALETTE["danger"], annotation_text="High")
    fig.update_layout(
        **_base_layout(
            f"Case Growth Rate — {state}",
            "Date",
            "Growth (%)",
        )
    )
    return fig


def line_daily_cases_with_rolling(df: pd.DataFrame, state: str) -> go.Figure:
    """Daily new cases with a 7-day rolling average overlay."""
    state_df = df[df["state"] == state].sort_values("date")
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=state_df["date"],
            y=state_df["daily_cases"],
            name="Daily New Cases",
            marker_color=PALETTE["primary"],
            opacity=0.55,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=state_df["date"],
            y=state_df["rolling_avg_cases"],
            mode="lines",
            name="7-Day Rolling Avg",
            line=dict(color=PALETTE["secondary"], width=2.5),
        )
    )
    fig.update_layout(
        **_base_layout(
            f"Daily New Cases & 7-Day Average — {state}",
            "Date",
            "Cases",
        )
    )
    return fig


def bar_top_states(top_df: pd.DataFrame) -> go.Figure:
    """Horizontal bar chart of states ranked by total cases."""
    fig = go.Figure(
        go.Bar(
            x=top_df["total_cases"],
            y=top_df["state"],
            orientation="h",
            marker=dict(
                color=top_df["total_cases"],
                colorscale=[[0, "#1e3a5f"], [1, "#3b82f6"]],
                showscale=False,
            ),
            text=top_df["total_cases"].apply(lambda x: f"{x:,}"),
            textposition="outside",
        )
    )
    fig.update_layout(
        **_base_layout("Top States by Total Confirmed Cases", "Total Cases", "State")
    )
    fig.update_layout(yaxis=dict(autorange="reversed"))
    return fig


def heatmap_correlation(corr_matrix: pd.DataFrame) -> go.Figure:
    """Correlation heatmap for numeric features."""
    if corr_matrix.empty:
        fig = go.Figure()
        fig.update_layout(**_base_layout("Not enough numeric columns for correlation"))
        return fig

    fig = go.Figure(
        go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.index.tolist(),
            colorscale="RdBu",
            zmid=0,
            text=np.round(corr_matrix.values, 2),
            texttemplate="%{text}",
            textfont=dict(size=10),
            hoverongaps=False,
        )
    )
    fig.update_layout(**_base_layout("Feature Correlation Matrix"))
    fig.update_layout(margin=dict(l=120, r=24, t=56, b=120))
    return fig


def line_compare_states(
    df: pd.DataFrame,
    state1: str,
    state2: str,
    metric: str = "positive",
) -> go.Figure:
    """Overlay two states for one metric."""
    labels = {
        "positive": "Cumulative Cases",
        "daily_cases": "Daily New Cases",
        "rolling_avg_cases": "7-Day Rolling Avg Cases",
        "growth_rate": "Growth Rate (%)",
        "recovered": "Recovered",
        "deceased": "Deceased",
        "positivity_rate": "Positivity Rate (%)",
    }
    y_title = labels.get(metric, metric)
    fig = go.Figure()

    for state, color in [
        (state1, PALETTE["primary"]),
        (state2, PALETTE["secondary"]),
    ]:
        sdf = df[df["state"] == state].sort_values("date")
        y_vals = sdf[metric]
        if metric == "positivity_rate":
            y_vals = y_vals * 100
        fig.add_trace(
            go.Scatter(
                x=sdf["date"],
                y=y_vals,
                mode="lines",
                name=state,
                line=dict(color=color, width=2.5),
            )
        )

    fig.update_layout(
        **_base_layout(
            f"Comparison: {state1} vs {state2}",
            "Date",
            y_title,
        )
    )
    return fig


def line_predictions(
    df_actual: pd.DataFrame,
    df_pred: pd.DataFrame,
    state: str,
) -> go.Figure:
    """Actual vs predicted values on the held-out test split."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_actual["date"],
            y=df_actual["actual"],
            mode="lines",
            name="Actual (full series)",
            line=dict(color=PALETTE["primary"], width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df_pred["date"],
            y=df_pred["predicted"],
            mode="lines+markers",
            name="Predicted (test set)",
            line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
            marker=dict(size=4),
        )
    )
    fig.update_layout(
        **_base_layout(
            f"Model Fit on Test Data — {state}",
            "Date",
            "Cumulative Cases",
        )
    )
    return fig


def line_forecast(
    historical: pd.DataFrame,
    forecast: pd.DataFrame,
    state: str,
    days: int,
) -> go.Figure:
    """Historical cases plus short-term forecast."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=historical["date"],
            y=historical["actual"],
            mode="lines",
            name="Historical",
            line=dict(color=PALETTE["primary"], width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["predicted"],
            mode="lines",
            name="Forecast",
            line=dict(color=PALETTE["secondary"], width=2, dash="dash"),
            fill="tozeroy",
            fillcolor="rgba(245,158,11,0.12)",
        )
    )
    fig.update_layout(
        **_base_layout(
            f"{days}-Day Case Forecast — {state}",
            "Date",
            "Cumulative Cases",
        )
    )
    return fig


def pie_risk_distribution(df: pd.DataFrame) -> go.Figure:
    """Share of records in each risk bucket."""
    counts = df["risk_level"].value_counts().reset_index()
    counts.columns = ["risk_level", "count"]
    colors = [RISK_COLORS.get(str(r), "#888") for r in counts["risk_level"]]

    fig = go.Figure(
        go.Pie(
            labels=counts["risk_level"],
            values=counts["count"],
            hole=0.45,
            marker=dict(colors=colors),
            textinfo="label+percent",
            textfont=dict(size=12, color="#f9fafb"),
        )
    )
    profile = get_data_profile(df)
    subtitle = (
        "Based on positivity rate"
        if profile == "testing"
        else "Based on case growth rate"
    )
    fig.update_layout(**_base_layout(f"Risk Distribution ({subtitle})"))
    return fig


def scatter_cases_overview(df: pd.DataFrame) -> go.Figure:
    """
    Scatter of total cases vs growth rate (latest snapshot per state).
    Works well for the bundled Indian states dataset.
    """
    latest = df.sort_values("date").groupby("state").last().reset_index()
    fig = px.scatter(
        latest,
        x="positive",
        y="growth_rate",
        color="risk_level",
        size="daily_cases",
        hover_name="state",
        color_discrete_map=RISK_COLORS,
        labels={
            "positive": "Total Cases",
            "growth_rate": "Growth Rate (%)",
            "risk_level": "Risk Level",
            "daily_cases": "Latest Daily Cases",
        },
        title="Case Burden vs Growth Rate (Latest per State)",
    )
    fig.update_traces(marker=dict(line=dict(width=0.5, color="#111827")))
    fig.update_layout(
        **_base_layout(
            "Case Burden vs Growth Rate",
            "Total Confirmed Cases",
            "Growth Rate (%)",
        )
    )
    return fig


def scatter_tests_vs_positivity(df: pd.DataFrame) -> go.Figure:
    """Testing scatter — only meaningful for testing-profile datasets."""
    latest = df.sort_values("date").groupby("state").last().reset_index()
    fig = px.scatter(
        latest,
        x="total_samples",
        y=latest["positivity_rate"] * 100,
        color="risk_level",
        size="positive",
        hover_name="state",
        color_discrete_map=RISK_COLORS,
        labels={
            "total_samples": "Total Tests",
            "y": "Positivity Rate (%)",
            "risk_level": "Risk Level",
        },
        title="Testing Volume vs Positivity (Latest per State)",
    )
    fig.update_layout(
        **_base_layout(
            "Tests vs Positivity",
            "Total Tests",
            "Positivity Rate (%)",
        )
    )
    return fig
