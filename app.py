"""
COVID-19 Data Analytics — Streamlit dashboard.

Usage (from project root):
    streamlit run app.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st
import pandas as pd

from src.config import DATA_PATH, ML_MAX_FORECAST_DAYS, TOP_N_STATES
from src.preprocessing import run_pipeline, get_data_profile
from src.analysis import (
    top_n_states,
    correlation_matrix,
    descriptive_stats,
    overall_kpis,
    state_kpis,
    generate_insight,
)
from src.visualization import (
    line_cases_over_time,
    line_recovery_and_deaths,
    line_positivity_rate,
    line_growth_rate,
    line_daily_cases_with_rolling,
    bar_top_states,
    heatmap_correlation,
    line_compare_states,
    line_predictions,
    line_forecast,
    pie_risk_distribution,
    scatter_cases_overview,
    scatter_tests_vs_positivity,
)
from src.model import (
    train_linear_regression,
    train_polynomial_regression,
    forecast_future,
    compare_models,
)
from src.utils import (
    format_number,
    get_risk_emoji,
    get_sorted_states,
    get_date_range,
    compute_peak,
    get_comparison_metrics,
    METRIC_LABELS,
)
from src.ui import inject_custom_css, render_page_header, kpi_card, render_insight

PAGES = [
    "Overview",
    "State Analysis",
    "State Comparison",
    "ML Predictions",
    "Statistics",
]


@st.cache_data(show_spinner="Loading and preprocessing data…")
def load_dashboard_data(filepath: str) -> pd.DataFrame:
    """Cache the pipeline so sidebar interactions stay responsive."""
    return run_pipeline(filepath)


def main() -> None:
    st.set_page_config(
        page_title="COVID-19 Analytics Dashboard",
        page_icon="🦠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    render_page_header(
        "🦠 COVID-19 Analytics Dashboard",
        "Explore state-wise trends, risk indicators, and simple ML forecasts.",
    )

    if not DATA_PATH.exists():
        st.error(f"Data file not found at `{DATA_PATH}`.")
        st.info(
            "Add `data/DATA.csv` with columns such as "
            "`Date, State, Confirmed, Deceased, Recovered, State_Name`."
        )
        st.stop()

    try:
        with st.spinner("Processing dataset…"):
            df = load_dashboard_data(str(DATA_PATH))
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Could not load data: {exc}")
        st.stop()

    profile = get_data_profile(df)
    states = get_sorted_states(df)
    min_date, max_date = get_date_range(df)

    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 🎛️ Controls")
        selected_state = st.selectbox("State", states, index=0)

        date_range = st.date_input(
            "Date range",
            value=(min_date.date(), max_date.date()),
            min_value=min_date.date(),
            max_value=max_date.date(),
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
        else:
            start_date, end_date = min_date.date(), max_date.date()

        st.divider()
        page = st.radio("Navigate", PAGES, label_visibility="collapsed")

        st.divider()
        st.caption(
            f"**Dataset:** {profile.title()} schema  \n"
            f"**Rows:** {len(df):,}  \n"
            f"**States:** {df['state'].nunique()}"
        )

    mask = (df["date"] >= pd.Timestamp(start_date)) & (
        df["date"] <= pd.Timestamp(end_date)
    )
    df_filtered = df.loc[mask].copy()

    if df_filtered.empty:
        st.warning("No records in the selected date range. Widen the filter.")
        st.stop()

    # ── Overview ──────────────────────────────────────────────────────────────
    if page == "Overview":
        st.subheader("National overview")
        kpis = overall_kpis(df_filtered)
        top_df = top_n_states(df_filtered, TOP_N_STATES)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi_card("Total Cases", format_number(kpis["total_cases"]), "Cumulative", "#ef4444")
        with c2:
            kpi_card(
                "Recovered",
                format_number(kpis.get("total_recovered", 0)),
                "Latest per state",
                "#22c55e",
            )
        with c3:
            kpi_card(
                "Deceased",
                format_number(kpis.get("total_deceased", 0)),
                "Latest per state",
                "#6b7280",
            )
        with c4:
            kpi_card(
                "Avg Daily Cases",
                str(kpis["avg_daily_cases"]),
                f"{kpis['states_tracked']} states",
                "#3b82f6",
            )

        st.divider()
        left, right = st.columns([3, 2])
        with left:
            st.plotly_chart(bar_top_states(top_df), use_container_width=True)
        with right:
            st.plotly_chart(pie_risk_distribution(df_filtered), use_container_width=True)

        if profile == "testing":
            st.plotly_chart(
                scatter_tests_vs_positivity(df_filtered),
                use_container_width=True,
            )
        else:
            st.plotly_chart(
                scatter_cases_overview(df_filtered),
                use_container_width=True,
            )

        corr = correlation_matrix(df_filtered)
        if not corr.empty:
            st.subheader("Correlation heatmap")
            st.plotly_chart(heatmap_correlation(corr), use_container_width=True)

    # ── State analysis ────────────────────────────────────────────────────────
    elif page == "State Analysis":
        st.subheader(f"State analysis — {selected_state}")
        kpis = state_kpis(df_filtered, selected_state)
        if not kpis:
            st.warning("No data for this state in the selected range.")
            st.stop()

        risk = kpis.get("risk_level", "Unknown")
        cols = st.columns(5)
        metrics = [
            ("Total Cases", format_number(kpis["total_cases"]), "#ef4444"),
            ("Avg Daily Cases", str(kpis["avg_daily_cases"]), "#3b82f6"),
            ("Growth Rate", f"{kpis['growth_rate']}%", "#f59e0b"),
            (
                "Recovered",
                format_number(kpis.get("total_recovered", 0)),
                "#22c55e",
            ),
            ("Risk", f"{get_risk_emoji(risk)} {risk}", "#eab308"),
        ]
        for col, (title, val, color) in zip(cols, metrics):
            with col:
                kpi_card(title, val, border_color=color)

        render_insight(generate_insight(selected_state, kpis))

        peak = compute_peak(df_filtered, selected_state)
        if peak["date"]:
            st.info(
                f"Peak daily new cases: **{format_number(peak['value'])}** on **{peak['date']}**"
            )

        st.divider()
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(
                line_cases_over_time(df_filtered, selected_state),
                use_container_width=True,
            )
        with c2:
            if profile == "testing":
                st.plotly_chart(
                    line_positivity_rate(df_filtered, selected_state),
                    use_container_width=True,
                )
            else:
                st.plotly_chart(
                    line_growth_rate(df_filtered, selected_state),
                    use_container_width=True,
                )

        st.plotly_chart(
            line_daily_cases_with_rolling(df_filtered, selected_state),
            use_container_width=True,
        )

        if "recovered" in df_filtered.columns:
            st.plotly_chart(
                line_recovery_and_deaths(df_filtered, selected_state),
                use_container_width=True,
            )

    # ── Comparison ────────────────────────────────────────────────────────────
    elif page == "State Comparison":
        st.subheader("Compare two states")
        c1, c2 = st.columns(2)
        with c1:
            state1 = st.selectbox("State A", states, index=0)
        with c2:
            others = [s for s in states if s != state1]
            state2 = st.selectbox("State B", others, index=0)

        metrics = get_comparison_metrics(df_filtered)
        metric = st.selectbox(
            "Metric",
            metrics,
            format_func=lambda m: METRIC_LABELS.get(m, m),
        )

        st.plotly_chart(
            line_compare_states(df_filtered, state1, state2, metric),
            use_container_width=True,
        )

        st.divider()
        st.markdown("#### Side-by-side KPIs")
        k1, k2 = st.columns(2)
        for col, state in ((k1, state1), (k2, state2)):
            with col:
                k = state_kpis(df_filtered, state)
                if k:
                    st.markdown(f"**{state}**")
                    st.markdown(f"- Cases: {format_number(k['total_cases'])}")
                    st.markdown(f"- Avg daily: {k['avg_daily_cases']}")
                    st.markdown(f"- Growth: {k['growth_rate']}%")
                    st.markdown(
                        f"- Risk: {get_risk_emoji(k['risk_level'])} {k['risk_level']}"
                    )

    # ── ML ──────────────────────────────────────────────────────────────────────
    elif page == "ML Predictions":
        st.subheader(f"ML case forecast — {selected_state}")
        st.caption(
            "Regression on day index with a chronological train/test split. "
            "Forecasts are illustrative and not intended for clinical or policy use."
        )

        model_choice = st.radio(
            "Model",
            [
                "Linear Regression",
                "Polynomial Regression (degree 2)",
                "Polynomial Regression (degree 3)",
            ],
            horizontal=True,
        )
        forecast_days = st.slider(
            "Forecast days",
            min_value=7,
            max_value=ML_MAX_FORECAST_DAYS,
            value=14,
        )

        try:
            with st.spinner("Training model…"):
                if model_choice.startswith("Linear"):
                    result = train_linear_regression(df, selected_state)
                elif "degree 2" in model_choice:
                    result = train_polynomial_regression(df, selected_state, degree=2)
                else:
                    result = train_polynomial_regression(df, selected_state, degree=3)

            m1, m2, m3 = st.columns(3)
            with m1:
                kpi_card("R² Score", str(result["r2"]), "Higher is better", "#22c55e")
            with m2:
                kpi_card("MAE", format_number(result["mae"]), "Lower is better", "#f59e0b")
            with m3:
                kpi_card(
                    "Split",
                    f"{result['train_size']} / {result['test_size']}",
                    "Train / test rows",
                    "#3b82f6",
                )

            st.plotly_chart(
                line_predictions(
                    result["df_actual"], result["df_pred"], selected_state
                ),
                use_container_width=True,
            )

            future_df = forecast_future(
                result, df, selected_state, days_ahead=forecast_days
            )
            st.plotly_chart(
                line_forecast(
                    result["df_actual"],
                    future_df,
                    selected_state,
                    forecast_days,
                ),
                use_container_width=True,
            )

            st.subheader("Model comparison")
            with st.spinner("Evaluating models…"):
                st.dataframe(
                    compare_models(df, selected_state),
                    use_container_width=True,
                    hide_index=True,
                )

        except ValueError as exc:
            st.error(str(exc))

    # ── Statistics ──────────────────────────────────────────────────────────────
    elif page == "Statistics":
        st.subheader(f"Statistics — {selected_state}")
        stats = descriptive_stats(df_filtered, selected_state)
        if not stats:
            st.warning("No statistics available for this selection.")
            st.stop()

        for metric, values in stats.items():
            label = metric.replace("_", " ").title()
            st.markdown(f"**{label}**")
            cols = st.columns(len(values))
            for col, (name, val) in zip(cols, values.items()):
                col.metric(name.replace("_", " ").title(), f"{val:,.4f}")
            st.divider()

        st.subheader("Data preview")
        preview = df_filtered[df_filtered["state"] == selected_state].copy()
        preview["date"] = preview["date"].dt.strftime("%Y-%m-%d")
        show_cols = [
            c
            for c in [
                "date",
                "state",
                "positive",
                "recovered",
                "deceased",
                "daily_cases",
                "growth_rate",
                "rolling_avg_cases",
                "risk_level",
            ]
            if c in preview.columns
        ]
        st.dataframe(
            preview[show_cols].tail(100),
            use_container_width=True,
            hide_index=True,
        )

    st.markdown(
        '<p class="footer-note">COVID-19 Data Analytics · Built with Python & Streamlit</p>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
