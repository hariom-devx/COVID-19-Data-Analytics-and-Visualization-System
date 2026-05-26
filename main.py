"""
COVID-19 Data Analytics — command-line runner.

Usage:
    python main.py
"""

from __future__ import annotations

import os
import sys

# Allow imports when running from project root.
sys.path.insert(0, os.path.dirname(__file__))

from src.config import DATA_PATH
from src.preprocessing import run_pipeline, get_data_profile
from src.analysis import (
    top_n_states,
    overall_kpis,
    state_kpis,
    descriptive_stats,
    generate_insight,
)
from src.model import compare_models
from src.utils import format_number, get_sorted_states

DIVIDER = "─" * 62


def print_section(title: str) -> None:
    print(f"\n{DIVIDER}\n  {title}\n{DIVIDER}")


def main() -> None:
    print("\nCOVID-19 Analytics Pipeline")
    print("=" * 62)

    if not DATA_PATH.exists():
        print(f"\n[ERROR] Data file not found: {DATA_PATH}")
        print("Place your CSV at data/DATA.csv and run again.")
        sys.exit(1)

    print_section("1. Data Loading & Preprocessing")
    try:
        df = run_pipeline(DATA_PATH)
    except (FileNotFoundError, ValueError) as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)

    profile = get_data_profile(df)
    print(f"  Rows loaded     : {len(df):,}")
    print(f"  States found    : {df['state'].nunique()}")
    print(f"  Date range      : {df['date'].min().date()} → {df['date'].max().date()}")
    print(f"  Data profile    : {profile} (cases or testing schema)")

    print_section("2. Overall KPIs")
    kpis = overall_kpis(df)
    print(f"  Total Cases       : {format_number(kpis['total_cases'])}")
    print(f"  Total Recovered   : {format_number(kpis.get('total_recovered', 0))}")
    print(f"  Total Deceased    : {format_number(kpis.get('total_deceased', 0))}")
    print(f"  Avg Daily Cases   : {kpis['avg_daily_cases']}")

    print_section("3. Top 10 States by Cases")
    for _, row in top_n_states(df, 10).iterrows():
        print(f"  {row['state']:<36} {format_number(row['total_cases']):>10}")

    sample_state = get_sorted_states(df)[0]
    print_section(f"4. State Analysis — {sample_state}")
    sk = state_kpis(df, sample_state)
    for key, value in sk.items():
        if key != "data_profile":
            print(f"  {key.replace('_', ' ').title():<22}: {value}")
    print(f"\n  Insight: {generate_insight(sample_state, sk)}")

    print_section(f"5. Descriptive Statistics — {sample_state}")
    stats = descriptive_stats(df, sample_state)
    for metric, values in stats.items():
        summary = "  |  ".join(f"{k}: {v}" for k, v in values.items())
        print(f"  [{metric}]  {summary}")

    print_section(f"6. ML Model Comparison — {sample_state}")
    try:
        print(compare_models(df, sample_state).to_string(index=False))
    except Exception as exc:
        print(f"  [WARNING] Model comparison skipped: {exc}")

    print(f"\n{'=' * 62}")
    print("Pipeline complete. Launch the dashboard with: streamlit run app.py")
    print("=" * 62)


if __name__ == "__main__":
    main()
