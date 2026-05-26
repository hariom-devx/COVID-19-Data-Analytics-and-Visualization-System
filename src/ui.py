"""
Streamlit UI helpers — shared CSS and reusable components.
"""

import streamlit as st


def inject_custom_css() -> None:
    """Apply a consistent dark dashboard theme."""
    st.markdown(
        """
        <style>
            .stApp { background: linear-gradient(180deg, #0b0f17 0%, #111827 100%); }
            [data-testid="stSidebar"] {
                background-color: #0f172a;
                border-right: 1px solid #1f2937;
            }
            .block-container { padding-top: 1.5rem; max-width: 1200px; }
            .hero-title {
                font-size: 2rem;
                font-weight: 700;
                color: #f9fafb;
                margin-bottom: 0.25rem;
            }
            .hero-subtitle {
                color: #9ca3af;
                font-size: 1rem;
                margin-bottom: 1rem;
            }
            .kpi-card {
                background: #1f2937;
                border-radius: 12px;
                padding: 18px 20px;
                border: 1px solid #374151;
                border-left: 4px solid #3b82f6;
                min-height: 96px;
            }
            .kpi-title {
                font-size: 0.78rem;
                color: #9ca3af;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                margin-bottom: 6px;
            }
            .kpi-value {
                font-size: 1.65rem;
                font-weight: 700;
                color: #f9fafb;
                line-height: 1.2;
            }
            .kpi-sub { font-size: 0.75rem; color: #6b7280; margin-top: 6px; }
            .insight-box {
                background: #1e293b;
                border: 1px solid #334155;
                border-radius: 10px;
                padding: 16px 18px;
                color: #e2e8f0;
                margin: 12px 0 20px 0;
            }
            .footer-note {
                color: #6b7280;
                font-size: 0.8rem;
                text-align: center;
                padding: 24px 0 8px 0;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Top-of-page title block."""
    st.markdown(f'<p class="hero-title">{title}</p>', unsafe_allow_html=True)
    st.markdown(f'<p class="hero-subtitle">{subtitle}</p>', unsafe_allow_html=True)


def kpi_card(
    title: str,
    value: str,
    sub: str = "",
    border_color: str = "#3b82f6",
) -> None:
    """HTML KPI card (use inside st.columns)."""
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color:{border_color}">
            <div class="kpi-title">{title}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_insight(markdown_text: str) -> None:
    """Styled insight callout."""
    st.markdown(
        f'<div class="insight-box">{markdown_text}</div>',
        unsafe_allow_html=True,
    )
