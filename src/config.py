"""
Project configuration — paths and shared constants.
Keeps magic numbers in one place for easier maintenance.
"""

from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "DATA.csv"
ASSETS_DIR = PROJECT_ROOT / "assets"

# ── Risk thresholds (case growth rate, %) ──────────────────────────────────────
# Used when the dataset has confirmed cases but no lab testing columns.
RISK_GROWTH_LOW = 2.0
RISK_GROWTH_HIGH = 8.0

# ── Risk thresholds (positivity rate, 0–1) ───────────────────────────────────────
# Used when Total Samples / Positive / Negative columns are present.
RISK_POSITIVITY_LOW = 0.05
RISK_POSITIVITY_HIGH = 0.10

# ── Machine learning ───────────────────────────────────────────────────────────
ML_MIN_ROWS = 10
ML_TEST_SIZE = 0.2
ML_DEFAULT_FORECAST_DAYS = 14
ML_MAX_FORECAST_DAYS = 30

# ── Dashboard ──────────────────────────────────────────────────────────────────
TOP_N_STATES = 10
ROLLING_WINDOW_DAYS = 7
