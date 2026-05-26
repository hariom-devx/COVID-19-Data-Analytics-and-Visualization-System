# COVID-19 Data Analytics & Visualization

Python application for analyzing state-wise COVID-19 case data: cleaning CSV inputs, computing trends and risk indicators, visualizing results with Plotly, and running simple regression forecasts through a Streamlit dashboard or command-line interface.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red)
![License](https://img.shields.io/badge/License-MIT-green)

## About

The system loads daily COVID-19 records (confirmed, recovered, and deceased cases by state or region), runs a preprocessing pipeline, and exposes:

- An interactive **Streamlit dashboard** with filters, KPI cards, and charts
- A **CLI** (`main.py`) for batch analysis without the UI
- **Regression models** (linear and polynomial) for short-term case trend projection

The included sample dataset covers **Indian states and union territories** (2020). The pipeline also accepts an alternate CSV schema with lab testing columns (`Total Samples`, `Negative`, `Positive`).

## Features

- CSV ingestion with flexible column mapping
- Data cleaning, deduplication, and feature engineering
- Metrics: daily cases, growth rate, 7-day rolling average, recovery and fatality rates
- Risk classification (Low / Medium / High)
- National and state-level KPIs and descriptive statistics
- Plotly charts: trends, comparisons, correlation heatmap, risk distribution
- ML: chronological train/test split, R² and MAE, multi-day forecast
- Modular `src/` package layout

## Tech stack

| Library | Role |
|---------|------|
| Python | Application runtime |
| Pandas / NumPy | Data processing |
| Streamlit | Web UI |
| Plotly | Interactive charts |
| Scikit-learn | Regression models |

## Repository layout

```
.
├── app.py                  # Streamlit dashboard
├── main.py                 # CLI entry point
├── requirements.txt
├── LICENSE
├── README.md
├── .gitignore
├── assets/                 # Screenshots (optional)
├── data/
│   └── DATA.csv            # Sample dataset
└── src/
    ├── config.py
    ├── preprocessing.py
    ├── analysis.py
    ├── visualization.py
    ├── model.py
    ├── utils.py
    └── ui.py
```

## Dataset

### Case data (bundled sample)

| Column | Description |
|--------|-------------|
| `Date` | Report date (`DD-Mon-YY`) |
| `State` | State/UT code |
| `Confirmed` | Cumulative confirmed cases |
| `Deceased` | Cumulative deaths |
| `Recovered` | Cumulative recoveries |
| `State_Name` | Full region name (used in charts) |

`Confirmed` is mapped internally to cumulative cases; daily new cases and growth metrics are derived automatically.

### Testing data (optional)

| Column | Description |
|--------|-------------|
| `Date`, `State` | As above |
| `Total Samples`, `Negative`, `Positive` | Lab testing counts |

Place your file at `data/DATA.csv` (or update the path in `src/config.py`).

## Setup

**Requirements:** Python 3.10 or newer

```bash
git clone <repository-url>
cd covid-19-analytics

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

**Dashboard**

```bash
streamlit run app.py
```

Then open the local URL from the terminal (default: `http://localhost:8501`).

**CLI**

```bash
python main.py
```

## Dashboard sections

| Section | Description |
|---------|-------------|
| Overview | National KPIs, top states, risk distribution, correlation heatmap |
| State Analysis | Per-state metrics, trends, recovery/death charts |
| State Comparison | Side-by-side comparison of two regions |
| ML Predictions | Model training, evaluation, and forecast |
| Statistics | Descriptive stats and data preview |

## Architecture

```mermaid
flowchart LR
    CSV[data/DATA.csv] --> PRE[preprocessing]
    PRE --> AN[analysis]
    PRE --> VIS[visualization]
    PRE --> ML[model]
    AN --> APP[app.py]
    VIS --> APP
    ML --> APP
    AN --> CLI[main.py]
```

## Screenshots

Optional preview images can be added under `assets/`:

| File | View |
|------|------|
| `assets/dashboard-overview.png` | Overview page |
| `assets/dashboard-state.png` | State analysis |
| `assets/dashboard-ml.png` | ML predictions |
| `assets/dashboard-compare.png` | State comparison |

## Roadmap

- [ ] Export charts and filtered tables
- [ ] District-level data support
- [ ] Date-range quick filters
- [ ] Choropleth map view
- [ ] Unit tests for preprocessing
- [ ] Streamlit Community Cloud deployment

## License

This project is released under the [MIT License](LICENSE).

## Contributing

Issues and pull requests are welcome. For large changes, open an issue first to discuss the proposed update.
