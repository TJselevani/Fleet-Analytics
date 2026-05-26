# 🚌 Fleet Analytics System

Scalable, production-ready analytics for fleet transaction data.

---

## Project Structure

```
fleet_analytics/
├── core/
│   ├── analytics.py          # Main FleetAnalytics class + schema normalizer
│   ├── charts.py             # All Plotly chart functions
│   ├── duckdb_analytics.py   # DuckDB SQL engine
│   ├── polars_analytics.py   # Polars high-performance engine
│   └── report_generator.py  # Auto report generator (MD + HTML)
├── dashboard/
│   └── streamlit_app.py      # Streamlit interactive dashboard
├── notebooks/
│   └── fleet_analytics.ipynb # Full Jupyter notebook
├── exports/                  # JSON + Parquet exports (auto-created)
├── reports/                  # Generated reports (auto-created)
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Use in Python / Jupyter
```python
from core.analytics import FleetAnalytics
from core.charts import chart_daily_revenue, build_full_dashboard

fa = FleetAnalytics("your_transactions.csv")

# KPIs
print(fa.kpis())

# Charts
chart_daily_revenue(fa).show()
chart_top_vehicles(fa, n=20).show()

# Full HTML dashboard
build_full_dashboard(fa, "fleet_dashboard.html")

# Export all analytics to JSON
fa.export_all("exports/")
```

### 3. Run Streamlit dashboard
```bash
streamlit run dashboard/streamlit_app.py
```

### 4. Use DuckDB SQL
```python
from core.duckdb_analytics import DuckDBAnalytics
db = DuckDBAnalytics(fa.df)

# Pre-built queries
db.top_vehicles(10)
db.anomaly_detection()
db.duplicate_transactions()

# Custom SQL
db.sql("SELECT fleet_number, SUM(amount) FROM txns GROUP BY 1 ORDER BY 2 DESC")
```

### 5. Use Polars (faster for 500k+ rows)
```python
from core.polars_analytics import PolarsFleetAnalytics
pfa = PolarsFleetAnalytics("transactions.csv")
pfa.kpis()
pfa.top_vehicles(20)
pfa.detect_anomalies()
```

---

## Column Name Auto-Detection

The system automatically normalises **any** column naming convention.
No manual renaming needed.

| Standard internal name | Recognised variants |
|---|---|
| `created_at` | `Created At`, `Transaction Date`, `Timestamp`, `datetime`, `date_created`, … |
| `amount` | `Amount (KES)`, `Amount`, `Revenue`, `Fare`, `Value`, … |
| `fleet_number` | `Fleet Number`, `Vehicle ID`, `Vehicle`, `Registration`, `Plate`, … |
| `transaction_type` | `Transaction Type`, `Type`, `TxnType`, … |
| `payment_status` | `Payment Status`, `Status`, `TxnStatus`, … |

To add new aliases, edit `COLUMN_ALIASES` in `core/analytics.py`.

---

## Features

| Feature | Module |
|---|---|
| Schema auto-normalisation | `core/analytics.py` |
| KPI generation | `FleetAnalytics.kpis()` |
| Daily / hourly / monthly aggregation | `FleetAnalytics.*_summary()` |
| Peak hour detection | `FleetAnalytics.peak_hours()` |
| Anomaly detection (Z-score) | `FleetAnalytics.detect_anomalies()` |
| Fraud signals | `FleetAnalytics.detect_fraud_signals()` |
| Revenue forecasting | `FleetAnalytics.forecast_revenue()` |
| Vehicle clustering (K-Means) | `FleetAnalytics.cluster_vehicles()` |
| JSON export architecture | `FleetAnalytics.export_all()` |
| All Plotly charts | `core/charts.py` |
| DuckDB SQL analytics | `core/duckdb_analytics.py` |
| Polars high-performance | `core/polars_analytics.py` |
| Automatic report generation | `core/report_generator.py` |
| Streamlit dashboard | `dashboard/streamlit_app.py` |
| Jupyter notebook | `notebooks/fleet_analytics.ipynb` |
