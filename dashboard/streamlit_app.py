"""
Fleet Analytics — Streamlit Dashboard
=======================================
Run with: streamlit run dashboard/streamlit_app.py

Features:
- File upload with auto schema detection
- KPI cards
- Interactive Plotly charts
- Vehicle drill-down
- Anomaly detection viewer
- Revenue forecast
- Export buttons
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
from pathlib import Path

import pandas as pd
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Fleet Analytics",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ──────────────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
  [data-testid="stMetricValue"] { font-size: 24px !important; font-weight: 700; }
  .stTabs [data-baseweb="tab-list"] { gap: 8px; }
  .stTabs [data-baseweb="tab"] { padding: 8px 20px; border-radius: 6px; }
  div[data-testid="stSidebarContent"] { background: #1a1a2e; }
  div[data-testid="stSidebarContent"] * { color: white !important; }
  .block-container { padding-top: 1rem; }
</style>
""",
    unsafe_allow_html=True,
)

# ── Imports ───────────────────────────────────────────────────────────────────
from core.analytics import FleetAnalytics
from core.charts import (
    chart_anomalies,
    chart_daily_revenue,
    chart_day_of_week,
    chart_forecast,
    chart_fraud_signals,
    chart_heatmap,
    chart_hourly_revenue,
    chart_top_vehicles,
    chart_vehicle_clusters,
    chart_vehicle_daily_trends,
)
from core.report_generator import generate_report

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🚌 Fleet Analytics")
    st.markdown("---")

    uploaded = st.file_uploader(
        "Upload CSV or Parquet",
        type=["csv", "parquet"],
        help="Supports any column naming convention",
    )

    st.markdown("---")
    st.markdown("### ⚙️ Settings")
    txn_filter = st.text_input("Transaction Type Filter", value="CREDIT")
    top_n = st.slider("Top N Vehicles", 5, 50, 20)
    z_threshold = st.slider("Anomaly Z-Score Threshold", 1.5, 5.0, 3.0)
    forecast_days = st.slider("Forecast Days", 3, 30, 7)
    n_clusters = st.slider("Vehicle Clusters", 2, 8, 4)

    st.markdown("---")
    st.markdown("### 📤 Export")
    export_btn = st.button("Export All JSON")
    report_btn = st.button("Generate HTML Report")


# ── Load data ─────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading data…")
def load_fa(file_bytes, filename, txn_filter):
    tmp = Path(f"/tmp/{filename}")
    tmp.write_bytes(file_bytes)
    return FleetAnalytics(tmp, transaction_type_filter=txn_filter)


if uploaded is None:
    st.markdown("""
    ## 👋 Welcome to Fleet Analytics

    Upload a **CSV or Parquet** file in the sidebar to get started.

    ### Features
    - 📊 KPI dashboard
    - 📈 Revenue trends (daily / hourly / monthly)
    - 🚌 Vehicle performance & clustering
    - 🔍 Anomaly detection
    - 🚨 Fraud signal analysis
    - 🔮 Revenue forecasting
    - 📤 JSON export & HTML reports

    ### Supported Column Names
    The system auto-detects and normalises columns from any naming convention:
    | Standard | Also recognised |
    | --- | --- |
    | `created_at` | `Created At`, `Transaction Date`, `Timestamp`, … |
    | `amount` | `Amount (KES)`, `Revenue`, `Fare`, … |
    | `fleet_number` | `Fleet Number`, `Vehicle ID`, `Registration`, … |
    """)
    st.stop()

fa = load_fa(uploaded.getvalue(), uploaded.name, txn_filter)
kpis = fa.kpis()

# ── Exports ───────────────────────────────────────────────────────────────────
if export_btn:
    with st.spinner("Exporting…"):
        paths = fa.export_all("/tmp/fleet_exports")
        st.success(f"✅ Exported {len(paths)} files to /tmp/fleet_exports/")

if report_btn:
    with st.spinner("Generating report…"):
        path = generate_report(fa, "/tmp/fleet_report.html", fmt="html")
        with open(path, "r") as f:
            st.download_button(
                "⬇️ Download HTML Report",
                data=f.read(),
                file_name="fleet_report.html",
                mime="text/html",
            )

# ── Main dashboard ────────────────────────────────────────────────────────────
st.markdown(f"## 🚌 Fleet Analytics — `{uploaded.name}`")
st.caption(f"Period: {kpis['date_range_start']} → {kpis['date_range_end']}")

# KPI row
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("💰 Total Revenue", f"KES {kpis['total_revenue']:,.0f}")
c2.metric("📊 Transactions", f"{kpis['total_transactions']:,}")
c3.metric("🚌 Vehicles", str(kpis.get("unique_vehicles", "N/A")))
c4.metric("📈 Avg Transaction", f"KES {kpis['avg_transaction']:,.0f}")
c5.metric("⏰ Peak Hour", f"{kpis['peak_hour']:02d}:00")
c6.metric("✅ Success Rate", f"{kpis.get('success_rate_pct','N/A')}%")

st.markdown("---")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs(
    [
        "📅 Revenue Overview",
        "🚌 Vehicles",
        "🔍 Anomalies & Fraud",
        "🔮 Forecast",
        "📋 Raw Data",
    ]
)

# Tab 1 — Revenue Overview
with tabs[0]:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_daily_revenue(fa), width="stretch")
    with col2:
        st.plotly_chart(chart_hourly_revenue(fa), width="stretch")

    col3, col4 = st.columns(2)
    with col3:
        st.plotly_chart(chart_heatmap(fa), width="stretch")
    with col4:
        st.plotly_chart(chart_day_of_week(fa), width="stretch")

# Tab 2 — Vehicles
with tabs[1]:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_top_vehicles(fa, top_n), width="stretch")
    with col2:
        st.plotly_chart(chart_vehicle_daily_trends(fa, min(top_n, 10)), width="stretch")

    st.plotly_chart(chart_vehicle_clusters(fa, n_clusters), width="stretch")

    # Vehicle drill-down
    st.markdown("### 🔎 Vehicle Drill-Down")
    vehicles = fa.df["fleet_number"].unique().tolist() if "fleet_number" in fa.df.columns else []
    selected = st.selectbox("Select a vehicle", sorted([str(v) for v in vehicles]))
    if selected:
        vdata = fa.df[fa.df["fleet_number"].astype(str) == selected]
        st.write(f"**{selected}** — {len(vdata):,} transactions")
        import plotly.express as px

        fig = px.scatter(
            vdata.sort_values("created_at"),
            x="created_at",
            y="amount",
            title=f"Transaction Timeline — {selected}",
            labels={"created_at": "Time", "amount": "Amount (KES)"},
            opacity=0.6,
        )
        st.plotly_chart(fig, width="stretch")

# Tab 3 — Anomalies & Fraud
with tabs[2]:
    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(chart_anomalies(fa), width="stretch")
    with col2:
        st.plotly_chart(chart_fraud_signals(fa), width="stretch")

    st.markdown("### 🚨 Anomaly Table")
    anomalies = fa.detect_anomalies(z_threshold)
    st.dataframe(anomalies, width="stretch")

    st.markdown("### 🔐 Fraud Signals Table")
    fraud = fa.detect_fraud_signals()
    st.dataframe(fraud.head(500), width="stretch")

# Tab 4 — Forecast
with tabs[3]:
    st.plotly_chart(
        chart_forecast(fa, forecast_days),
        width="stretch",
    )
    forecast_df = fa.forecast_revenue(forecast_days)
    st.dataframe(forecast_df, width="stretch")

# Tab 5 — Raw Data
with tabs[4]:
    st.markdown(f"**{len(fa.df):,} rows** after filtering")
    display_cols = [
        c
        for c in fa.df.columns
        if c
        in [
            "fleet_number",
            "created_at",
            "amount",
            "transaction_type",
            "payment_status",
            "hour",
            "date_str",
            "day_name",
        ]
    ]
    sample = fa.df[display_cols].head(1000)
    st.dataframe(sample, width="stretch")

    csv_data = fa.df[display_cols].to_csv(index=False)
    st.download_button(
        "⬇️ Download Filtered CSV",
        data=csv_data,
        file_name="filtered_transactions.csv",
        mime="text/csv",
    )
