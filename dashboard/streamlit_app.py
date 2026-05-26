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
import plotly.express as px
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


def _vehicle_options(df: pd.DataFrame) -> list[str]:
    if "fleet_number" not in df.columns:
        return []
    return sorted(df["fleet_number"].astype(str).dropna().unique().tolist())


def _format_month_options(df: pd.DataFrame) -> dict[str, pd.Period]:
    periods = pd.to_datetime(df["created_at"]).dt.to_period("M").dropna().sort_values().unique()
    return {period.strftime("%B %Y"): period for period in periods}


def _daily_vehicle_transactions(df: pd.DataFrame, selected_vehicles: list[str], selected_date) -> pd.DataFrame:
    day = pd.to_datetime(selected_date).date()
    vdf = df[df["fleet_number"].astype(str).isin(selected_vehicles)].copy()
    vdf = vdf[vdf["created_at"].dt.date == day].sort_values("created_at")
    return vdf


def _hourly_vehicle_totals(day_df: pd.DataFrame, selected_vehicles: list[str]) -> pd.DataFrame:
    hours = range(24)
    index = pd.MultiIndex.from_product([selected_vehicles, hours], names=["fleet_number", "hour"])
    if day_df.empty:
        hourly = pd.DataFrame(index=index).reset_index()
        hourly["total_amount"] = 0
        hourly["transaction_count"] = 0
        return hourly

    hourly = (
        day_df.assign(fleet_number=day_df["fleet_number"].astype(str))
        .groupby(["fleet_number", "hour"], observed=True)
        .agg(total_amount=("amount", "sum"), transaction_count=("amount", "count"))
        .reindex(index, fill_value=0)
        .reset_index()
    )
    return hourly


def _vehicle_daily_month_totals(
    df: pd.DataFrame, selected_vehicles: list[str], selected_period: pd.Period
) -> pd.DataFrame:
    vdf = df[df["fleet_number"].astype(str).isin(selected_vehicles)].copy()
    vdf = vdf[pd.to_datetime(vdf["created_at"]).dt.to_period("M") == selected_period]
    if vdf.empty:
        return pd.DataFrame(columns=["fleet_number", "date", "total_amount", "transaction_count"])

    return (
        vdf.assign(fleet_number=vdf["fleet_number"].astype(str))
        .groupby(["fleet_number", "date"], observed=True)
        .agg(total_amount=("amount", "sum"), transaction_count=("amount", "count"))
        .reset_index()
        .sort_values("date")
    )


def _vehicle_monthly_year_totals(df: pd.DataFrame, selected_vehicles: list[str], selected_year: int) -> pd.DataFrame:
    vdf = df[df["fleet_number"].astype(str).isin(selected_vehicles)].copy()
    vdf = vdf[vdf["year"] == selected_year]
    months = range(1, 13)
    index = pd.MultiIndex.from_product([selected_vehicles, months], names=["fleet_number", "month"])
    if vdf.empty:
        monthly = pd.DataFrame(index=index).reset_index()
        monthly["total_amount"] = 0
        monthly["transaction_count"] = 0
    else:
        monthly = (
            vdf.assign(fleet_number=vdf["fleet_number"].astype(str))
            .groupby(["fleet_number", "month"], observed=True)
            .agg(total_amount=("amount", "sum"), transaction_count=("amount", "count"))
            .reindex(index, fill_value=0)
            .reset_index()
        )
    monthly["month_name"] = pd.to_datetime(monthly["month"], format="%m").dt.strftime("%b")
    return monthly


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
        "🚐 Vehicle Analysis",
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

        fig = px.scatter(
            vdata.sort_values("created_at"),
            x="created_at",
            y="amount",
            title=f"Transaction Timeline — {selected}",
            labels={"created_at": "Time", "amount": "Amount (KES)"},
            opacity=0.6,
        )
        st.plotly_chart(fig, width="stretch")

# Tab 3 — Vehicle Analysis
with tabs[2]:
    vehicles = _vehicle_options(fa.df)
    if not vehicles:
        st.warning("No fleet_number column was found, so vehicle-level analysis is unavailable.")
    else:
        control_cols = st.columns([1, 2, 1])
        with control_cols[0]:
            vehicle_limit = st.radio("Vehicle selection limit", [5, 10], horizontal=True)
        with control_cols[1]:
            default_vehicles = vehicles[: min(3, len(vehicles), vehicle_limit)]
            selected_vehicles = st.multiselect(
                "Select vehicles",
                vehicles,
                default=default_vehicles,
                max_selections=vehicle_limit,
            )
        with control_cols[2]:
            day_mode = st.radio(
                "Day view",
                ["Transactions", "Hourly totals"],
                index=0,
                horizontal=True,
            )

        if not selected_vehicles:
            st.info("Select at least one vehicle to view its daily, monthly, and yearly trends.")
        else:
            available_dates = sorted(fa.df["date"].dropna().unique().tolist())
            selected_date = st.selectbox(
                "Select day",
                available_dates,
                index=len(available_dates) - 1 if available_dates else 0,
                format_func=lambda d: pd.to_datetime(d).strftime("%Y-%m-%d"),
            )

            day_df = _daily_vehicle_transactions(fa.df, selected_vehicles, selected_date)
            if day_mode == "Transactions":
                hover_cols = [
                    c
                    for c in [
                        "transaction_type",
                        "payment_status",
                        "hour",
                    ]
                    if c in day_df.columns
                ]
                fig_day = px.scatter(
                    day_df,
                    x="created_at",
                    y="amount",
                    color="fleet_number",
                    hover_data=hover_cols,
                    labels={
                        "created_at": "Transaction Time",
                        "amount": "Amount (KES)",
                        "fleet_number": "Vehicle",
                    },
                    title=f"Selected Vehicle Transactions — {pd.to_datetime(selected_date).strftime('%Y-%m-%d')}",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig_day.update_traces(marker=dict(size=9, opacity=0.75))
                fig_day.update_layout(template="plotly_white", height=430)
                st.plotly_chart(fig_day, width="stretch")
                st.dataframe(
                    day_df[
                        [
                            c
                            for c in [
                                "fleet_number",
                                "created_at",
                                "amount",
                                "transaction_type",
                                "payment_status",
                            ]
                            if c in day_df.columns
                        ]
                    ],
                    width="stretch",
                )
            else:
                hourly = _hourly_vehicle_totals(day_df, selected_vehicles)
                fig_day = px.bar(
                    hourly,
                    x="hour",
                    y="total_amount",
                    color="fleet_number",
                    barmode="group",
                    labels={
                        "hour": "Hour of Day",
                        "total_amount": "Total Amount (KES)",
                        "fleet_number": "Vehicle",
                    },
                    title=f"Hourly Totals by Vehicle — {pd.to_datetime(selected_date).strftime('%Y-%m-%d')}",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig_day.update_xaxes(tickmode="array", tickvals=list(range(24)), range=[-0.5, 23.5])
                fig_day.update_layout(template="plotly_white", height=430)
                st.plotly_chart(fig_day, width="stretch")
                st.dataframe(hourly, width="stretch")

            month_options = _format_month_options(fa.df)
            if month_options:
                month_label = st.selectbox(
                    "Select month for daily trend",
                    list(month_options.keys()),
                    index=len(month_options) - 1,
                )
                month_daily = _vehicle_daily_month_totals(fa.df, selected_vehicles, month_options[month_label])
                fig_month = px.line(
                    month_daily,
                    x="date",
                    y="total_amount",
                    color="fleet_number",
                    markers=True,
                    labels={
                        "date": "Day",
                        "total_amount": "Daily Total (KES)",
                        "fleet_number": "Vehicle",
                    },
                    title=f"Daily Vehicle Trend — {month_label}",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig_month.update_layout(template="plotly_white", height=430)
                st.plotly_chart(fig_month, width="stretch")

            years = sorted(fa.df["year"].dropna().astype(int).unique().tolist())
            if years:
                selected_year = st.selectbox("Select year for month-by-month analysis", years, index=len(years) - 1)
                yearly_monthly = _vehicle_monthly_year_totals(fa.df, selected_vehicles, selected_year)
                fig_year = px.bar(
                    yearly_monthly,
                    x="month_name",
                    y="total_amount",
                    color="fleet_number",
                    barmode="group",
                    labels={
                        "month_name": "Month",
                        "total_amount": "Monthly Total (KES)",
                        "fleet_number": "Vehicle",
                    },
                    title=f"Month-by-Month Vehicle Analysis — {selected_year}",
                    color_discrete_sequence=px.colors.qualitative.Bold,
                )
                fig_year.update_layout(template="plotly_white", height=430)
                st.plotly_chart(fig_year, width="stretch")
                st.dataframe(yearly_monthly, width="stretch")

# Tab 4 — Anomalies & Fraud
with tabs[3]:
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

# Tab 5 — Forecast
with tabs[4]:
    st.plotly_chart(
        chart_forecast(fa, forecast_days),
        width="stretch",
    )
    forecast_df = fa.forecast_revenue(forecast_days)
    st.dataframe(forecast_df, width="stretch")

# Tab 6 — Raw Data
with tabs[5]:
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
