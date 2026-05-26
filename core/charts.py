"""
Fleet Analytics — Plotly Dashboard
====================================
All chart-building functions. Each returns a Plotly Figure.
Import FleetAnalytics first, then call these with your instance.
"""

from typing import Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ─── Colour palette ─────────────────────────
PALETTE = px.colors.qualitative.Bold
PRIMARY = "#1f77b4"
SUCCESS = "#2ca02c"
WARNING = "#ff7f0e"
DANGER = "#d62728"
LAYOUT = dict(
    template="plotly_white",
    font=dict(family="Inter, Arial, sans-serif", size=13),
    margin=dict(l=60, r=40, t=60, b=60),
)


# ─── Overview charts ────────────────────────


def chart_daily_revenue(fa) -> go.Figure:
    df = fa.daily_summary()
    df["date"] = pd.to_datetime(df["date_str"])
    df = df.sort_values("date")

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["total_amount"],
            name="Daily Revenue",
            marker_color=PRIMARY,
            opacity=0.75,
        )
    )
    # 7-day rolling avg line
    df["ma7"] = df["total_amount"].rolling(7, min_periods=1).mean()
    fig.add_trace(
        go.Scatter(
            x=df["date"],
            y=df["ma7"],
            name="7-Day Avg",
            mode="lines",
            line=dict(color=WARNING, width=2.5),
        )
    )
    fig.update_layout(
        **LAYOUT,
        title="Daily Revenue with 7-Day Moving Average",
        xaxis_title="Date",
        yaxis_title="Revenue (KES)",
        legend=dict(orientation="h", y=1.1),
    )
    return fig


def chart_hourly_revenue(fa) -> go.Figure:
    df = fa.hourly_summary()
    fig = px.bar(
        df,
        x="hour",
        y="total_amount",
        color="total_amount",
        color_continuous_scale="Blues",
        labels={"hour": "Hour of Day", "total_amount": "Revenue (KES)"},
        title="Revenue by Hour of Day",
    )
    fig.update_layout(**LAYOUT)
    return fig


def chart_heatmap(fa) -> go.Figure:
    pivot = fa.hourly_heatmap_pivot()
    fig = px.imshow(
        pivot,
        aspect="auto",
        color_continuous_scale="YlOrRd",
        labels=dict(x="Day of Week", y="Hour", color="Revenue (KES)"),
        title="Revenue Heatmap — Hour × Day",
    )
    fig.update_layout(**LAYOUT)
    return fig


def chart_day_of_week(fa) -> go.Figure:
    df = fa.day_of_week_summary()
    fig = px.bar(
        df,
        x="day_name",
        y="total_amount",
        color="total_amount",
        color_continuous_scale="Teal",
        labels={"day_name": "Day", "total_amount": "Revenue (KES)"},
        title="Revenue by Day of Week",
    )
    fig.update_layout(**LAYOUT)
    return fig


def chart_monthly_revenue(fa) -> go.Figure:
    df = fa.monthly_summary()
    df["period"] = df["month_name"].astype(str) + " " + df["year"].astype(str)
    fig = px.bar(
        df,
        x="period",
        y="total_amount",
        labels={"period": "Month", "total_amount": "Revenue (KES)"},
        title="Monthly Revenue",
        color_discrete_sequence=[PRIMARY],
    )
    fig.update_layout(**LAYOUT)
    return fig


# ─── Vehicle charts ──────────────────────────


def chart_top_vehicles(fa, n: int = 20) -> go.Figure:
    df = fa.top_vehicles(n)
    df = df.sort_values("total_amount")
    fig = px.bar(
        df,
        x="total_amount",
        y=df["fleet_number"].astype(str),
        orientation="h",
        color="total_amount",
        color_continuous_scale="Blues",
        labels={"total_amount": "Revenue (KES)", "fleet_number": "Vehicle"},
        title=f"Top {n} Vehicles by Revenue",
    )
    fig.update_layout(**LAYOUT, height=max(400, n * 28))
    return fig


def chart_vehicle_daily_trends(fa, top_n: int = 10) -> go.Figure:
    top = fa.top_vehicles(top_n)["fleet_number"].tolist()
    vd = fa.vehicle_daily()
    vd = vd[vd["fleet_number"].isin(top)]
    vd["date"] = pd.to_datetime(vd["date_str"])
    fig = px.line(
        vd,
        x="date",
        y="total_amount",
        color="fleet_number",
        labels={"date": "Date", "total_amount": "Revenue (KES)", "fleet_number": "Vehicle"},
        title=f"Daily Revenue Trends — Top {top_n} Vehicles",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(**LAYOUT)
    return fig


def chart_vehicle_clusters(fa, n_clusters: int = 4) -> go.Figure:
    df = fa.cluster_vehicles(n_clusters)
    if df.empty:
        return go.Figure()
    fig = px.scatter(
        df,
        x="transaction_count",
        y="total_amount",
        color="cluster_label",
        size="avg_amount",
        hover_data=["fleet_number", "active_days"],
        labels={
            "transaction_count": "Transaction Count",
            "total_amount": "Total Revenue (KES)",
            "cluster_label": "Cluster",
        },
        title="Vehicle Clustering — Revenue vs Transaction Volume",
        color_discrete_sequence=PALETTE,
    )
    fig.update_layout(**LAYOUT)
    return fig


# ─── Anomaly / Fraud charts ──────────────────


def chart_anomalies(fa) -> go.Figure:
    vd = fa.vehicle_daily().copy()
    mean = vd["total_amount"].mean()
    std = vd["total_amount"].std()
    vd["z_score"] = (vd["total_amount"] - mean) / std
    vd["anomaly_type"] = np.where(vd["z_score"].abs() > 3, "Anomaly", "Normal")
    fig = px.scatter(
        vd,
        x="date_str",
        y="total_amount",
        color="anomaly_type",
        color_discrete_map={"Normal": PRIMARY, "Anomaly": DANGER},
        hover_data=["fleet_number", "transaction_count", "z_score"],
        labels={"date_str": "Date", "total_amount": "Daily Revenue (KES)"},
        title="Vehicle Daily Revenue — Anomaly Detection",
    )
    # Add ±3σ lines
    upper = mean + 3 * std
    lower = max(mean - 3 * std, 0)
    fig.add_hline(y=upper, line_dash="dash", line_color=DANGER, annotation_text="+3σ threshold")
    fig.add_hline(y=lower, line_dash="dash", line_color=WARNING, annotation_text="-3σ threshold")
    fig.update_layout(**LAYOUT)
    return fig


def chart_fraud_signals(fa) -> go.Figure:
    fraud = fa.detect_fraud_signals()
    if fraud.empty:
        return go.Figure()
    counts = fraud["fraud_signal"].value_counts().reset_index()
    counts.columns = ["signal", "count"]
    fig = px.bar(
        counts,
        x="signal",
        y="count",
        color="signal",
        color_discrete_sequence=[DANGER, WARNING, "#9467bd"],
        labels={"signal": "Fraud Signal", "count": "Flagged Rows"},
        title="Fraud Signal Distribution",
    )
    fig.update_layout(**LAYOUT)
    return fig


# ─── Forecast chart ──────────────────────────


def chart_forecast(fa, days_ahead: int = 14) -> go.Figure:
    historical = fa.daily_summary().copy()
    historical["date"] = pd.to_datetime(historical["date_str"])
    forecast = fa.forecast_revenue(days_ahead)
    forecast["date"] = pd.to_datetime(forecast["date"])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=historical["date"],
            y=historical["total_amount"],
            name="Actual",
            mode="lines+markers",
            line=dict(color=PRIMARY, width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast["date"],
            y=forecast["forecasted_revenue"],
            name="Forecast",
            mode="lines+markers",
            line=dict(color=SUCCESS, width=2, dash="dot"),
            marker=dict(symbol="diamond"),
        )
    )
    # Shaded forecast region
    fig.add_vrect(
        x0=forecast["date"].min(),
        x1=forecast["date"].max(),
        fillcolor="green",
        opacity=0.06,
        line_width=0,
        annotation_text="Forecast Period",
    )
    fig.update_layout(
        **LAYOUT,
        title=f"Revenue Forecast — Next {days_ahead} Days",
        xaxis_title="Date",
        yaxis_title="Revenue (KES)",
        legend=dict(orientation="h", y=1.1),
    )
    return fig


# ─── KPI summary card (returns HTML string) ──


def kpi_summary_html(fa) -> str:
    kpis = fa.kpis()
    cards = [
        ("💰 Total Revenue", f"KES {kpis['total_revenue']:,.0f}"),
        ("📊 Transactions", f"{kpis['total_transactions']:,}"),
        ("🚌 Vehicles", str(kpis.get("unique_vehicles", "N/A"))),
        ("📈 Avg Transaction", f"KES {kpis['avg_transaction']:,.0f}"),
        ("⏰ Peak Hour", f"{kpis['peak_hour']:02d}:00"),
        ("📅 Peak Day", kpis["peak_day"]),
        ("📆 Avg Daily Revenue", f"KES {kpis['avg_daily_revenue']:,.0f}"),
        ("✅ Success Rate", f"{kpis.get('success_rate_pct', 'N/A')}%"),
    ]
    rows = "".join(
        f"<div style='background:#f9f9f9;border-radius:8px;padding:16px;"
        f"text-align:center;box-shadow:0 1px 4px rgba(0,0,0,.08)'>"
        f"<div style='font-size:12px;color:#888'>{label}</div>"
        f"<div style='font-size:20px;font-weight:700;color:#222'>{value}</div>"
        f"</div>"
        for label, value in cards
    )
    return f"<div style='display:grid;grid-template-columns:repeat(4,1fr);" f"gap:12px;margin-bottom:24px'>{rows}</div>"


# ─── Full dashboard (saves HTML file) ────────


def build_full_dashboard(fa, output_path: str = "fleet_dashboard.html") -> str:
    """
    Build a single self-contained HTML dashboard with all charts.
    Returns the output path.
    """
    from datetime import datetime

    import plotly.io as pio
    from plotly.subplots import make_subplots

    charts = [
        ("Daily Revenue", chart_daily_revenue(fa)),
        ("Hourly Revenue", chart_hourly_revenue(fa)),
        ("Revenue Heatmap", chart_heatmap(fa)),
        ("Day of Week", chart_day_of_week(fa)),
        ("Top Vehicles", chart_top_vehicles(fa, 20)),
        ("Vehicle Trends", chart_vehicle_daily_trends(fa)),
        ("Clusters", chart_vehicle_clusters(fa)),
        ("Anomalies", chart_anomalies(fa)),
        ("Forecast", chart_forecast(fa)),
    ]

    kpi_html = kpi_summary_html(fa)
    chart_blocks = ""
    for title, fig in charts:
        chart_html = pio.to_html(fig, full_html=False, include_plotlyjs=False)
        chart_blocks += f"<div class='chart-card'>" f"<div class='chart-title'>{title}</div>" f"{chart_html}" f"</div>"

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Fleet Analytics Dashboard</title>
<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{ font-family: Inter, Arial, sans-serif; background: #f0f2f5; color: #222; }}
  .header {{ background: #1a1a2e; color: white; padding: 24px 32px; }}
  .header h1 {{ font-size: 24px; font-weight: 700; }}
  .header p {{ font-size: 13px; opacity: .7; margin-top: 4px; }}
  .container {{ max-width: 1400px; margin: 0 auto; padding: 24px 32px; }}
  .section-title {{ font-size: 14px; font-weight: 600; color: #555;
                    text-transform: uppercase; letter-spacing: .06em;
                    margin: 28px 0 12px; }}
  .chart-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 16px; }}
  .chart-full {{ grid-column: 1 / -1; }}
  .chart-card {{ background: white; border-radius: 10px;
                 box-shadow: 0 1px 6px rgba(0,0,0,.08); padding: 16px; }}
  .chart-title {{ font-size: 12px; font-weight: 600; color: #888;
                  text-transform: uppercase; margin-bottom: 8px; }}
  @media (max-width: 900px) {{ .chart-grid {{ grid-template-columns: 1fr; }} }}
</style>
</head>
<body>
<div class="header">
  <h1>🚌 Fleet Analytics Dashboard</h1>
  <p>Generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · {fa.filepath.name}</p>
</div>
<div class="container">
  <div class="section-title">Key Performance Indicators</div>
  {kpi_html}
  <div class="section-title">Revenue Overview</div>
  <div class="chart-grid">
    {''.join(f'<div class="chart-card">{pio.to_html(fig, full_html=False, include_plotlyjs=False)}</div>' for _, fig in charts[:4])}
  </div>
  <div class="section-title">Vehicle Analytics</div>
  <div class="chart-grid">
    {''.join(f'<div class="chart-card">{pio.to_html(fig, full_html=False, include_plotlyjs=False)}</div>' for _, fig in charts[4:7])}
  </div>
  <div class="section-title">Anomalies & Forecasting</div>
  <div class="chart-grid">
    {''.join(f'<div class="chart-card">{pio.to_html(fig, full_html=False, include_plotlyjs=False)}</div>' for _, fig in charts[7:])}
  </div>
</div>
</body>
</html>"""

    from datetime import datetime

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"✅ Dashboard saved → {output_path}")
    return output_path
