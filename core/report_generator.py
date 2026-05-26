"""
Fleet Analytics — Automatic Report Generator
=============================================
Generates a formatted Markdown or HTML report from FleetAnalytics.

Usage
-----
>>> from core.analytics import FleetAnalytics
>>> from core.report_generator import generate_report
>>> fa = FleetAnalytics("transactions.csv")
>>> generate_report(fa, "reports/fleet_report.md")
>>> generate_report(fa, "reports/fleet_report.html", fmt="html")
"""

from datetime import datetime
from pathlib import Path
from typing import Literal


def generate_report(
    fa,
    output_path: str = "reports/fleet_report.md",
    fmt: Literal["markdown", "html"] = "markdown",
) -> str:
    """
    Auto-generate a full analytics report.

    Parameters
    ----------
    fa          : FleetAnalytics instance (already loaded)
    output_path : where to save the report
    fmt         : 'markdown' or 'html'
    """
    kpis = fa.kpis()
    daily = fa.daily_summary()
    top10 = fa.top_vehicles(10)
    bottom10 = fa.bottom_vehicles(10)
    peaks = fa.peak_hours()
    forecast = fa.forecast_revenue(7)
    anomalies = fa.detect_anomalies()

    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    if fmt == "markdown":
        content = _build_markdown(kpis, daily, top10, bottom10, peaks, forecast, anomalies, now, fa)
    else:
        content = _build_html(kpis, daily, top10, bottom10, peaks, forecast, anomalies, now, fa)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"✅ Report saved → {output_path}")
    return output_path


def _fmt_kes(val) -> str:
    try:
        return f"KES {float(val):,.0f}"
    except Exception:
        return str(val)


def _build_markdown(kpis, daily, top10, bottom10, peaks, forecast, anomalies, now, fa) -> str:
    lines = [
        "# 🚌 Fleet Analytics Report",
        f"**Generated:** {now}  ",
        f"**Source:** {fa.filepath.name}  ",
        f"**Period:** {kpis['date_range_start']} → {kpis['date_range_end']}",
        "",
        "---",
        "",
        "## 📊 Key Performance Indicators",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Revenue | {_fmt_kes(kpis['total_revenue'])} |",
        f"| Total Transactions | {kpis['total_transactions']:,} |",
        f"| Unique Vehicles | {kpis.get('unique_vehicles', 'N/A')} |",
        f"| Avg Transaction | {_fmt_kes(kpis['avg_transaction'])} |",
        f"| Median Transaction | {_fmt_kes(kpis['median_transaction'])} |",
        f"| Peak Hour | {kpis['peak_hour']:02d}:00 ({_fmt_kes(kpis['peak_hour_revenue'])}) |",
        f"| Peak Day | {kpis['peak_day']} ({_fmt_kes(kpis['peak_day_revenue'])}) |",
        f"| Avg Daily Revenue | {_fmt_kes(kpis['avg_daily_revenue'])} |",
        f"| Revenue Std Dev | {_fmt_kes(kpis['revenue_std_dev'])} |",
        f"| Success Rate | {kpis.get('success_rate_pct', 'N/A')}% |",
        "",
        "---",
        "",
        "## 🏆 Top 10 Vehicles by Revenue",
        "",
        "| Rank | Vehicle | Total Revenue | Transactions | Avg Transaction |",
        "| --- | --- | --- | --- | --- |",
    ]
    for i, (_, row) in enumerate(top10.iterrows(), 1):
        lines.append(
            f"| {i} | {row['fleet_number']} | "
            f"{_fmt_kes(row['total_amount'])} | "
            f"{int(row['transaction_count']):,} | "
            f"{_fmt_kes(row['avg_amount'])} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 📉 Bottom 10 Vehicles by Revenue",
        "",
        "| Rank | Vehicle | Total Revenue | Transactions |",
        "| --- | --- | --- | --- |",
    ]
    for i, (_, row) in enumerate(bottom10.iterrows(), 1):
        lines.append(
            f"| {i} | {row['fleet_number']} | "
            f"{_fmt_kes(row['total_amount'])} | "
            f"{int(row['transaction_count']):,} |"
        )

    lines += [
        "",
        "---",
        "",
        "## ⏰ Peak Hours",
        "",
        "| Rank | Hour | Revenue | Transactions |",
        "| --- | --- | --- | --- |",
    ]
    for i, (_, row) in enumerate(peaks.iterrows(), 1):
        lines.append(
            f"| {i} | {int(row['hour']):02d}:00 | "
            f"{_fmt_kes(row['total_amount'])} | "
            f"{int(row['transaction_count']):,} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 🔮 7-Day Revenue Forecast",
        "",
        "| Date | Forecasted Revenue | Seasonal Factor |",
        "| --- | --- | --- |",
    ]
    for _, row in forecast.iterrows():
        lines.append(
            f"| {row['date']} | " f"{_fmt_kes(row['forecasted_revenue'])} | " f"{row['seasonal_factor']:.2f} |"
        )

    lines += [
        "",
        "---",
        "",
        f"## 🚨 Anomalies Detected ({len(anomalies)})",
        "",
    ]
    if len(anomalies) > 0:
        lines += [
            "| Vehicle | Date | Revenue | Z-Score | Type |",
            "| --- | --- | --- | --- | --- |",
        ]
        for _, row in anomalies.head(20).iterrows():
            lines.append(
                f"| {row.get('fleet_number', 'N/A')} | "
                f"{row.get('date_str', 'N/A')} | "
                f"{_fmt_kes(row.get('total_amount', 0))} | "
                f"{row.get('z_score', 0):.2f} | "
                f"{row.get('anomaly_type', 'N/A')} |"
            )
    else:
        lines.append("✅ No anomalies detected.")

    lines += [
        "",
        "---",
        "",
        "_Report auto-generated by Fleet Analytics Engine_",
    ]

    return "\n".join(lines)


def _build_html(kpis, daily, top10, bottom10, peaks, forecast, anomalies, now, fa) -> str:
    def table_rows(df, cols):
        rows = ""
        for _, row in df.iterrows():
            cells = "".join(f"<td>{row.get(c, '')}</td>" for c in cols)
            rows += f"<tr>{cells}</tr>"
        return rows

    kpi_cards = ""
    kpi_items = [
        ("💰 Total Revenue", _fmt_kes(kpis["total_revenue"])),
        ("📊 Transactions", f"{kpis['total_transactions']:,}"),
        ("🚌 Vehicles", str(kpis.get("unique_vehicles", "N/A"))),
        ("📈 Avg Transaction", _fmt_kes(kpis["avg_transaction"])),
        ("⏰ Peak Hour", f"{kpis['peak_hour']:02d}:00"),
        ("📅 Peak Day", kpis["peak_day"]),
        ("✅ Success Rate", f"{kpis.get('success_rate_pct', 'N/A')}%"),
        ("📆 Avg Daily", _fmt_kes(kpis["avg_daily_revenue"])),
    ]
    for label, value in kpi_items:
        kpi_cards += (
            f"<div class='kpi-card'>"
            f"<div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value'>{value}</div>"
            f"</div>"
        )

    top10_rows = ""
    for i, (_, row) in enumerate(top10.iterrows(), 1):
        top10_rows += (
            f"<tr><td>{i}</td><td>{row['fleet_number']}</td>"
            f"<td>{_fmt_kes(row['total_amount'])}</td>"
            f"<td>{int(row['transaction_count']):,}</td>"
            f"<td>{_fmt_kes(row['avg_amount'])}</td></tr>"
        )

    anomaly_rows = ""
    if len(anomalies) > 0:
        for _, row in anomalies.head(20).iterrows():
            atype = row.get("anomaly_type", "")
            color = "#c0392b" if atype == "HIGH" else "#e67e22"
            anomaly_rows += (
                f"<tr>"
                f"<td>{row.get('fleet_number','N/A')}</td>"
                f"<td>{row.get('date_str','N/A')}</td>"
                f"<td>{_fmt_kes(row.get('total_amount',0))}</td>"
                f"<td style='color:{color};font-weight:700'>{row.get('z_score',0):.2f}</td>"
                f"<td style='color:{color}'>{atype}</td>"
                f"</tr>"
            )
    else:
        anomaly_rows = "<tr><td colspan='5' style='text-align:center;color:green'>✅ No anomalies detected</td></tr>"

    forecast_rows = ""
    for _, row in forecast.iterrows():
        forecast_rows += (
            f"<tr><td>{row['date']}</td>"
            f"<td>{_fmt_kes(row['forecasted_revenue'])}</td>"
            f"<td>{row['seasonal_factor']:.2f}</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Fleet Analytics Report</title>
<style>
  * {{ box-sizing: border-box; }}
  body {{ font-family: Inter, Arial, sans-serif; background: #f5f6fa; color: #222; margin: 0; }}
  .header {{ background: linear-gradient(135deg, #1a1a2e, #16213e); color: white;
             padding: 32px 48px; }}
  .header h1 {{ font-size: 28px; margin: 0 0 6px; }}
  .header p  {{ opacity: .65; margin: 0; font-size: 13px; }}
  .body {{ max-width: 1100px; margin: 0 auto; padding: 32px 48px; }}
  .section {{ margin-bottom: 40px; }}
  .section h2 {{ font-size: 18px; font-weight: 700; border-left: 4px solid #1a1a2e;
                 padding-left: 12px; margin-bottom: 16px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; }}
  .kpi-card {{ background: white; border-radius: 10px; padding: 18px;
               box-shadow: 0 1px 6px rgba(0,0,0,.08); text-align: center; }}
  .kpi-label {{ font-size: 11px; text-transform: uppercase; color: #888; margin-bottom: 6px; }}
  .kpi-value {{ font-size: 22px; font-weight: 700; color: #1a1a2e; }}
  table {{ width: 100%; border-collapse: collapse; background: white;
           border-radius: 10px; overflow: hidden;
           box-shadow: 0 1px 6px rgba(0,0,0,.08); }}
  th {{ background: #1a1a2e; color: white; padding: 10px 14px;
        text-align: left; font-size: 12px; text-transform: uppercase; }}
  td {{ padding: 10px 14px; border-bottom: 1px solid #f0f0f0; font-size: 13px; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover td {{ background: #f9f9fb; }}
  .footer {{ text-align: center; color: #aaa; font-size: 12px; margin-top: 48px; }}
</style>
</head>
<body>
<div class="header">
  <h1>🚌 Fleet Analytics Report</h1>
  <p>Generated {now} · {fa.filepath.name} ·
     Period: {kpis['date_range_start']} → {kpis['date_range_end']}</p>
</div>
<div class="body">
  <div class="section">
    <h2>📊 Key Performance Indicators</h2>
    <div class="kpi-grid">{kpi_cards}</div>
  </div>
  <div class="section">
    <h2>🏆 Top 10 Vehicles by Revenue</h2>
    <table>
      <tr><th>#</th><th>Vehicle</th><th>Total Revenue</th>
          <th>Transactions</th><th>Avg Transaction</th></tr>
      {top10_rows}
    </table>
  </div>
  <div class="section">
    <h2>🔮 7-Day Revenue Forecast</h2>
    <table>
      <tr><th>Date</th><th>Forecasted Revenue</th><th>Seasonal Factor</th></tr>
      {forecast_rows}
    </table>
  </div>
  <div class="section">
    <h2>🚨 Anomalies ({len(anomalies)})</h2>
    <table>
      <tr><th>Vehicle</th><th>Date</th><th>Revenue</th><th>Z-Score</th><th>Type</th></tr>
      {anomaly_rows}
    </table>
  </div>
</div>
<div class="footer">Auto-generated by Fleet Analytics Engine</div>
</body>
</html>"""
