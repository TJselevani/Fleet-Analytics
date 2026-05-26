"""
Fleet Analytics — High-Performance Polars Engine
=================================================
Drop-in replacement for the Pandas analytics core.
Polars is 5-20x faster on large datasets and uses less RAM.

Usage
-----
>>> from core.polars_analytics import PolarsFleetAnalytics
>>> pfa = PolarsFleetAnalytics("transactions.csv")
>>> pfa.kpis()
>>> pfa.top_vehicles(20)
"""

import json
from pathlib import Path
from typing import Union

try:
    import polars as pl
    import polars.selectors as cs

    HAS_POLARS = True
except ImportError:
    HAS_POLARS = False
    print("⚠️  Polars not installed. Run: pip install polars")

# Same alias map as analytics.py
COLUMN_ALIASES = {
    "created_at": [
        "created_at",
        "Created At",
        "createdat",
        "CREATED_AT",
        "transaction_time",
        "Transaction Time",
        "timestamp",
        "Timestamp",
        "date_created",
        "Date Created",
        "transaction_date",
        "Transaction Date",
    ],
    "amount": [
        "amount",
        "Amount",
        "AMOUNT",
        "amount_(kes)",
        "Amount (KES)",
        "amount_kes",
        "value",
        "Value",
        "transaction_amount",
        "Transaction Amount",
        "fare",
        "Fare",
        "revenue",
        "Revenue",
    ],
    "fleet_number": [
        "fleet_number",
        "Fleet Number",
        "fleetnumber",
        "FLEET_NUMBER",
        "vehicle_id",
        "Vehicle ID",
        "vehicle",
        "Vehicle",
        "registration",
        "Registration",
        "plate",
        "Plate",
    ],
    "transaction_type": [
        "transaction_type",
        "Transaction Type",
        "transactiontype",
        "TRANSACTION_TYPE",
        "type",
        "Type",
    ],
    "payment_status": [
        "payment_status",
        "Payment Status",
        "paymentstatus",
        "PAYMENT_STATUS",
        "status",
        "Status",
    ],
}


def _normalize_polars(df: "pl.DataFrame") -> "pl.DataFrame":
    rename_map = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}
    for standard, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias.lower().strip() in lower_cols:
                original = lower_cols[alias.lower().strip()]
                if original != standard:
                    rename_map[original] = standard
                break
    return df.rename(rename_map) if rename_map else df


def _parse_polars_datetime(column: str = "created_at") -> "pl.Expr":
    common_formats = [
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y",
        "%m/%d/%Y %H:%M:%S",
        "%m/%d/%Y",
        "%d-%m-%Y %H:%M:%S",
        "%d-%m-%Y",
        "%m-%d-%Y %H:%M:%S",
        "%m-%d-%Y",
    ]
    parsed = [pl.col(column).str.strptime(pl.Datetime, format=fmt, strict=False) for fmt in common_formats]
    return pl.coalesce(parsed).alias(column)


class PolarsFleetAnalytics:
    """
    High-performance fleet analytics using Polars.
    API mirrors FleetAnalytics for easy swapping.
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        transaction_type_filter: str = "CREDIT",
    ):
        if not HAS_POLARS:
            raise ImportError("Install polars: pip install polars")

        self.filepath = Path(filepath)
        self.df = self._load(transaction_type_filter)
        print(
            f"✅ Polars loaded {self.df.height:,} rows | "
            f"Vehicles: {self.df['fleet_number'].n_unique() if 'fleet_number' in self.df.columns else 'N/A'}"
        )

    def _load(self, txn_filter: str) -> "pl.DataFrame":
        p = self.filepath
        if p.suffix == ".parquet":
            df = pl.read_parquet(p)
        else:
            df = pl.read_csv(p, infer_schema_length=50_000, try_parse_dates=True)

        df = _normalize_polars(df)

        # Parse datetime
        if df["created_at"].dtype == pl.Utf8:
            df = df.with_columns(_parse_polars_datetime("created_at"))

        bad_dates = df.filter(pl.col("created_at").is_null()).height
        if bad_dates:
            print(f"⚠️  Dropping {bad_dates:,} rows with invalid created_at values")
            df = df.filter(pl.col("created_at").is_not_null())

        # Filter transaction type
        if txn_filter and "transaction_type" in df.columns:
            df = df.filter(pl.col("transaction_type").str.to_uppercase() == txn_filter.upper())

        # Add time features
        df = df.with_columns(
            [
                pl.col("created_at").dt.date().alias("date"),
                pl.col("created_at").dt.hour().alias("hour"),
                pl.col("created_at").dt.weekday().alias("day_of_week"),
                pl.col("created_at").dt.month().alias("month"),
                pl.col("created_at").dt.year().alias("year"),
                pl.col("created_at").dt.strftime("%Y-%m-%d").alias("date_str"),
            ]
        )

        return df

    # ── Aggregations ─────────────────────────

    def daily_summary(self) -> "pl.DataFrame":
        return (
            self.df.group_by("date_str")
            .agg(
                [
                    pl.col("amount").sum().alias("total_amount"),
                    pl.col("amount").mean().alias("avg_amount"),
                    pl.col("amount").count().alias("transaction_count"),
                ]
            )
            .sort("date_str")
        )

    def hourly_summary(self) -> "pl.DataFrame":
        return (
            self.df.group_by("hour")
            .agg(
                [
                    pl.col("amount").sum().alias("total_amount"),
                    pl.col("amount").mean().alias("avg_amount"),
                    pl.col("amount").count().alias("transaction_count"),
                ]
            )
            .sort("hour")
        )

    def vehicle_summary(self) -> "pl.DataFrame":
        return (
            self.df.group_by("fleet_number")
            .agg(
                [
                    pl.col("amount").sum().alias("total_amount"),
                    pl.col("amount").mean().alias("avg_amount"),
                    pl.col("amount").count().alias("transaction_count"),
                ]
            )
            .sort("total_amount", descending=True)
        )

    def top_vehicles(self, n: int = 10) -> "pl.DataFrame":
        return self.vehicle_summary().head(n)

    def vehicle_daily(self) -> "pl.DataFrame":
        return (
            self.df.group_by(["fleet_number", "date_str"])
            .agg(
                [
                    pl.col("amount").sum().alias("total_amount"),
                    pl.col("amount").count().alias("transaction_count"),
                ]
            )
            .sort(["fleet_number", "date_str"])
        )

    def monthly_summary(self) -> "pl.DataFrame":
        return (
            self.df.group_by(["year", "month"])
            .agg(
                [
                    pl.col("amount").sum().alias("total_amount"),
                    pl.col("amount").count().alias("transaction_count"),
                ]
            )
            .sort(["year", "month"])
        )

    # ── KPIs ─────────────────────────────────

    def kpis(self) -> dict:
        df = self.df
        daily = self.daily_summary().to_pandas()
        hourly = self.hourly_summary().to_pandas()

        return {
            "total_revenue": round(float(df["amount"].sum()), 2),
            "total_transactions": df.height,
            "unique_vehicles": df["fleet_number"].n_unique() if "fleet_number" in df.columns else None,
            "avg_transaction": round(float(df["amount"].mean()), 2),
            "median_transaction": round(float(df["amount"].median()), 2),
            "peak_hour": int(hourly.loc[hourly["total_amount"].idxmax(), "hour"]),
            "peak_day": str(daily.loc[daily["total_amount"].idxmax(), "date_str"]),
            "avg_daily_revenue": round(float(daily["total_amount"].mean()), 2),
        }

    # ── Anomaly Detection ────────────────────

    def detect_anomalies(self, z_threshold: float = 3.0) -> "pl.DataFrame":
        vd = self.vehicle_daily()
        mean = vd["total_amount"].mean()
        std = vd["total_amount"].std()
        vd = vd.with_columns(((pl.col("total_amount") - mean) / std).alias("z_score"))
        anomalies = vd.filter(pl.col("z_score").abs() > z_threshold)
        print(f"🔍 Polars anomalies: {anomalies.height}")
        return anomalies.sort("z_score", descending=True)

    # ── Export ───────────────────────────────

    def to_pandas(self) -> "pd.DataFrame":
        return self.df.to_pandas()

    def save_parquet(self, path: str = "exports/clean_polars.parquet"):
        self.df.write_parquet(path)
        print(f"✅ Saved Polars DataFrame → {path}")

    def export_kpis(self, path: str = "exports/kpis_polars.json"):
        with open(path, "w") as f:
            json.dump(self.kpis(), f, indent=2, default=str)
        print(f"✅ KPIs exported → {path}")
