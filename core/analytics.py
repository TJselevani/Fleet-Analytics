"""
Fleet Analytics Core Engine
============================
Handles schema normalization, data loading, aggregation,
KPI generation, anomaly detection, and fraud detection.

Supports flexible column naming conventions across different
CSV/Parquet files (e.g. 'created_at' vs 'Created At').
"""

import json
import warnings
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# SCHEMA NORMALIZER
# Maps any column naming convention → standard names
# ─────────────────────────────────────────────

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
        "datetime",
        "DateTime",
        "created",
        "Created",
    ],
    "amount": [
        "amount",
        "Amount",
        "AMOUNT",
        "amount_(kes)",
        "Amount (KES)",
        "amount_kes",
        "Amount (USD)",
        "amount_usd",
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
        "car_id",
        "Car ID",
        "registration",
        "Registration",
        "plate",
        "Plate",
        "fleet_no",
        "Fleet No",
        "FleetNumber",
        "vehicle_booked",
    ],
    "transaction_type": [
        "transaction_type",
        "Transaction Type",
        "transactiontype",
        "TRANSACTION_TYPE",
        "type",
        "Type",
        "txn_type",
        "TxnType",
        "payment_type",
        "Payment Type",
    ],
    "payment_status": [
        "payment_status",
        "Payment Status",
        "paymentstatus",
        "PAYMENT_STATUS",
        "status",
        "Status",
        "txn_status",
        "TxnStatus",
        "transaction_status",
    ],
    "driver_id": [
        "driver_id",
        "Driver ID",
        "driverid",
        "DRIVER_ID",
        "driver",
        "Driver",
        "operator",
        "Operator",
    ],
    "route": [
        "route",
        "Route",
        "ROUTE",
        "route_id",
        "Route ID",
        "line",
        "Line",
    ],
}


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename any column variant to the standard internal name.
    Unrecognised columns are left as-is.
    """
    rename_map = {}
    lower_cols = {c.lower().strip(): c for c in df.columns}

    for standard, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            key = alias.lower().strip()
            if key in lower_cols:
                original = lower_cols[key]
                if original != standard:
                    rename_map[original] = standard
                break  # first match wins

    return df.rename(columns=rename_map)


def _parse_datetime_series(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series

    common_formats = [
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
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
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    values = series.astype("string").str.strip()

    for fmt in common_formats:
        missing = parsed.isna() & values.notna()
        if not missing.any():
            break
        parsed.loc[missing] = pd.to_datetime(values.loc[missing], format=fmt, errors="coerce")

    missing = parsed.isna() & values.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(values.loc[missing], errors="coerce")

    return parsed


# ─────────────────────────────────────────────
# DATA LOADER
# ─────────────────────────────────────────────


def load_data(
    filepath: Union[str, Path],
    transaction_type_filter: str = "CREDIT",
    use_polars: bool = False,
) -> pd.DataFrame:
    """
    Load CSV or Parquet, normalise schema, filter CREDITs,
    and enrich with time features.

    Parameters
    ----------
    filepath            : path to CSV or Parquet file
    transaction_type_filter : keep only this transaction type (None = keep all)
    use_polars          : if True, use Polars for loading (faster for large files)
    """
    filepath = Path(filepath)
    suffix = filepath.suffix.lower()

    if use_polars:
        try:
            import polars as pl

            if suffix == ".parquet":
                df = pl.read_parquet(filepath).to_pandas()
            else:
                df = pl.read_csv(filepath, infer_schema_length=10_000).to_pandas()
        except ImportError:
            print("Polars not installed – falling back to Pandas.")
            df = _pandas_load(filepath, suffix)
    else:
        df = _pandas_load(filepath, suffix)

    # Normalise column names
    df = normalize_columns(df)

    # Parse datetime
    if "created_at" in df.columns:
        df["created_at"] = _parse_datetime_series(df["created_at"])
    else:
        raise ValueError("No datetime column found. Expected one of: " + str(COLUMN_ALIASES["created_at"]))

    bad_dates = df["created_at"].isna().sum()
    if bad_dates:
        print(f"⚠️  Dropping {bad_dates:,} rows with invalid created_at values")
        df = df[df["created_at"].notna()].copy()

    # Filter transaction type
    if transaction_type_filter and "transaction_type" in df.columns:
        df = df[df["transaction_type"].str.upper() == transaction_type_filter.upper()].copy()

    # Memory optimisation
    for cat_col in [
        "fleet_number",
        "payment_status",
        "transaction_type",
        "driver_id",
        "route",
    ]:
        if cat_col in df.columns:
            df[cat_col] = df[cat_col].astype("category")

    # Enrich with time features
    df = _add_time_features(df)

    print(
        f"✅ Loaded {len(df):,} rows | "
        f"Vehicles: {df['fleet_number'].nunique() if 'fleet_number' in df.columns else 'N/A'} | "
        f"Date range: {df['date'].min()} → {df['date'].max()}"
    )
    return df


def _pandas_load(filepath: Path, suffix: str) -> pd.DataFrame:
    if suffix == ".parquet":
        return pd.read_parquet(filepath)
    elif suffix in (".csv", ".tsv", ".txt"):
        sep = "\t" if suffix == ".tsv" else ","
        return pd.read_csv(filepath, sep=sep, low_memory=False)
    else:
        raise ValueError(f"Unsupported file type: {suffix}")


def _add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    c = df["created_at"]
    df["date"] = c.dt.date
    df["hour"] = c.dt.hour
    df["day_name"] = c.dt.day_name()
    df["day_of_week"] = c.dt.dayofweek  # 0=Mon … 6=Sun
    df["week"] = c.dt.isocalendar().week.astype(int)
    df["month"] = c.dt.month
    df["month_name"] = c.dt.month_name()
    df["year"] = c.dt.year
    df["date_str"] = c.dt.strftime("%Y-%m-%d")
    df["quarter"] = c.dt.quarter
    return df


# ─────────────────────────────────────────────
# REUSABLE ANALYTICS CLASS
# ─────────────────────────────────────────────


class FleetAnalytics:
    """
    Central analytics engine for fleet transaction data.

    Usage
    -----
    >>> fa = FleetAnalytics("transactions.csv")
    >>> kpis = fa.kpis()
    >>> top = fa.top_vehicles(n=20)
    >>> fa.export_all("exports/")
    """

    def __init__(
        self,
        filepath: Union[str, Path],
        transaction_type_filter: str = "CREDIT",
        use_polars: bool = False,
    ):
        self.filepath = Path(filepath)
        self.df = load_data(filepath, transaction_type_filter, use_polars)
        self._cache: dict = {}

    # ── Aggregation helpers ──────────────────

    def _agg(self, group_cols: list, label: str = "") -> pd.DataFrame:
        key = str(group_cols)
        if key not in self._cache:
            self._cache[key] = (
                self.df.groupby(group_cols, observed=True)
                .agg(
                    total_amount=("amount", "sum"),
                    avg_amount=("amount", "mean"),
                    transaction_count=("amount", "count"),
                    median_amount=("amount", "median"),
                )
                .reset_index()
            )
        return self._cache[key].copy()

    # ── Summaries ────────────────────────────

    def daily_summary(self) -> pd.DataFrame:
        return self._agg(["date_str"])

    def hourly_summary(self) -> pd.DataFrame:
        return self._agg(["hour"])

    def day_of_week_summary(self) -> pd.DataFrame:
        order = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
        df = self._agg(["day_name"])
        df["day_name"] = pd.Categorical(df["day_name"], categories=order, ordered=True)
        return df.sort_values("day_name")

    def monthly_summary(self) -> pd.DataFrame:
        return self._agg(["year", "month", "month_name"])

    def vehicle_summary(self) -> pd.DataFrame:
        return self._agg(["fleet_number"]).sort_values("total_amount", ascending=False)

    def vehicle_daily(self) -> pd.DataFrame:
        return self._agg(["fleet_number", "date_str"])

    def heatmap_data(self) -> pd.DataFrame:
        """Hour × Day revenue matrix (for heatmap)."""
        return self.df.groupby(["hour", "day_name"], observed=True)["amount"].sum().unstack(fill_value=0)

    def top_vehicles(self, n: int = 10) -> pd.DataFrame:
        return self.vehicle_summary().head(n)

    def bottom_vehicles(self, n: int = 10) -> pd.DataFrame:
        return self.vehicle_summary().tail(n)

    # ── KPIs ─────────────────────────────────

    def kpis(self) -> dict:
        df = self.df
        daily = self.daily_summary()
        hourly = self.hourly_summary()

        peak_hour_row = hourly.loc[hourly["total_amount"].idxmax()]
        peak_day_row = daily.loc[daily["total_amount"].idxmax()]

        kpi = {
            "total_revenue": round(df["amount"].sum(), 2),
            "total_transactions": int(len(df)),
            "unique_vehicles": (int(df["fleet_number"].nunique()) if "fleet_number" in df.columns else None),
            "avg_transaction": round(df["amount"].mean(), 2),
            "median_transaction": round(df["amount"].median(), 2),
            "peak_hour": int(peak_hour_row["hour"]),
            "peak_hour_revenue": round(peak_hour_row["total_amount"], 2),
            "peak_day": str(peak_day_row["date_str"]),
            "peak_day_revenue": round(peak_day_row["total_amount"], 2),
            "date_range_start": str(df["date"].min()),
            "date_range_end": str(df["date"].max()),
            "avg_daily_revenue": round(daily["total_amount"].mean(), 2),
            "revenue_std_dev": round(daily["total_amount"].std(), 2),
        }

        if "payment_status" in df.columns:
            statuses = df["payment_status"].str.upper().value_counts(normalize=True)
            kpi["success_rate_pct"] = round(statuses.get("SUCCESS", statuses.get("COMPLETED", 0)) * 100, 2)

        return kpi

    # ── Peak Hour Detection ───────────────────

    def peak_hours(self, top_n: int = 5) -> pd.DataFrame:
        hourly = self.hourly_summary()
        return hourly.nlargest(top_n, "total_amount").reset_index(drop=True)

    def hourly_heatmap_pivot(self) -> pd.DataFrame:
        """Returns pivot suitable for px.imshow()."""
        pivot = self.heatmap_data()
        day_order = [
            "Monday",
            "Tuesday",
            "Wednesday",
            "Thursday",
            "Friday",
            "Saturday",
            "Sunday",
        ]
        cols = [d for d in day_order if d in pivot.columns]
        return pivot[cols]

    # ── Anomaly Detection ────────────────────

    def detect_anomalies(
        self,
        z_score_threshold: float = 3.0,
        min_daily_txns: int = 2,
    ) -> pd.DataFrame:
        """
        Detect vehicles/days with statistically unusual revenue.
        Uses Z-score on vehicle-daily totals.
        """
        vd = self.vehicle_daily()
        mean = vd["total_amount"].mean()
        std = vd["total_amount"].std()

        vd["z_score"] = (vd["total_amount"] - mean) / std
        vd["is_anomaly"] = vd["z_score"].abs() > z_score_threshold
        vd["anomaly_type"] = np.where(
            vd["z_score"] > z_score_threshold,
            "HIGH",
            np.where(vd["z_score"] < -z_score_threshold, "LOW", "NORMAL"),
        )
        anomalies = vd[vd["is_anomaly"]].sort_values("z_score", ascending=False)
        print(f"🔍 Anomalies detected: {len(anomalies)}")
        return anomalies.reset_index(drop=True)

    # ── Fraud Detection ──────────────────────

    def detect_fraud_signals(self) -> pd.DataFrame:
        """
        Heuristic fraud signals:
        1. Unusually high single transaction (> mean + 4σ)
        2. Duplicate transactions (same vehicle, same amount, same hour)
        3. Vehicles with extreme transaction counts in a single day
        """
        df = self.df.copy()
        results = []

        # Signal 1 — outlier single transactions
        mean_a = df["amount"].mean()
        std_a = df["amount"].std()
        threshold = mean_a + 4 * std_a
        high_txns = df[df["amount"] > threshold].copy()
        high_txns["fraud_signal"] = "OUTLIER_AMOUNT"
        results.append(high_txns)

        # Signal 2 — duplicates (same vehicle + amount + hour)
        if "fleet_number" in df.columns:
            dup_cols = ["fleet_number", "amount", "hour", "date_str"]
            dupes = df[df.duplicated(subset=dup_cols, keep=False)].copy()
            dupes["fraud_signal"] = "DUPLICATE_TRANSACTION"
            results.append(dupes)

            # Signal 3 — excessive transactions per vehicle per day
            vd_count = df.groupby(["fleet_number", "date_str"], observed=True).size().reset_index(name="txn_count")
            count_mean = vd_count["txn_count"].mean()
            count_std = vd_count["txn_count"].std()
            high_count = vd_count[vd_count["txn_count"] > count_mean + 3 * count_std]
            merged = df.merge(
                high_count[["fleet_number", "date_str"]],
                on=["fleet_number", "date_str"],
            )
            merged["fraud_signal"] = "HIGH_FREQUENCY"
            results.append(merged)

        fraud_df = pd.concat(results, ignore_index=True).drop_duplicates()
        print(f"🚨 Fraud signals: {len(fraud_df)} rows flagged")
        return fraud_df

    # ── Forecasting ──────────────────────────

    def forecast_revenue(self, days_ahead: int = 7) -> pd.DataFrame:
        """
        Simple linear-trend + 7-day seasonal forecast.
        For production use, replace with Prophet or statsmodels.
        """
        daily = self.daily_summary().copy()
        daily["date"] = pd.to_datetime(daily["date_str"])
        daily = daily.sort_values("date").dropna(subset=["date", "total_amount"]).reset_index(drop=True)
        daily["t"] = np.arange(len(daily))

        if daily.empty:
            return pd.DataFrame(
                columns=[
                    "date",
                    "forecasted_revenue",
                    "trend_component",
                    "seasonal_factor",
                ]
            )

        # Fit linear trend only when there are enough usable points.
        if len(daily) >= 2 and daily["total_amount"].nunique(dropna=True) > 1:
            coeffs = np.polyfit(daily["t"], daily["total_amount"], 1)
            trend = np.poly1d(coeffs)
        else:
            baseline = float(daily["total_amount"].mean())

            def trend(_future_t):
                return baseline

        # 7-day moving average for seasonality
        daily["ma7"] = daily["total_amount"].rolling(7, min_periods=1).mean()
        daily_mean = daily["total_amount"].mean()

        last_t = daily["t"].max()
        last_date = daily["date"].max()
        forecast_rows = []

        for i in range(1, days_ahead + 1):
            future_t = last_t + i
            future_date = last_date + pd.Timedelta(days=i)
            trend_val = trend(future_t)
            # simple seasonal offset from same weekday
            same_day = daily[daily["date"].dt.dayofweek == future_date.dayofweek]
            seasonal_factor = same_day["total_amount"].mean() / daily_mean if len(same_day) > 0 and daily_mean else 1.0
            forecast_rows.append(
                {
                    "date": future_date.date(),
                    "forecasted_revenue": round(max(trend_val * seasonal_factor, 0), 2),
                    "trend_component": round(max(trend_val, 0), 2),
                    "seasonal_factor": round(seasonal_factor, 4),
                }
            )

        forecast_df = pd.DataFrame(forecast_rows)
        return forecast_df

    # ── Vehicle Clustering ───────────────────

    def cluster_vehicles(self, n_clusters: int = 4) -> pd.DataFrame:
        """
        K-Means clustering of vehicles by:
        - total revenue
        - transaction count
        - avg transaction value
        - activity days
        """
        try:
            from sklearn.cluster import KMeans
            from sklearn.preprocessing import StandardScaler
        except ImportError:
            print("scikit-learn not installed. Run: pip install scikit-learn")
            return pd.DataFrame()

        vs = self.vehicle_summary().copy()
        vd = self.vehicle_daily()
        active_days = vd.groupby("fleet_number", observed=True)["date_str"].nunique().reset_index(name="active_days")
        vs = vs.merge(active_days, on="fleet_number", how="left")
        vs["active_days"] = vs["active_days"].fillna(0)

        features = ["total_amount", "transaction_count", "avg_amount", "active_days"]
        X = vs[features].fillna(0)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        vs["cluster"] = km.fit_predict(X_scaled)

        cluster_labels = {
            vs.groupby("cluster")["total_amount"].mean().idxmax(): "Top Performer",
        }
        sorted_clusters = vs.groupby("cluster")["total_amount"].mean().sort_values(ascending=False).index.tolist()
        label_names = [
            "Top Performer",
            "High Performer",
            "Mid Performer",
            "Low Performer",
        ]
        cluster_labels = {c: label_names[i] for i, c in enumerate(sorted_clusters[: len(label_names)])}
        vs["cluster_label"] = vs["cluster"].map(cluster_labels)

        print("🔢 Vehicle clusters:")
        print(vs.groupby("cluster_label")["total_amount"].agg(["count", "mean", "sum"]).round(2))
        return vs

    # ── Export ───────────────────────────────

    def export_all(self, output_dir: str = "exports") -> dict:
        """
        Export all aggregated analytics to JSON files.
        Returns dict of { name: filepath }.
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        exports = {
            "kpis": self.kpis(),
            "daily_summary": self.daily_summary().to_dict(orient="records"),
            "hourly_summary": self.hourly_summary().to_dict(orient="records"),
            "monthly_summary": self.monthly_summary().to_dict(orient="records"),
            "vehicle_summary": self.vehicle_summary().head(200).to_dict(orient="records"),
            "top_vehicles": self.top_vehicles(20).to_dict(orient="records"),
            "peak_hours": self.peak_hours().to_dict(orient="records"),
            "forecast": self.forecast_revenue(14).to_dict(orient="records"),
            "anomalies": self.detect_anomalies().to_dict(orient="records"),
        }

        paths = {}
        for name, data in exports.items():
            path = out / f"{name}.json"
            with open(path, "w") as f:
                json.dump(data, f, indent=2, default=str)
            paths[name] = str(path)
            print(f"  💾 Exported {name} → {path}")

        # Save parquet of clean data
        parquet_path = out / "clean_transactions.parquet"
        self.df.to_parquet(parquet_path, index=False)
        paths["parquet"] = str(parquet_path)
        print(f"  💾 Exported clean data → {parquet_path}")

        return paths
