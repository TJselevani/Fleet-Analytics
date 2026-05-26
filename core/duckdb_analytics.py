"""
Fleet Analytics — DuckDB SQL Engine
=====================================
Run high-performance SQL analytics directly on your DataFrame
or Parquet files using DuckDB (no database server needed).

Usage
-----
>>> from core.duckdb_analytics import DuckDBAnalytics
>>> db = DuckDBAnalytics("exports/clean_transactions.parquet")
>>> db.sql("SELECT fleet_number, SUM(amount) FROM txns GROUP BY 1 ORDER BY 2 DESC LIMIT 10")
"""

from pathlib import Path
from typing import Union

import pandas as pd


class DuckDBAnalytics:
    """
    Wraps DuckDB for fast SQL analytics on fleet transaction data.
    Accepts a Parquet file path or a Pandas DataFrame.
    """

    def __init__(self, source: Union[str, Path, pd.DataFrame]):
        try:
            import duckdb

            self._duckdb = duckdb
        except ImportError:
            raise ImportError("DuckDB not installed. Run: pip install duckdb")

        self.conn = self._duckdb.connect(database=":memory:")

        if isinstance(source, pd.DataFrame):
            self.conn.register("txns", source)
            self._source_type = "dataframe"
        else:
            path = Path(source)
            if not path.exists():
                raise FileNotFoundError(f"File not found: {path}")
            # DuckDB can query Parquet natively
            self.conn.execute(f"CREATE VIEW txns AS SELECT * FROM read_parquet('{path}')")
            self._source_type = "parquet"

        print(f"✅ DuckDB ready — source: {self._source_type}")
        self._show_schema()

    def _show_schema(self):
        cols = self.conn.execute("DESCRIBE txns").fetchdf()
        print(f"\nColumns ({len(cols)}):")
        for _, row in cols.iterrows():
            print(f"  {row['column_name']:30s} {row['column_type']}")

    def sql(self, query: str) -> pd.DataFrame:
        """Run any SQL query and return a DataFrame."""
        return self.conn.execute(query).fetchdf()

    # ── Pre-built SQL analytics ──────────────

    def daily_revenue(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                CAST(created_at AS DATE)  AS date,
                SUM(amount)               AS total_revenue,
                COUNT(*)                  AS transactions,
                AVG(amount)               AS avg_transaction
            FROM txns
            GROUP BY 1
            ORDER BY 1
        """)

    def hourly_revenue(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                HOUR(created_at)          AS hour,
                SUM(amount)               AS total_revenue,
                COUNT(*)                  AS transactions
            FROM txns
            GROUP BY 1
            ORDER BY 1
        """)

    def top_vehicles(self, n: int = 20) -> pd.DataFrame:
        return self.sql(f"""
            SELECT
                fleet_number,
                SUM(amount)               AS total_revenue,
                COUNT(*)                  AS transactions,
                AVG(amount)               AS avg_transaction,
                COUNT(DISTINCT CAST(created_at AS DATE)) AS active_days
            FROM txns
            GROUP BY fleet_number
            ORDER BY total_revenue DESC
            LIMIT {n}
        """)

    def peak_hours(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                HOUR(created_at) AS hour,
                DAYNAME(created_at) AS day_name,
                SUM(amount) AS total_revenue,
                COUNT(*) AS transactions
            FROM txns
            GROUP BY 1, 2
            ORDER BY total_revenue DESC
            LIMIT 10
        """)

    def vehicle_daily(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                fleet_number,
                CAST(created_at AS DATE) AS date,
                SUM(amount) AS total_revenue,
                COUNT(*) AS transactions
            FROM txns
            GROUP BY 1, 2
            ORDER BY 1, 2
        """)

    def anomaly_detection(self, z_threshold: float = 3.0) -> pd.DataFrame:
        return self.sql(f"""
            WITH vehicle_daily AS (
                SELECT
                    fleet_number,
                    CAST(created_at AS DATE) AS date,
                    SUM(amount) AS daily_revenue
                FROM txns
                GROUP BY fleet_number, CAST(created_at AS DATE)
            ),
            stats AS (
                SELECT
                    AVG(daily_revenue) AS mean_rev,
                    STDDEV(daily_revenue) AS std_rev
                FROM vehicle_daily
            )
            SELECT
                vd.*,
                (vd.daily_revenue - s.mean_rev) / NULLIF(s.std_rev, 0) AS z_score,
                CASE
                    WHEN ABS((vd.daily_revenue - s.mean_rev) / NULLIF(s.std_rev, 0)) > {z_threshold}
                    THEN 'ANOMALY' ELSE 'NORMAL'
                END AS status
            FROM vehicle_daily vd, stats s
            ORDER BY ABS(z_score) DESC
        """)

    def duplicate_transactions(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                fleet_number,
                amount,
                HOUR(created_at) AS hour,
                CAST(created_at AS DATE) AS date,
                COUNT(*) AS occurrences
            FROM txns
            GROUP BY 1, 2, 3, 4
            HAVING COUNT(*) > 1
            ORDER BY occurrences DESC
        """)

    def monthly_summary(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                YEAR(created_at) AS year,
                MONTH(created_at) AS month,
                MONTHNAME(created_at) AS month_name,
                SUM(amount) AS total_revenue,
                COUNT(*) AS transactions,
                COUNT(DISTINCT fleet_number) AS active_vehicles
            FROM txns
            GROUP BY 1, 2, 3
            ORDER BY 1, 2
        """)

    def revenue_by_hour_and_day(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                HOUR(created_at) AS hour,
                DAYNAME(created_at) AS day_name,
                SUM(amount) AS total_revenue
            FROM txns
            GROUP BY 1, 2
            ORDER BY 1, 2
        """)

    def kpis(self) -> pd.DataFrame:
        return self.sql("""
            SELECT
                SUM(amount) AS total_revenue,
                COUNT(*) AS total_transactions,
                COUNT(DISTINCT fleet_number) AS unique_vehicles,
                AVG(amount) AS avg_transaction,
                MEDIAN(amount) AS median_transaction,
                MIN(CAST(created_at AS DATE)) AS start_date,
                MAX(CAST(created_at AS DATE)) AS end_date
            FROM txns
        """)

    def export_to_parquet(self, output_path: str = "exports/analytics.parquet"):
        """Export the full DuckDB result set to Parquet."""
        self.conn.execute(f"COPY txns TO '{output_path}' (FORMAT PARQUET)")
        print(f"✅ Exported to {output_path}")
