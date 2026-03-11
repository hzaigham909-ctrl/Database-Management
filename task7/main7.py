"""
TASK 7: AUTOMATED ETL PIPELINE
------------------------------
Description: A robust Extract, Transform, Load (ETL) pipeline utilizing 
PostgreSQL for structured data management and performance.

Features:
- Extraction: Automated CSV ingestion into a staging 'raw_data' table.
- Transformation: Data cleaning and schema-mapping to 'processed_data'.
- Performance: Implementation of B-Tree indexes for optimized querying.
- Monitoring: Integrated logging of pipeline metrics in 'model_results'.

Stack: Python, PostgreSQL, Psycopg2/SQLAlchemy.
"""


# etl_pipeline_neon.py
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from dotenv import load_dotenv
import os
from datetime import datetime
import time

# ────────────────────────────────────────────────
#   CONFIG
# ────────────────────────────────────────────────
load_dotenv()  # loads variables from .env file in current directory

# Get connection string from .env (recommended)
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise ValueError("DATABASE_URL not found in .env file")

# Example .env content (DO NOT commit this file!):
# DATABASE_URL=postgresql://youruser:yourpassword@ep-your-project-123456.us-east-2.aws.neon.tech/yourdbname?sslmode=require&channel_binding=require

engine = create_engine(DATABASE_URL, echo=False)  # echo=True for debug

CSV_PATH = "data7.csv"

EXPECTED_COLUMNS = [
    'order_id', 'customer_id', 'order_date', 'product', 'category',
    'quantity', 'price', 'status', 'country'
]

def create_tables():
    """Create tables and indexes if they don't exist"""
    create_sql = [
        """
        CREATE TABLE IF NOT EXISTS raw_data (
            id              SERIAL PRIMARY KEY,
            loaded_at       TIMESTAMP DEFAULT NOW(),
            order_id        TEXT,
            customer_id     TEXT,
            order_date      TEXT,
            product         TEXT,
            category        TEXT,
            quantity        TEXT,
            price           TEXT,
            status          TEXT,
            country         TEXT
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS processed_data (
            id              SERIAL PRIMARY KEY,
            raw_id          BIGINT,
            processed_at    TIMESTAMP DEFAULT NOW(),
            order_id        TEXT,
            customer_id     TEXT,
            order_date      DATE,
            product         TEXT,
            category        TEXT,
            quantity        INTEGER,
            price           NUMERIC(10,2),
            total_amount    NUMERIC(12,2),
            status          TEXT,
            country         TEXT,
            is_valid        BOOLEAN DEFAULT TRUE
        );
        """,
        """
        CREATE TABLE IF NOT EXISTS model_results (
            run_id              SERIAL PRIMARY KEY,
            run_started         TIMESTAMP,
            run_ended           TIMESTAMP,
            duration_seconds    NUMERIC,
            rows_raw            INTEGER,
            rows_processed      INTEGER,
            rows_dropped        INTEGER,
            status              TEXT,
            error_message       TEXT
        );
        """,
        "CREATE INDEX IF NOT EXISTS idx_raw_loaded_at    ON raw_data(loaded_at);",
        "CREATE INDEX IF NOT EXISTS idx_proc_order_date  ON processed_data(order_date);",
        "CREATE INDEX IF NOT EXISTS idx_proc_category    ON processed_data(category);",
        "CREATE INDEX IF NOT EXISTS idx_proc_country     ON processed_data(country);",
        "CREATE INDEX IF NOT EXISTS idx_results_started  ON model_results(run_started);"
    ]

    with engine.connect() as conn:
        for stmt in create_sql:
            conn.execute(text(stmt))
        conn.commit()


def run_etl():
    start_time = time.time()
    run_started = datetime.now()
    status = "SUCCESS"
    error_msg = None
    rows_raw = 0
    rows_processed = 0
    rows_dropped = 0

    try:
        create_tables()  # ensure tables exist

        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

        df_raw = pd.read_csv(CSV_PATH, dtype=str)
        rows_raw = len(df_raw)
        print(f"Loaded {rows_raw} rows from CSV")

        # 2. Load raw data
        df_raw['loaded_at'] = run_started
        df_raw.to_sql('raw_data', engine, if_exists='append', index=False, method='multi')

        # Get inserted raw_ids (simple but approximate for small datasets)
        with engine.connect() as conn:
            result = conn.execute(text(
                "SELECT id FROM raw_data ORDER BY id DESC LIMIT :limit"
            ), {"limit": rows_raw})
            raw_ids = [row[0] for row in result.fetchall()][::-1]  # reverse to match insert order

        # 3. Transform / Clean
        df = df_raw.copy()
        df['order_date'] = pd.to_datetime(df['order_date'], errors='coerce')
        df['quantity'] = pd.to_numeric(df['quantity'], errors='coerce')
        df['price'] = pd.to_numeric(df['price'], errors='coerce')
        df['total_amount'] = df['quantity'] * df['price']

        df_clean = df.dropna(subset=['order_id', 'order_date', 'quantity', 'price'])
        df_clean = df_clean[df_clean['quantity'] > 0]
        df_clean = df_clean[df_clean['price'] >= 0]

        df_clean['processed_at'] = datetime.now()
        df_clean['raw_id'] = raw_ids[:len(df_clean)]
        df_clean['is_valid'] = True

        rows_processed = len(df_clean)
        rows_dropped = rows_raw - rows_processed
        print(f"After cleaning: {rows_processed} rows ({rows_dropped} dropped)")

        # 4. Load processed data
        columns_to_save = [
            'raw_id', 'processed_at', 'order_id', 'customer_id', 'order_date',
            'product', 'category', 'quantity', 'price', 'total_amount',
            'status', 'country', 'is_valid'
        ]
        existing_cols = [c for c in columns_to_save if c in df_clean.columns]
        df_clean[existing_cols].to_sql('processed_data', engine, if_exists='append', index=False, method='multi')

        # 5. Log successful run
        duration = round(time.time() - start_time, 2)
        with engine.connect() as conn:
            conn.execute(text("""
                INSERT INTO model_results 
                (run_started, run_ended, duration_seconds, rows_raw, rows_processed, rows_dropped, status, error_message)
                VALUES (:start, NOW(), :dur, :raw, :proc, :drop, :stat, :err)
            """), {
                "start": run_started,
                "dur": duration,
                "raw": rows_raw,
                "proc": rows_processed,
                "drop": rows_dropped,
                "stat": status,
                "err": error_msg
            })
            conn.commit()

        print("ETL completed successfully!")

    except Exception as e:
        status = "ERROR"
        error_msg = str(e)
        duration = round(time.time() - start_time, 2)

        try:
            with engine.connect() as conn:
                conn.execute(text("""
                    INSERT INTO model_results 
                    (run_started, run_ended, duration_seconds, rows_raw, rows_processed, rows_dropped, status, error_message)
                    VALUES (:start, NOW(), :dur, :raw, :proc, :drop, :stat, :err)
                """), {
                    "start": run_started,
                    "dur": duration,
                    "raw": 0,
                    "proc": 0,
                    "drop": 0,
                    "stat": status,
                    "err": error_msg
                })
                conn.commit()
        except Exception as log_err:
            print(f"Could not log error: {log_err}")

        print(f"ETL failed: {error_msg}")
        raise


if __name__ == "__main__":
    run_etl()