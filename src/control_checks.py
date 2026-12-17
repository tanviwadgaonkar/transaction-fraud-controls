"""Rule-based control checks run in SQL (SQLite) on the transactions table.

Each check returns the rows that break a rule, with the check name, so the
results can be written to one exception report. These are controls, not a
model: they are exact, explainable and easy to audit.
"""
import sqlite3

import pandas as pd

AMOUNT_LIMIT = 2_000.0      # single-transaction limit used for the limit check
VELOCITY_WINDOW_S = 600     # 10-minute window
VELOCITY_MAX = 3            # more than this many transactions in the window is flagged

CHECKS = {
    "duplicate_txn_id": """
        SELECT txn_id, account_id, timestamp, amount
        FROM transactions
        WHERE txn_id IN (SELECT txn_id FROM transactions GROUP BY txn_id HAVING COUNT(*) > 1)
    """,
    "missing_amount": """
        SELECT txn_id, account_id, timestamp, amount
        FROM transactions WHERE amount IS NULL
    """,
    "non_positive_amount": """
        SELECT txn_id, account_id, timestamp, amount
        FROM transactions WHERE amount IS NOT NULL AND amount <= 0
    """,
    "over_limit": f"""
        SELECT txn_id, account_id, timestamp, amount
        FROM transactions WHERE amount > {AMOUNT_LIMIT}
    """,
    "velocity": f"""
        SELECT txn_id, account_id, timestamp, amount FROM (
            SELECT txn_id, account_id, timestamp, amount,
                   COUNT(*) OVER (
                       PARTITION BY account_id
                       ORDER BY CAST(strftime('%s', timestamp) AS INTEGER)
                       RANGE BETWEEN {VELOCITY_WINDOW_S} PRECEDING AND CURRENT ROW
                   ) AS n_in_window
            FROM transactions
        ) WHERE n_in_window > {VELOCITY_MAX}
    """,
}


def load(df, conn=None):
    """Load a transactions DataFrame into an in-memory SQLite table."""
    conn = conn or sqlite3.connect(":memory:")
    out = df.copy()
    out["timestamp"] = pd.to_datetime(out["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_sql("transactions", conn, index=False, if_exists="replace")
    return conn


def run_checks(df):
    """Return one DataFrame of exceptions: check_name, txn_id, account_id, timestamp, amount."""
    conn = load(df)
    frames = []
    for name, sql in CHECKS.items():
        res = pd.read_sql_query(sql, conn)
        res.insert(0, "check_name", name)
        frames.append(res)
    conn.close()
    return pd.concat(frames, ignore_index=True)


def velocity_feature(df):
    """Transactions by the same account in the preceding 10 minutes (including the current one)."""
    conn = load(df)
    sql = f"""
        SELECT rowid AS row_id,
               COUNT(*) OVER (
                   PARTITION BY account_id
                   ORDER BY CAST(strftime('%s', timestamp) AS INTEGER)
                   RANGE BETWEEN {VELOCITY_WINDOW_S} PRECEDING AND CURRENT ROW
               ) AS txn_count_10m
        FROM transactions
    """
    res = pd.read_sql_query(sql, conn).sort_values("row_id")
    conn.close()
    return res["txn_count_10m"].to_numpy()
