"""Generate a synthetic card-transaction dataset.

The data is synthetic: fraud patterns (large amounts, night-time, new device,
country mismatch, bursts of rapid transactions) are written in by this script,
so model scores on it say nothing about real-world fraud detection.
A few data-quality problems (duplicates, missing values, negative amounts) are
injected on purpose so the control checks have something to find.
"""
import numpy as np
import pandas as pd

CATEGORIES = ["grocery", "fuel", "travel", "electronics", "dining", "online_services"]
CHANNELS = ["pos", "online", "atm"]


def generate(n=50_000, fraud_rate=0.012, n_accounts=2_000, seed=42, inject_quality_issues=True):
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-01-01")
    is_fraud = rng.random(n) < fraud_rate

    account_id = rng.integers(1, n_accounts + 1, n)
    seconds = rng.integers(0, 30 * 24 * 3600, n)
    hours = (seconds // 3600) % 24

    # Fraud skews to night hours; legitimate transactions skew to daytime.
    night_hours = rng.choice([0, 1, 2, 3, 4, 23], size=n)
    hours = np.where(is_fraud & (rng.random(n) < 0.6), night_hours, hours)
    seconds = (seconds // 86400) * 86400 + hours * 3600 + rng.integers(0, 3600, n)

    amount = np.where(
        is_fraud,
        rng.lognormal(mean=5.6, sigma=0.9, size=n),
        rng.lognormal(mean=3.6, sigma=0.9, size=n),
    ).round(2)

    device_new = (rng.random(n) < np.where(is_fraud, 0.35, 0.03)).astype(int)
    country_mismatch = (rng.random(n) < np.where(is_fraud, 0.30, 0.02)).astype(int)
    channel = np.where(
        is_fraud,
        rng.choice(CHANNELS, size=n, p=[0.15, 0.75, 0.10]),
        rng.choice(CHANNELS, size=n, p=[0.55, 0.30, 0.15]),
    )
    category = rng.choice(CATEGORIES, size=n)

    df = pd.DataFrame(
        {
            "txn_id": np.arange(1, n + 1),
            "account_id": account_id,
            "timestamp": start + pd.to_timedelta(seconds, unit="s"),
            "amount": amount,
            "merchant_category": category,
            "channel": channel,
            "device_new": device_new,
            "country_mismatch": country_mismatch,
            "is_fraud": is_fraud.astype(int),
        }
    )

    # Fraud bursts: some fraudulent accounts get several extra fraud
    # transactions within a few minutes of an existing fraud transaction.
    fraud_rows = df[df["is_fraud"] == 1]
    burst_src = fraud_rows.sample(frac=0.25, random_state=seed)
    extra = []
    next_id = n + 1
    for _, row in burst_src.iterrows():
        for k in range(rng.integers(3, 7)):
            new = row.copy()
            new["txn_id"] = next_id
            next_id += 1
            new["timestamp"] = row["timestamp"] + pd.Timedelta(seconds=int(rng.integers(20, 480)))
            new["amount"] = round(float(row["amount"]) * float(rng.uniform(0.5, 1.2)), 2)
            extra.append(new)
    if extra:
        df = pd.concat([df, pd.DataFrame(extra)], ignore_index=True)

    df = df.sort_values("timestamp").reset_index(drop=True)

    if inject_quality_issues:
        m = len(df)
        idx = rng.choice(m, size=max(5, int(0.003 * m)), replace=False)
        third = len(idx) // 3
        df.loc[idx[:third], "amount"] = np.nan          # missing amount
        df.loc[idx[third : 2 * third], "amount"] = -df.loc[idx[third : 2 * third], "amount"].abs()  # negative amount
        dup = df.loc[idx[2 * third :]].copy()           # duplicated rows (same txn_id)
        df = pd.concat([df, dup], ignore_index=True).sort_values("timestamp").reset_index(drop=True)

    return df


if __name__ == "__main__":
    out = generate()
    out.to_csv("data/transactions.csv", index=False)
    print(f"wrote {len(out)} rows, fraud rows: {int(out['is_fraud'].sum())}")
