import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from control_checks import run_checks, velocity_feature  # noqa: E402
from generate_data import generate  # noqa: E402
from model import NUMERIC, CATEGORICAL, best_f1_threshold, clean, make_pipeline, run  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402


def small_frame():
    """Hand-built transactions: each row is there to trigger (or not trigger) one check."""
    rows = [
        # txn_id, account, timestamp, amount
        (1, 10, "2026-01-01 10:00:00", 50.0),      # normal
        (2, 10, "2026-01-01 12:00:00", 60.0),      # normal
        (3, 11, "2026-01-01 10:00:00", None),      # missing amount
        (4, 11, "2026-01-01 11:00:00", -20.0),     # negative amount
        (5, 12, "2026-01-01 10:00:00", 5000.0),    # over limit
        (6, 13, "2026-01-01 10:00:00", 10.0),      # velocity burst: 5 transactions in 4 minutes
        (7, 13, "2026-01-01 10:01:00", 10.0),
        (8, 13, "2026-01-01 10:02:00", 10.0),
        (9, 13, "2026-01-01 10:03:00", 10.0),
        (10, 13, "2026-01-01 10:04:00", 10.0),
        (1, 10, "2026-01-01 10:00:00", 50.0),      # duplicate of txn 1
    ]
    df = pd.DataFrame(rows, columns=["txn_id", "account_id", "timestamp", "amount"])
    df["merchant_category"] = "grocery"
    df["channel"] = "pos"
    df["device_new"] = 0
    df["country_mismatch"] = 0
    df["is_fraud"] = 0
    return df


def ids(exceptions, check):
    return sorted(exceptions.loc[exceptions["check_name"] == check, "txn_id"].tolist())


def test_generate_is_reproducible():
    a = generate(n=2000, seed=7)
    b = generate(n=2000, seed=7)
    pd.testing.assert_frame_equal(a, b)


def test_generate_has_fraud_and_injected_issues():
    df = generate(n=5000, seed=1)
    assert df["is_fraud"].sum() > 0
    assert df["amount"].isna().sum() > 0
    assert (df["amount"] < 0).sum() > 0
    assert df["txn_id"].duplicated().sum() > 0


def test_duplicate_check_finds_both_copies():
    assert ids(run_checks(small_frame()), "duplicate_txn_id") == [1, 1]


def test_missing_and_non_positive_amount_checks():
    exc = run_checks(small_frame())
    assert ids(exc, "missing_amount") == [3]
    assert ids(exc, "non_positive_amount") == [4]


def test_over_limit_check():
    assert ids(run_checks(small_frame()), "over_limit") == [5]


def test_velocity_check_flags_fourth_and_fifth_transaction_only():
    # More than 3 transactions in 10 minutes: the 4th and 5th of the burst.
    assert ids(run_checks(small_frame()), "velocity") == [9, 10]


def test_velocity_feature_counts_previous_ten_minutes():
    counts = velocity_feature(small_frame())
    assert counts[5:10].tolist() == [1, 2, 3, 4, 5]
    assert counts[1] == 1   # a lone transaction counts itself only


def test_clean_removes_bad_rows_but_keeps_good_ones():
    cleaned = clean(small_frame())
    assert sorted(cleaned["txn_id"].tolist()) == [1, 2, 5, 6, 7, 8, 9, 10]


def test_best_f1_threshold_separates_a_clean_case():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = best_f1_threshold(y, scores)
    assert 0.3 < t <= 0.7


def test_scaler_is_fitted_on_training_data_only():
    train = pd.DataFrame({c: [0.0, 1.0, 2.0, 3.0] for c in NUMERIC})
    train["merchant_category"] = "grocery"
    train["channel"] = "pos"
    test = train.copy()
    test[NUMERIC] = test[NUMERIC] + 100.0
    pipe = make_pipeline(LogisticRegression())
    pipe.fit(train, [0, 1, 0, 1])
    scaler = pipe.named_steps["prep"].named_transformers_["num"]
    assert np.allclose(scaler.mean_, train[NUMERIC].mean().to_numpy())
    pipe.predict_proba(test)  # scoring new data must not refit the scaler
    assert np.allclose(scaler.mean_, train[NUMERIC].mean().to_numpy())


def test_feature_lists_have_no_label_column():
    assert "is_fraud" not in NUMERIC + CATEGORICAL


@pytest.mark.slow
def test_full_run_on_small_data_returns_valid_metrics():
    res = run(n=6000, seed=3)
    for key in ["test_precision", "test_recall", "test_f1", "test_average_precision"]:
        assert 0.0 <= res[key] <= 1.0
    assert res["rows_after_cleaning"] < res["rows_raw"]
    assert res["best_model"] in {"logistic_regression", "random_forest"}
