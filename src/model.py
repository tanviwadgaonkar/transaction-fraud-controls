"""Train and evaluate fraud classifiers on the synthetic transactions.

Steps: drop rows the controls reject (duplicates, missing or non-positive
amounts), build features, compare two models with stratified 5-fold
cross-validation on the training period (folds grouped by account, so bursts
on one account never sit in both a training and a validation fold), choose a
decision threshold from cross-validated training predictions only, then score
the last 25% of the timeline (the test period) once.
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from control_checks import velocity_feature
from generate_data import generate

NUMERIC = ["log_amount", "hour", "is_night", "device_new", "country_mismatch", "txn_count_10m"]
CATEGORICAL = ["merchant_category", "channel"]
SEED = 42


def clean(df):
    """Remove rows that fail the basic data-quality controls."""
    df = df.drop_duplicates(subset="txn_id", keep="first")
    df = df[df["amount"].notna() & (df["amount"] > 0)]
    return df.reset_index(drop=True)


def build_features(df):
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])
    out["hour"] = ts.dt.hour
    out["is_night"] = ((out["hour"] <= 4) | (out["hour"] == 23)).astype(int)
    out["log_amount"] = np.log1p(out["amount"])
    out["txn_count_10m"] = velocity_feature(out)
    return out


def make_pipeline(estimator):
    """Scaling and encoding live inside the pipeline, so they are fitted on training folds only."""
    pre = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("prep", pre), ("model", estimator)])


def best_f1_threshold(y_true, scores):
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.argmax(f1))])


def run(n=50_000, seed=SEED):
    raw = generate(n=n, seed=seed)
    df = build_features(clean(raw))
    df = df.sort_values("timestamp").reset_index(drop=True)
    cut = int(len(df) * 0.75)                      # train on the past, test on the future
    X = df[NUMERIC + CATEGORICAL]
    y = df["is_fraud"]
    groups = df["account_id"]
    X_train, X_test = X.iloc[:cut], X.iloc[cut:]
    y_train, y_test = y.iloc[:cut], y.iloc[cut:]
    g_train = groups.iloc[:cut]

    models = {
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(n_estimators=200, class_weight="balanced_subsample", min_samples_leaf=3, random_state=seed, n_jobs=2),
    }
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    cv_ap = {}
    for name, est in models.items():
        scores = cross_val_score(make_pipeline(est), X_train, y_train, cv=cv, groups=g_train, scoring="average_precision")
        cv_ap[name] = float(scores.mean())
    best = max(cv_ap, key=cv_ap.get)

    pipe = make_pipeline(models[best])
    cv_scores = cross_val_predict(pipe, X_train, y_train, cv=cv, groups=g_train, method="predict_proba")[:, 1]
    threshold = best_f1_threshold(y_train, cv_scores)

    pipe.fit(X_train, y_train)
    test_scores = pipe.predict_proba(X_test)[:, 1]
    pred = (test_scores >= threshold).astype(int)
    result = {
        "rows_raw": int(len(raw)),
        "rows_after_cleaning": int(len(df)),
        "fraud_rate_after_cleaning": round(float(y.mean()), 4),
        "train_rows": int(len(y_train)),
        "cv_average_precision": {k: round(v, 3) for k, v in cv_ap.items()},
        "best_model": best,
        "threshold": round(threshold, 3),
        "test_average_precision": round(float(average_precision_score(y_test, test_scores)), 3),
        "test_precision": round(float(precision_score(y_test, pred)), 3),
        "test_recall": round(float(recall_score(y_test, pred)), 3),
        "test_f1": round(float(f1_score(y_test, pred)), 3),
        "test_rows": int(len(y_test)),
        "test_fraud_rows": int(y_test.sum()),
    }
    return result


if __name__ == "__main__":
    res = run()
    json.dump(res, sys.stdout, indent=2)
    print()
