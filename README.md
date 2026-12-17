# Transaction Fraud Controls

A small project that does two things on card-transaction data:

1. **SQL control checks** (SQLite) that find rule breaks: duplicate transaction IDs, missing or non-positive amounts, amounts over a limit, and too many transactions by one account in 10 minutes. The breaks are written to one exception report (`reports/exceptions.csv`).
2. **A fraud classifier** (scikit-learn) that scores each transaction. Two models are compared with cross-validation, and the better one is scored once on a held-out test period.

Built with Claude as a coding assistant; the design choices below are mine to explain and defend.

**The data is synthetic.** `src/generate_data.py` writes the fraud patterns (large amounts, night-time, new device, country mismatch, bursts of rapid transactions) into the data itself, and also injects duplicates, missing values and negative amounts on purpose. Scores on this data say nothing about real-world fraud detection. The project shows the method, not a result you could expect on a bank's data.

## Results (seed 42, 50,746 raw rows)

SQL controls (`python src/run_controls.py`):

| Check | Rows flagged |
|---|---|
| duplicate_txn_id | 104 |
| missing_amount | 50 |
| non_positive_amount | 50 |
| over_limit (above 2,000) | 24 |
| velocity (more than 3 in 10 minutes) | 386 |

Model (`python src/model.py`, details in `reports/results.json`):

| | Value |
|---|---|
| Rows after cleaning | 50,594 (fraud rate 2.59%) |
| Train / test | first 75% of the timeline / last 25% (12,649 rows, 310 fraud) |
| Cross-validated average precision, logistic regression | 0.900 |
| Cross-validated average precision, random forest | 0.848 |
| Test average precision (logistic regression) | 0.891 |
| Test precision / recall / F1 at the chosen threshold (0.97) | 0.914 / 0.758 / 0.829 |

## Design choices

- **Time-based split.** The model trains on the earlier part of the timeline and is tested on the later part, as a real fraud model would be used.
- **Grouped cross-validation.** Folds are grouped by account, because fraud bursts happen on one account. A burst split across training and validation folds would leak.
- **Scaler and encoder inside the pipeline.** They are fitted on training folds only (checked by a test).
- **Accuracy is not used.** About 2.6% of rows are fraud, so a model that says "not fraud" every time is 97% accurate. The project uses average precision, precision and recall instead.
- **The threshold comes from training data only.** It is picked from cross-validated training predictions and then applied to the test period once.
- **Class weights** (`balanced`) handle the imbalance. No oversampling is used.

## Limits

- Synthetic data: real fraud is rarer, changes over time and is harder to separate.
- The 10-minute velocity feature also appears in the control checks. In a real system the model would need features that are available at scoring time.
- No hyperparameter search and no probability calibration.
- Controls and thresholds (2,000 limit, 3 transactions per 10 minutes) are picked for this data, not taken from any bank policy.

## Run it

```bash
pip install -r requirements.txt
python src/generate_data.py      # writes data/transactions.csv
python src/run_controls.py       # writes reports/exceptions.csv
python src/model.py              # prints metrics as JSON
python -m pytest                 # 12 tests
```

Run the commands from the project folder.

## Files

- `src/generate_data.py` creates the synthetic transactions.
- `src/control_checks.py` holds the SQL checks and the velocity feature.
- `src/model.py` cleans the data, builds features, compares models and evaluates.
- `src/run_controls.py` runs the checks and writes the exception report.
- `tests/test_project.py` has 12 tests (hand-built cases for each check, cleaning, threshold, no-leakage scaler, and a small end-to-end run).
