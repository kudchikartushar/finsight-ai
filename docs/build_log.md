# Build log

## 2026-12-10
- Project folder, virtual environment and starter files created.

## 2026-12-12 — Fraud model v1 (baseline)
- Logistic regression (one straight "fraud line"), `models/train_baseline.py`.
- Test set: 56,962 transactions, 98 frauds. Caught 90, missed 8, **1,386 false alarms**.
  Only 6% of alerts were real fraud (~15 good customers bothered per fraud caught).
- PR-AUC 0.719. PR-AUC is the headline metric, because fraud is under 0.2% of
  transactions, so "accuracy" is meaningless (calling everything legit gets 99.8%).

## 2026-12-12 — Fraud model v2 (gradient boosting)
- `models/train_v2.py`. Same test set as v1, so the comparison is fair.
- Split the training data again: 60% to learn from, 20% as a "practice" set for
  choosing settings and the alert threshold. The test set is only used at the end.
- **What went wrong first:** out-of-the-box gradient boosting scored *worse* than v1
  (PR-AUC 0.43–0.56). With only ~300 fraud examples it over-reacted to individual
  frauds. Early stopping also quit after 11 trees. Fix: add regularisation (a brake
  on extreme corrections) and train the full 500 trees. Picked the brake strength
  (l2 = 5) on the practice set.
- **Result: PR-AUC 0.878 (v1: 0.719).**
- At the chosen threshold of 0.29 (best F1 on the practice set): caught 77, missed 21,
  **6 false alarms**. 93% of alerts are real fraud (v1: 6%).
- Trade-off: v2 misses more fraud than v1 (21 vs 8) but raises 230x fewer false alarms.
  A lower threshold (0.05) catches 85 with 12 false alarms. Where to set it is a
  business decision (cost of a missed fraud vs cost of a declined good customer).
- Saved: `models/fraud_model_v2.joblib` (model, threshold and feature list together)
  and `models/v2_results.json`.
