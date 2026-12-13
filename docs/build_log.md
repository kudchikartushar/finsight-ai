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

## 2026-12-14 — Explainer: logistic regression vs gradient boosting

**ELI5**
- **Logistic regression = one scorecard.** Each clue adds or subtracts fixed points
  (big amount +3, new merchant +2, home country -1). Total over the line → flag.
  Each clue always counts the same, whatever else is going on.
- **Gradient boosting = a team of small rules, each fixing the last one's mistakes.**
  Rule 1 makes a rough guess; rule 2 studies only what rule 1 got wrong; and so on,
  500 times. The answer is everyone's votes added up. Small rules can say
  "if X *and* Y", so the team catches combinations of clues a single scorecard can't.

**Card example:** logistic regression adds "big amount" + "overseas" separately.
Gradient boosting can learn "a $1 test charge, then a big overseas charge at 3am is
very risky". Fraud is a *pattern*, which is why v2 beat v1 (PR-AUC 0.719 → 0.878).

**PM trade-offs**

| | Logistic regression (v1) | Gradient boosting (v2) |
|---|---|---|
| Accuracy on messy patterns | Lower | Higher |
| Explainability | Easy ("amount added +3") | Harder; needs tools like SHAP |
| Data needed | Works with little | Needs more; overfits without regularisation |
| Cost / speed | Very cheap | Heavier to train and tune, still fast to score |
| Predictability | High | Can learn odd quirks unless tested carefully |
| Typical use | Baselines, credit scorecards, regulated decisions | Fraud scoring, ranking, most table data |

**Interview takeaways**
1. Build the simple baseline first; the complex model has to earn its place.
2. Choose by the cost of being wrong *and* the need to explain (credit approvals need
   reasons for customers; real-time fraud blocking favours accuracy plus an explanation layer).
3. The threshold is a business decision: v2 at 0.29 = 6 false alarms / 21 missed;
   at 0.05 = 12 false alarms / 13 missed. Missed-fraud cost vs good-customer friction.
4. Industry pattern: use both. Gradient boosting scores, simple rules and reason codes
   explain and enforce policy, humans review the grey zone.

*One-liner:* "Logistic regression is a transparent scorecard; gradient boosting is a
committee of small rules that catches combinations. Start with the scorecard, upgrade
when the data proves it, and let the business set the threshold."
