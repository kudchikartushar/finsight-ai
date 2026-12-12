"""
v2 fraud model: gradient boosting + a deliberately chosen alert threshold.

Plain-English summary
- v1 (logistic regression) draws one straight "fraud line" through the data.
- v2 (gradient boosting) builds hundreds of small decision trees, each one
  fixing the mistakes of the ones before. It can learn rules like
  "big amount AND unusual pattern X AND late at night" that a straight line can't.
- The threshold is the score above which we raise an alert. v1 used a default
  of 0.5. v2 picks it on a separate "practice" set, so the final test stays honest.

Run from the project folder:  .venv/bin/python models/train_v2.py
"""
import json

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/raw/creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

# Same 80/20 split and seed as v1, so both models face the exact same test set.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

# Carve a "practice" (validation) set out of the training data.
# We choose the alert threshold here, never on the test set.
X_fit, X_val, y_fit, y_val = train_test_split(
    X_train, y_train, test_size=0.25, stratify=y_train, random_state=42)


def summarise(name, y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "model": name,
        "threshold": round(float(threshold), 3),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 3),
        "fraud_caught": int(tp),
        "fraud_missed": int(fn),
        "false_alarms": int(fp),
        "alerts_that_are_fraud": round(tp / (tp + fp), 3) if tp + fp else 0.0,
    }


# ---- v1 baseline, retrained exactly as before, for a side-by-side ----
scaler = StandardScaler().fit(X_train)
v1 = LogisticRegression(max_iter=1000, class_weight="balanced")
v1.fit(scaler.transform(X_train), y_train)
v1_probs = v1.predict_proba(scaler.transform(X_test))[:, 1]

# ---- v2 gradient boosting ----
# Lesson learned: with only ~300 fraud examples to learn from, unbraked
# boosting over-reacts to individual frauds and its scores go haywire
# (PR-AUC ~0.43-0.56 in our first tries). "l2_regularization" is the brake:
# it stops any single tree from making extreme corrections.
# We try a few brake strengths and keep whichever scores best on the
# PRACTICE set. The test set is still untouched at this point.
settings_to_try = [
    {"l2_regularization": 1.0, "min_samples_leaf": 20},
    {"l2_regularization": 5.0, "min_samples_leaf": 20},
    {"l2_regularization": 1.0, "min_samples_leaf": 100},
]
best_score, v2, best_settings = -1, None, None
for settings in settings_to_try:
    candidate = HistGradientBoostingClassifier(
        max_iter=500,          # 500 small trees
        learning_rate=0.05,    # each tree makes a small correction
        early_stopping=False,  # early stopping quit after ~11 trees: far too soon
        random_state=42,
        **settings,
    ).fit(X_fit, y_fit)
    score = average_precision_score(y_val, candidate.predict_proba(X_val)[:, 1])
    print(f"Practice-set PR-AUC with {settings}: {score:.3f}")
    if score > best_score:
        best_score, v2, best_settings = score, candidate, settings
print(f"Chosen settings: {best_settings}\n")

# Choose the threshold that best balances "catch fraud" vs "don't annoy
# customers" (highest F1 score) on the practice set.
val_probs = v2.predict_proba(X_val)[:, 1]
candidates = [i / 100 for i in range(1, 100)]
best_threshold = max(candidates, key=lambda t: f1_score(y_val, val_probs >= t))

v2_probs = v2.predict_proba(X_test)[:, 1]

results = [
    summarise("v1 logistic regression (default 0.5)", y_test, v1_probs, 0.5),
    summarise("v2 gradient boosting (default 0.5)", y_test, v2_probs, 0.5),
    summarise("v2 gradient boosting (chosen threshold)", y_test, v2_probs, best_threshold),
]
print(pd.DataFrame(results).to_string(index=False))

# The trade-off menu: what different thresholds would mean on the test set.
print("\nThreshold trade-off for v2 (test set):")
menu = [summarise("v2", y_test, v2_probs, t) for t in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)]
print(pd.DataFrame(menu).drop(columns=["model", "pr_auc"]).to_string(index=False))

# Save the model and its threshold together, so the agent can use them later.
joblib.dump({"model": v2, "threshold": best_threshold, "features": list(X.columns)},
            "models/fraud_model_v2.joblib")
with open("models/v2_results.json", "w") as f:
    json.dump({"results": results, "threshold_menu": menu}, f, indent=2)
print("\nSaved models/fraud_model_v2.joblib and models/v2_results.json")
