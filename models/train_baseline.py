import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, average_precision_score

df = pd.read_csv("data/raw/creditcard.csv")
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

scaler = StandardScaler().fit(X_train)
model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(scaler.transform(X_train), y_train)

probs = model.predict_proba(scaler.transform(X_test))[:, 1]
preds = (probs >= 0.5).astype(int)

print("Confusion matrix [[legit OK, false alarm], [missed fraud, caught fraud]]:")
print(confusion_matrix(y_test, preds))
print(classification_report(y_test, preds, digits=3))
print("PR-AUC: %.3f" % average_precision_score(y_test, probs))
