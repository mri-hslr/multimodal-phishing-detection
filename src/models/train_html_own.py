from pathlib import Path

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "data" / "html_features_own.csv")

FEATURES = [c for c in df.columns if c not in ("url", "domain", "label")]

gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
tr_idx, te_idx = next(gss.split(df, df["label"], groups=df["domain"]))
train, test = df.iloc[tr_idx], df.iloc[te_idx]
print("Train:", len(train), "Test:", len(test))
print("Test label counts:\n", test["label"].value_counts())

X_tr, y_tr = train[FEATURES], train["label"]
X_te, y_te = test[FEATURES], test["label"]

# Baseline: one single rule
base = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X_tr, y_tr)
print("\nBaseline (depth-1 tree) test accuracy:", base.score(X_te, y_te))

# Main model. class_weight="balanced" = a missed phishing page costs more
model = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                       min_child_samples=5, class_weight="balanced",
                       random_state=42, verbose=-1)
model.fit(X_tr, y_tr)

prob = model.predict_proba(X_te)[:, 1]
pred = (prob >= 0.5).astype(int)
print("LightGBM train accuracy:", model.score(X_tr, y_tr))
print("LightGBM test accuracy:", model.score(X_te, y_te))
print("ROC-AUC:", roc_auc_score(y_te, prob))
print("Confusion matrix [[TN, FP], [FN, TP]]:\n", confusion_matrix(y_te, pred))
print(classification_report(y_te, pred, target_names=["Legitimate", "Phishing"]))

# What happens if we lower the "phishing" cut-off?
print("Threshold table (test set):")
for t in [0.5, 0.4, 0.3, 0.2]:
    p = (prob >= t).astype(int)
    print(f"  threshold {t}: precision {precision_score(y_te, p, zero_division=0):.2f}, "
          f"recall {recall_score(y_te, p):.2f}")

imp = pd.Series(model.feature_importances_, index=FEATURES)
print("\nTop 10 features:\n", imp.sort_values(ascending=False).head(10))

(ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": model, "features": FEATURES},
            ROOT / "models" / "html_model.joblib")
print("Saved models/html_model.joblib")