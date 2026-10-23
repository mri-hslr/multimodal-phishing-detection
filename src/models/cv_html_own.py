from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[2]
df = pd.read_csv(ROOT / "data" / "html_features_own.csv")
FEATURES = [c for c in df.columns if c not in ("url", "domain", "label")]

X, y, groups = df[FEATURES], df["label"], df["domain"]
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)

results = {"baseline": [], "lightgbm": []}
oof = np.zeros(len(df))  # out-of-fold probability for every page

for tr, te in cv.split(X, y, groups):
    models = {
        "baseline": DecisionTreeClassifier(max_depth=1, random_state=42),
        "lightgbm": LGBMClassifier(n_estimators=200, learning_rate=0.05,
                                   num_leaves=15, min_child_samples=5,
                                   class_weight="balanced",
                                   random_state=42, verbose=-1),
    }
    for name, m in models.items():
        m.fit(X.iloc[tr], y.iloc[tr])
        p = m.predict(X.iloc[te])
        results[name].append((
            (p == y.iloc[te]).mean(),
            precision_score(y.iloc[te], p, zero_division=0),
            recall_score(y.iloc[te], p, zero_division=0),
        ))
        if name == "lightgbm":
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]

for name, r in results.items():
    r = pd.DataFrame(r, columns=["accuracy", "precision", "recall"])
    print(f"\n{name}")
    print(r.round(3))
    print("mean:", r.mean().round(3).to_dict())
    print("std :", r.std().round(3).to_dict())

print("\nLightGBM threshold table (all pages, out-of-fold):")
for t in [0.5, 0.4, 0.3, 0.2]:
    p = (oof >= t).astype(int)
    print(f"  threshold {t}: precision {precision_score(y, p, zero_division=0):.2f}, "
          f"recall {recall_score(y, p):.2f}")