import joblib
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import confusion_matrix, recall_score

from train_html import load_split, HTML_FEATURES, RAW, MODEL_DIR

full = pd.read_csv(RAW).drop_duplicates(subset=["URL"])
X_train, y_train = load_split("train", full)
X_test, y_test = load_split("test", full)

# 1. Our saved LightGBM model
model = joblib.load(MODEL_DIR / "html_model.joblib")["model"]
pred = model.predict(X_test)

print("Confusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, pred))
print("Phishing recall:", recall_score(y_test, pred))

# 2. Which features did it use most?
importance = pd.Series(model.feature_importances_, index=HTML_FEATURES)
print("\nTop 10 features:")
print(importance.sort_values(ascending=False).head(10))

# 3. Simple baselines
for depth in [1, 3]:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    print(f"\nDecision tree, depth {depth}, test accuracy:",
          tree.score(X_test, y_test))