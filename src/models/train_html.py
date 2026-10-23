from pathlib import Path

import pandas as pd
import joblib
from lightgbm import LGBMClassifier
from sklearn.metrics import classification_report, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
SPLITS = ROOT / "data" / "splits"
MODEL_DIR = ROOT / "models"

HTML_FEATURES = [
    "LineOfCode", "LargestLineLength", "HasTitle", "HasFavicon",
    "HasDescription", "Robots", "IsResponsive",
    "HasExternalFormSubmit", "HasSubmitButton", "HasHiddenFields",
    "HasPasswordField", "NoOfPopup", "NoOfiFrame",
    "NoOfURLRedirect", "NoOfSelfRedirect",
    "NoOfImage", "NoOfCSS", "NoOfJS",
    "NoOfSelfRef", "NoOfEmptyRef", "NoOfExternalRef",
    "Bank", "Pay", "Crypto", "HasSocialNet", "HasCopyrightInfo",
]

def load_split(name, full):
    split = pd.read_csv(SPLITS / f"{name}.csv", usecols=["URL", "label"])
    merged = split.merge(full[["URL"] + HTML_FEATURES], on="URL", how="left")
    X = merged[HTML_FEATURES]
    y = merged["label"]
    return X, y

def main():
    full = pd.read_csv(RAW).drop_duplicates(subset=["URL"])

    X_train, y_train = load_split("train", full)
    X_val, y_val = load_split("validation", full)
    X_test, y_test = load_split("test", full)

    print("Train rows:", len(X_train), "Test rows:", len(X_test))
    print("Missing values in train:", int(X_train.isna().sum().sum()))

    model = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                           random_state=42, verbose=-1)
    model.fit(X_train, y_train)

    print("Train accuracy:", model.score(X_train, y_train))
    print("Test accuracy:", model.score(X_test, y_test))
    print("Validation ROC-AUC:",
          roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))

    pred = model.predict(X_test)
    print(classification_report(y_test, pred,
          target_names=["Legitimate", "Phishing"]))

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": HTML_FEATURES},
                MODEL_DIR / "html_model.joblib")

if __name__ == "__main__":
    main()