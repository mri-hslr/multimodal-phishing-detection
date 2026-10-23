import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.collect_webpage import collect, OUT
from features.html_features import extract_html_features


def predict(url):
    meta = collect(url)
    if not meta["ok"]:
        return {"url": url, "error": meta["error"]}

    html = (OUT / meta["id"] / "raw.html").read_text(encoding="utf-8")
    feats = extract_html_features(html, meta["final_url"])

    saved = joblib.load(ROOT / "models" / "html_model.joblib")
    X = pd.DataFrame([feats])[saved["features"]]
    p = float(saved["model"].predict_proba(X)[0, 1])

    return {"url": url, "phishing_probability": round(p, 4),
            "verdict": "PHISHING" if p >= 0.5 else "LEGITIMATE",
            "features": feats}


if __name__ == "__main__":
    r = predict(sys.argv[1])
    for k, v in r.items():
        print(f"{k}: {v}")