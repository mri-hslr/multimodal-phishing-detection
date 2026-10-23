import json
import sys
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from features.html_features import extract_html_features

OUT = ROOT / "data" / "collected"
rows = []
for mf in OUT.glob("*/meta.json"):
    m = json.loads(mf.read_text())
    if not m.get("good") or "label" not in m:
        continue
    html = (mf.parent / "raw.html").read_text(encoding="utf-8", errors="ignore")
    f = extract_html_features(html, m["final_url"])
    f["url"] = m["url"]
    f["domain"] = urlparse(m["url"]).hostname
    f["label"] = int(m["label"])
    rows.append(f)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "data" / "html_features_own.csv", index=False)
print(df["label"].value_counts())
print("Saved", len(df), "rows")