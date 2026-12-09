import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import adaptive_fusion as af  # noqa: E402
from adaptive_fusion import Scores, combine, html_scenarios, logit, sigmoid  # noqa: E402

STATIC_PHI = af.MODEL_DIR / "static_fusion_phiusiil.joblib"
STATIC_OWN = af.MODEL_DIR / "static_fusion_own.joblib"


# ------------------------------------------------------------ the fuser
class StaticFusion:
    def __init__(self, w=0.5, mode="logit"):
        assert mode in ("logit", "prob")
        self.w, self.mode = float(w), mode

    def predict(self, l_u, l_h):
        """Phishing probability from the two experts' logits (NaN = missing)."""
        if self.mode == "logit":
            return sigmoid(combine(l_u, l_h, self.w)[0])
        p_u, p_h = sigmoid(l_u), sigmoid(l_h)
        w = np.where(np.isnan(p_h), 1.0, np.where(np.isnan(p_u), 0.0, self.w))
        p = w * np.nan_to_num(p_u) + (1 - w) * np.nan_to_num(p_h)
        return np.where(np.isnan(p_u) & np.isnan(p_h), np.nan, p)

    def fit(self, S):
        """Pick the single best weight on clean rows (grid over 0..1)."""
        y = S.y.astype(float)
        best, best_loss = 0.5, np.inf
        for w in np.linspace(0, 1, 21):
            p = np.clip(StaticFusion(w, self.mode).predict(S.l_u, S.html["clean"]["l_h"]),
                        1e-6, 1 - 1e-6)
            loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
            if loss < best_loss:
                best, best_loss = float(w), loss
        self.w = best
        return self

    def save(self, path, meta=None):
        joblib.dump({"w": self.w, "mode": self.mode, "meta": meta or {}}, path)

    @classmethod
    def load(cls, path):
        b = joblib.load(path)
        return cls(b["w"], b["mode"])


# ------------------------------------------------------------ evaluation
def predict_systems(S, tuned):
    half = StaticFusion(0.5, tuned.mode)
    return {sc: {"URL only": sigmoid(S.l_u),
                 "HTML only": sigmoid(h["l_h"]),
                 "Static 50/50": half.predict(S.l_u, h["l_h"]),
                 "Static tuned": tuned.predict(S.l_u, h["l_h"])}
            for sc, h in S.html.items()}


def report(y, preds, url_thr, title, tuned_name):
    print(f"\n=== {title} (n={len(y)}) ===")
    notes = {"clean": "both modalities fine",
             "blank": "HTML is an empty page",
             "partial": "half of the HTML features lost",
             "missing": "page could not be fetched -> URL only"}
    for sc in ["clean", "blank", "partial", "missing"]:
        rows = {}
        for name, p in preds[sc].items():
            if name == "URL only":
                rows["URL only @0.5"] = af.metrics(y, p, 0.5)
                if url_thr != 0.5:
                    rows[f"URL only @{url_thr:.2f} (saved)"] = af.metrics(y, p, url_thr)
                continue
            m = af.metrics(y, p, 0.5)
            if m:
                rows[tuned_name if name == "Static tuned" else name] = m
        print(f"\n[{sc}] {notes[sc]}")
        print(pd.DataFrame(rows).T.round(4).to_string())


# ------------------------------------------------------------ PhiUSIIL
def run_phiusiil(mode):
    bundle = joblib.load(af.URL_MODEL_PATH)
    url_model, UF, url_thr = bundle["model"], bundle["features"], float(bundle["threshold"])
    splits = {n: pd.read_csv(af.SPLITS / f"{n}.csv", usecols=["URL", "label"])
              for n in ("train", "validation", "test")}  # label: 1 = phishing
    raw = pd.read_csv(af.RAW).drop_duplicates(subset=["URL"])
    uft = af.phiusiil_url_features(pd.concat([s["URL"] for s in splits.values()]).unique(), UF)
    data = {n: s.merge(raw[["URL"] + af.PHI_HTML_FEATURES], on="URL", how="left")
                .merge(uft, on="URL", how="left") for n, s in splits.items()}

    if af.PHI_HTML_MODEL.exists():
        html_model = joblib.load(af.PHI_HTML_MODEL)["model"]
    else:   # same expert adaptive_fusion.py trains
        tr = data["train"]
        html_model = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                    random_state=42, verbose=-1)
        html_model.fit(tr[af.PHI_HTML_FEATURES], tr["label"])
        joblib.dump({"model": html_model, "features": af.PHI_HTML_FEATURES}, af.PHI_HTML_MODEL)

    def scores(name, seed):   # same seeds as adaptive_fusion.py -> identical rows/scenarios
        d = data[name]
        return Scores(d["label"].to_numpy(), logit(url_model.predict_proba(d[UF])[:, 1]),
                      html_scenarios(html_model, d[af.PHI_HTML_FEATURES],
                                     "LineOfCode", "HasTitle", seed))

    S_val, S_test = scores("validation", 1), scores("test", 2)
    tuned = StaticFusion(mode=mode).fit(S_val)
    tuned.save(STATIC_PHI, meta={"dataset": "phiusiil"})
    report(S_test.y, predict_systems(S_test, tuned), url_thr,
           f"PhiUSIIL test split, static fusion ({mode} mode, weight tuned on validation)",
           f"Static tuned (w={tuned.w:.2f})")


# ------------------------------------------------------------ own data
def run_own(mode):
    if not af.OWN_CSV.exists():
        sys.exit(f"{af.OWN_CSV} not found. Build it with src/data/fetch_urls.py -> "
                 "batch_collect.py -> build_dataset.py first.")
    df = pd.read_csv(af.OWN_CSV)
    feats = [c for c in df.columns if c not in ("url", "domain", "label")]
    bundle = joblib.load(af.URL_MODEL_PATH)
    ex = af._url_module().extract_features
    Xu = pd.DataFrame([ex(u) for u in df["url"]])[bundle["features"]]
    l_u = logit(bundle["model"].predict_proba(Xu)[:, 1])
    y = df["label"].to_numpy()

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for i, (tr, te) in enumerate(cv.split(df[feats], y, df["domain"])):
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                           min_child_samples=5, class_weight="balanced",
                           random_state=42, verbose=-1).fit(df[feats].iloc[tr], y[tr])
        folds.append(Scores(y[te], l_u[te], html_scenarios(
            m, df[feats].iloc[te], "HtmlLength", "HasTitle", i)))

    pooled, ws = [], []
    for k in range(len(folds)):   # weight for fold k is tuned on the other folds only
        t = StaticFusion(mode=mode).fit(Scores.concat([f for j, f in enumerate(folds) if j != k]))
        pooled.append(predict_systems(folds[k], StaticFusion(t.w, mode)))
        ws.append(t.w)
    merged = {sc: {name: np.concatenate([p[sc][name] for p in pooled]) for name in pooled[0][sc]}
              for sc in pooled[0]}
    report(np.concatenate([f.y for f in folds]), merged, 0.5,
           f"Own collection, 5-fold grouped CV, static fusion ({mode} mode)",
           f"Static tuned (mean w={np.mean(ws):.2f})")

    final = StaticFusion(mode=mode).fit(Scores.concat(folds))
    final.save(STATIC_OWN, meta={"dataset": "own"})
    print(f"\nSaved {STATIC_OWN.name} | w on URL = {final.w:.2f}")


# ------------------------------------------------------------ live use
def fuse_probabilities(p_url, p_html, path=STATIC_OWN):
    """Fuse ONE page's two phishing probabilities. None = modality unavailable."""
    f = StaticFusion.load(path)
    l_u = np.array([np.nan if p_url is None else logit(p_url)])
    l_h = np.array([np.nan if p_html is None else logit(p_html)])
    p = f.predict(l_u, l_h)[0]
    ok = not np.isnan(p)
    return {"phishing_probability": round(float(p), 4) if ok else None,
            "verdict": ("PHISHING" if p >= 0.5 else "LEGITIMATE") if ok else None,
            "url_weight": f.w if p_html is not None else 1.0,
            "modalities": [n for n, v in (("url", p_url), ("html", p_html)) if v is not None]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["phiusiil", "own", "both"], required=True)
    ap.add_argument("--mode", choices=["logit", "prob"], default="logit",
                    help="average the logits (default) or the probabilities")
    a = ap.parse_args()
    if a.dataset in ("phiusiil", "both"):
        run_phiusiil(a.mode)
    if a.dataset in ("own", "both"):
        run_own(a.mode)
