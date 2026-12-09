import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src" / "models"))
from models.train_html import HTML_FEATURES as PHI_HTML_FEATURES  # noqa: E402

RAW = ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
SPLITS = ROOT / "data" / "splits"
OWN_CSV = ROOT / "data" / "html_features_own.csv"
URL_CACHE = ROOT / "data" / "url_features_phiusiil.csv"
MODEL_DIR = ROOT / "models"
URL_MODEL_PATH = MODEL_DIR / "url_model_xgb_17features.joblib"
PHI_HTML_MODEL = MODEL_DIR / "html_model_phiusiil.joblib"
GATE_PHI = MODEL_DIR / "adaptive_gate_phiusiil.joblib"
GATE_OWN = MODEL_DIR / "adaptive_gate_own.joblib"

CLIP = 8.0          # logits are clipped to [-8, 8] (p between 0.0003 and 0.9997)
AUG_FRAC = 0.2      # share of gate-training rows duplicated with a blank page
GATE_FEATURES = ["url_conf", "html_conf", "disagree", "log_html_size",
                 "has_title", "blank_page"]


# ----------------------------------------------------------------- helpers
def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.clip(np.log(p / (1 - p)), -CLIP, CLIP)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _url_module():

    try:
        import predict_url
    except FileNotFoundError:
        real_load = joblib.load
        joblib.load = lambda *a, **k: real_load(URL_MODEL_PATH)
        try:
            import predict_url
        finally:
            joblib.load = real_load
    return predict_url


# -------------------------------------------------------------- the gate
def gate_inputs(l_u, l_h, size, has_title):
    return np.column_stack([
        np.abs(l_u) / CLIP,                              # url_conf
        np.abs(l_h) / CLIP,                              # html_conf
        (np.sign(l_u) != np.sign(l_h)).astype(float),    # disagree
        np.log1p(np.maximum(size, 0)) / 10.0,            # log_html_size
        np.asarray(has_title, dtype=float),              # has_title
        (np.asarray(size) <= 0).astype(float),           # blank_page
    ])


def combine(l_u, l_h, w):
    """Weighted logit average. NaN logit = modality missing -> use the other."""
    w = np.where(np.isnan(l_h), 1.0, np.where(np.isnan(l_u), 0.0, w))
    f = w * np.nan_to_num(l_u) + (1 - w) * np.nan_to_num(l_h)
    return np.where(np.isnan(l_u) & np.isnan(l_h), np.nan, f), w


class AdaptiveGate:
    """w = sigmoid(theta . standardised(z) + b): weight given to the URL expert."""

    def __init__(self, l2=1e-3):
        self.l2 = l2
        self.theta = None

    def _design(self, z):
        Z = (np.nan_to_num(z) - self.mu) / self.sd
        return np.column_stack([Z, np.ones(len(Z))])

    def weight(self, z):
        return sigmoid(self._design(z) @ self.theta)

    def fit(self, l_u, l_h, z, y):
        self.mu = z.mean(axis=0)
        self.sd = np.maximum(z.std(axis=0), 1e-3)
        Z = self._design(z)
        d = l_u - l_h
        n = len(y)

        def loss(theta):
            w = sigmoid(Z @ theta)
            f = w * l_u + (1 - w) * l_h
            nll = np.mean(y * np.logaddexp(0, -f) + (1 - y) * np.logaddexp(0, f))
            reg = self.l2 * np.sum(theta[:-1] ** 2)
            grad = Z.T @ ((sigmoid(f) - y) * d * w * (1 - w)) / n
            grad[:-1] += 2 * self.l2 * theta[:-1]
            return nll + reg, grad

        res = minimize(loss, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B")
        self.theta = res.x
        return self

    def fuse(self, l_u, l_h, z):
        return combine(l_u, l_h, self.weight(z))

    def save(self, path, meta=None):
        joblib.dump({"theta": self.theta, "mu": self.mu, "sd": self.sd,
                     "l2": self.l2, "features": GATE_FEATURES, "clip": CLIP,
                     "meta": meta or {}}, path)

    @classmethod
    def load(cls, path):
        b = joblib.load(path)
        g = cls(b["l2"])
        g.theta, g.mu, g.sd = b["theta"], b["mu"], b["sd"]
        return g


# ------------------------------------------------- expert scores / scenarios
class Scores:
    """Expert logits for a set of rows. html[scenario] = {l_h, size, title}.
    Scenarios: clean | blank (empty page) | partial (half the HTML features
    lost) | missing (page could not be fetched)."""

    def __init__(self, y, l_u, html):
        self.y, self.l_u, self.html = np.asarray(y), np.asarray(l_u), html

    @staticmethod
    def concat(parts):
        return Scores(
            np.concatenate([p.y for p in parts]),
            np.concatenate([p.l_u for p in parts]),
            {s: {k: np.concatenate([p.html[s][k] for p in parts])
                 for k in parts[0].html[s]} for s in parts[0].html})


def html_scenarios(model, X, size_col, title_col, seed):
    rng = np.random.default_rng(seed)
    out = {}

    def add(name, Xs):
        out[name] = {"l_h": logit(model.predict_proba(Xs)[:, 1]),
                     "size": Xs[size_col].to_numpy(float),
                     "title": Xs[title_col].to_numpy(float)}

    add("clean", X)
    add("blank", X * 0)
    add("partial", X * (rng.random(X.shape) >= 0.5))
    n = len(X)
    out["missing"] = {"l_h": np.full(n, np.nan), "size": np.zeros(n),
                      "title": np.zeros(n)}
    return out


# ------------------------------------------------------- fit / predict / eval
def fit_gate(S, seed=0, l2=1e-3):
    """Train the gate on clean rows + a random 20% of rows with a blank page
    (so it learns to stop trusting an empty/blocked page). Also finds the best
    single fixed weight, as a static baseline."""
    rng = np.random.default_rng(seed)
    k = rng.random(len(S.y)) < AUG_FRAC
    c, b = S.html["clean"], S.html["blank"]
    y = np.concatenate([S.y, S.y[k]]).astype(float)
    l_u = np.concatenate([S.l_u, S.l_u[k]])
    l_h = np.concatenate([c["l_h"], b["l_h"][k]])
    size = np.concatenate([c["size"], b["size"][k]])
    title = np.concatenate([c["title"], b["title"][k]])
    gate = AdaptiveGate(l2).fit(l_u, l_h, gate_inputs(l_u, l_h, size, title), y)

    ws = np.linspace(0, 1, 21)
    yc = S.y.astype(float)
    ll = []
    for w in ws:
        f = w * S.l_u + (1 - w) * c["l_h"]
        ll.append(np.mean(yc * np.logaddexp(0, -f) + (1 - yc) * np.logaddexp(0, f)))
    return gate, float(ws[int(np.argmin(ll))])


def predict_all(S, gate, w_static):
    """-> {scenario: {system: probability array}} (+ '_w' = gate weight on URL)."""
    out = {}
    for sc, h in S.html.items():
        z = gate_inputs(S.l_u, h["l_h"], h["size"], h["title"])
        f_gate, w = gate.fuse(S.l_u, h["l_h"], z)
        out[sc] = {
            "URL only": sigmoid(S.l_u),
            "HTML only": sigmoid(h["l_h"]),
            "Static 50/50": sigmoid(combine(S.l_u, h["l_h"], 0.5)[0]),
            "Static tuned": sigmoid(combine(S.l_u, h["l_h"], w_static)[0]),
            "Adaptive gate": sigmoid(f_gate),
            "_w": w,
        }
    return out


def metrics(y, p, thr=0.5):
    ok = ~np.isnan(p)
    if not ok.any():
        return None
    y, p = y[ok], p[ok]
    pred = (p >= thr).astype(int)
    return {"AUC": roc_auc_score(y, p), "Acc": accuracy_score(y, pred),
            "Prec": precision_score(y, pred, zero_division=0),
            "Recall": recall_score(y, pred, zero_division=0),
            "F1": f1_score(y, pred, zero_division=0),
            "Missed phish": int(((pred == 0) & (y == 1)).sum()),
            "False alarms": int(((pred == 1) & (y == 0)).sum())}


def report(y, preds, url_thr, title, w_static):
    print(f"\n=== {title} (n={len(y)}, static tuned w={w_static:.2f}) ===")
    notes = {"clean": "both modalities fine",
             "blank": "HTML is an empty page (gate was trained for this)",
             "partial": "half of the HTML features lost (gate NOT trained for this)",
             "missing": "page could not be fetched -> URL only"}
    for sc in ["clean", "blank", "partial", "missing"]:
        rows = {}
        for name, p in preds[sc].items():
            if name == "_w":
                continue
            if name == "URL only":
                # the saved URL model has its own tuned threshold (0.86), the
                # fused systems use 0.5 -> show both so the comparison is fair
                rows["URL only @0.5"] = metrics(y, p, 0.5)
                if url_thr != 0.5:
                    rows[f"URL only @{url_thr:.2f} (saved)"] = metrics(y, p, url_thr)
                continue
            m = metrics(y, p, 0.5)
            if m:
                rows[name] = m
        print(f"\n[{sc}] {notes[sc]}")
        print(pd.DataFrame(rows).T.round(4).to_string())
        w = preds[sc]["_w"]
        if sc != "missing":
            print(f"  gate weight on URL: mean {w.mean():.3f} "
                  f"(legit {w[y == 0].mean():.3f} | phishing {w[y == 1].mean():.3f})")


# --------------------------------------------------------------- PhiUSIIL
def phiusiil_url_features(urls, uf):
    """PhiUSIIL's own URL columns are NOT what the saved URL model was trained
    on (they differ for URL letters, TLD length, special chars), so features
    are recomputed from the URL string with predict_url.extract_features."""
    if URL_CACHE.exists():
        t = pd.read_csv(URL_CACHE)
        if set(urls) <= set(t["URL"]):
            return t
    ex = _url_module().extract_features
    print(f"Extracting URL features for {len(urls):,} URLs (cached afterwards)...")
    t = pd.DataFrame([ex(u) for u in urls])[uf]
    t.insert(0, "URL", list(urls))
    t.to_csv(URL_CACHE, index=False)
    return t


def run_phiusiil(retrain_html=False):
    bundle = joblib.load(URL_MODEL_PATH)
    url_model, UF, url_thr = bundle["model"], bundle["features"], float(bundle["threshold"])

    splits = {n: pd.read_csv(SPLITS / f"{n}.csv", usecols=["URL", "label"])
              for n in ("train", "validation", "test")}  # label: 1 = phishing
    raw = pd.read_csv(RAW).drop_duplicates(subset=["URL"])
    urls = pd.concat([s["URL"] for s in splits.values()]).unique()
    uft = phiusiil_url_features(urls, UF)
    data = {}
    for n, s in splits.items():
        data[n] = (s.merge(raw[["URL"] + PHI_HTML_FEATURES], on="URL", how="left")
                    .merge(uft, on="URL", how="left"))

    # HTML expert for PhiUSIIL features (same settings as train_html.py, but
    # saved under a new name so models/html_model.joblib is untouched)
    if PHI_HTML_MODEL.exists() and not retrain_html:
        html_model = joblib.load(PHI_HTML_MODEL)["model"]
    else:
        tr = data["train"]
        html_model = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                    random_state=42, verbose=-1)
        html_model.fit(tr[PHI_HTML_FEATURES], tr["label"])
        joblib.dump({"model": html_model, "features": PHI_HTML_FEATURES}, PHI_HTML_MODEL)
        print("Saved", PHI_HTML_MODEL.name)

    def scores(name, seed):
        d = data[name]
        l_u = logit(url_model.predict_proba(d[UF])[:, 1])
        return Scores(d["label"].to_numpy(), l_u,
                      html_scenarios(html_model, d[PHI_HTML_FEATURES],
                                     "LineOfCode", "HasTitle", seed))

    S_val, S_test = scores("validation", 1), scores("test", 2)
    # the gate is trained on the validation split: neither expert's weights
    # were fitted on it (the URL model used it only for early stopping)
    gate, w_static = fit_gate(S_val)
    gate.save(GATE_PHI, meta={"dataset": "phiusiil", "static_w": w_static})
    print("Gate weights:", dict(zip(GATE_FEATURES + ["bias"], gate.theta.round(3))))
    report(S_test.y, predict_all(S_test, gate, w_static), url_thr,
           "PhiUSIIL test split (gate trained on validation split)", w_static)


# ------------------------------------------------------- own collection
def run_own():
    if not OWN_CSV.exists():
        sys.exit(f"{OWN_CSV} not found. Build it with src/data/fetch_urls.py -> "
                 "batch_collect.py -> build_dataset.py first.")
    df = pd.read_csv(OWN_CSV)
    feats = [c for c in df.columns if c not in ("url", "domain", "label")]
    bundle = joblib.load(URL_MODEL_PATH)
    UF = bundle["features"]
    ex = _url_module().extract_features
    Xu = pd.DataFrame([ex(u) for u in df["url"]])[UF]
    l_u = logit(bundle["model"].predict_proba(Xu)[:, 1])
    y = df["label"].to_numpy()

    # HTML expert: out-of-fold predictions (grouped by domain, like cv_html_own.py)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for i, (tr, te) in enumerate(cv.split(df[feats], y, df["domain"])):
        m = LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                           min_child_samples=5, class_weight="balanced",
                           random_state=42, verbose=-1)
        m.fit(df[feats].iloc[tr], y[tr])
        folds.append(Scores(y[te], l_u[te],
                            html_scenarios(m, df[feats].iloc[te], "HtmlLength",
                                           "HasTitle", i)))

    # nested evaluation: the gate for fold k is trained on the other folds only
    pooled, w_list = [], []
    for k in range(len(folds)):
        gate, w_s = fit_gate(Scores.concat([f for j, f in enumerate(folds) if j != k]))
        pooled.append(predict_all(folds[k], gate, w_s))
        w_list.append(w_s)
    merged = {sc: {n: np.concatenate([p[sc][n] for p in pooled]) for n in pooled[0][sc]}
              for sc in pooled[0]}
    y_all = np.concatenate([f.y for f in folds])
    report(y_all, merged, 0.5, "Own collection, 5-fold grouped CV (nested gate)",
           float(np.mean(w_list)))

    # final gate on all out-of-fold rows -> used at live prediction time
    gate, w_s = fit_gate(Scores.concat(folds))
    gate.save(GATE_OWN, meta={"dataset": "own", "static_w": w_s, "html_features": feats})
    print("\nSaved", GATE_OWN.name, "| weights:",
          dict(zip(GATE_FEATURES + ["bias"], gate.theta.round(3))))


# ------------------------------------------------------- live prediction
def fuse_probabilities(p_url, p_html, html_size=None, has_title=None,
                       gate_path=GATE_OWN):
    """Fuse the two experts' phishing probabilities for ONE page.
    p_html=None (or p_url=None) means that modality is unavailable.
    html_size = HtmlLength of the page (0 if empty); has_title = 0/1."""
    gate = AdaptiveGate.load(gate_path)
    l_u = np.array([np.nan if p_url is None else logit(p_url)])
    l_h = np.array([np.nan if p_html is None else logit(p_html)])
    z = gate_inputs(l_u, l_h, np.array([html_size or 0.0]), np.array([has_title or 0.0]))
    f, w = gate.fuse(l_u, l_h, z)
    p = float(sigmoid(f[0])) if not np.isnan(f[0]) else None
    return {"phishing_probability": None if p is None else round(p, 4),
            "verdict": None if p is None else ("PHISHING" if p >= 0.5 else "LEGITIMATE"),
            "url_weight": round(float(w[0]), 3), "html_weight": round(1 - float(w[0]), 3),
            "modalities": [n for n, v in (("url", p_url), ("html", p_html)) if v is not None]}


def predict_fused(url, gate_path=GATE_OWN):
    """End-to-end: URL expert + HTML expert (fetches the page) + gate."""
    from predict_html import predict as predict_html
    pu = float(_url_module().predict_url(url)["phishing_probability"])
    r = predict_html(url)
    if "error" in r:                       # page unreachable -> URL only
        out = fuse_probabilities(pu, None, gate_path=gate_path)
    else:
        f = r["features"]
        out = fuse_probabilities(pu, r["phishing_probability"], f["HtmlLength"],
                                 f["HasTitle"], gate_path)
    out.update({"url": url, "url_probability": pu,
                "html_probability": r.get("phishing_probability")})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["phiusiil", "own", "both"])
    ap.add_argument("--url", help="run the full fused prediction on one URL")
    ap.add_argument("--retrain-html", action="store_true",
                    help="retrain the PhiUSIIL HTML expert even if a saved copy exists")
    a = ap.parse_args()
    if a.url:
        for k, v in predict_fused(a.url).items():
            print(f"{k}: {v}")
    elif a.dataset:
        if a.dataset in ("phiusiil", "both"):
            run_phiusiil(a.retrain_html)
        if a.dataset in ("own", "both"):
            run_own()
    else:
        ap.print_help()
