"""Evaluate a saved visual checkpoint once on the fixed hash-based test set."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, average_precision_score,
                             classification_report, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, roc_curve, f1_score)
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]


def host(url):
    value = (urlparse(url).hostname or "").lower()
    return value[4:] if value.startswith("www.") else value


def bucket(url):
    return int(hashlib.md5(host(url).encode()).hexdigest(), 16) % 100


def rows_for_test(data_dir):
    rows = []
    for meta in sorted(data_dir.glob("*/shot.json")):
        try:
            item = json.loads(meta.read_text(encoding="utf-8"))
            image = meta.parent / "screenshot.png"
            if item.get("ok") and image.is_file() and bucket(item["url"]) >= 85:
                rows.append({"sid": meta.parent.name, "url": item["url"],
                             "label": int(item["label"]), "path": str(image)})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return rows


class TestDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)), transforms.ToTensor(),
            transforms.Normalize([.485, .456, .406], [.229, .224, .225])])

    def __len__(self): return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        with Image.open(row["path"]) as image:
            return self.transform(image.convert("RGB")), row["label"]


def build_model(name):
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = torch.nn.Linear(model.classifier[1].in_features, 1)
    elif name == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, 1)
    elif name == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = torch.nn.Linear(model.classifier[3].in_features, 1)
    else:
        raise ValueError(f"Unknown checkpoint backbone: {name}")
    return model


def svg_plot(path, series, title, x_label, y_label, x_max=1.0, y_max=1.0):
    width, height, pad = 720, 480, 60
    colors = ["#2563eb", "#dc2626", "#059669", "#9333ea"]
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{width/2}" y="28" text-anchor="middle" font-family="sans-serif" font-size="18">{title}</text>',
             f'<path d="M {pad} {height-pad} H {width-pad} M {pad} {pad} V {height-pad}" stroke="#333" fill="none"/>',
             f'<text x="{width/2}" y="{height-12}" text-anchor="middle" font-family="sans-serif" font-size="13">{x_label}</text>',
             f'<text transform="translate(16 {height/2}) rotate(-90)" text-anchor="middle" font-family="sans-serif" font-size="13">{y_label}</text>']
    for index, (name, xs, ys) in enumerate(series):
        points = []
        for x, y in zip(xs, ys):
            sx = pad + (width - 2*pad) * float(x) / x_max
            sy = height - pad - (height - 2*pad) * float(y) / y_max
            points.append(f"{sx:.1f},{sy:.1f}")
        parts.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{colors[index%len(colors)]}" stroke-width="2.5"/>')
        parts.append(f'<text x="{width-pad-150}" y="{pad+18*index}" font-family="sans-serif" font-size="12" fill="{colors[index%len(colors)]}">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts), encoding="utf-8")


def bootstrap_ci(y, p, threshold, repetitions=2000, seed=42):
    rng = np.random.default_rng(seed)
    y, p = np.asarray(y), np.asarray(p)
    aucs, precisions, recalls = [], [], []
    for _ in range(repetitions):
        idx = rng.integers(0, len(y), len(y))
        sample_y, sample_p = y[idx], p[idx]
        if len(np.unique(sample_y)) < 2:
            continue
        pred = sample_p >= threshold
        aucs.append(roc_auc_score(sample_y, sample_p))
        precisions.append(precision_score(sample_y, pred, zero_division=0))
        recalls.append(recall_score(sample_y, pred, zero_division=0))
    def interval(values):
        return [float(v) for v in np.percentile(values, [2.5, 97.5])] if values else None
    return {"roc_auc_95pct": interval(aucs), "precision_95pct": interval(precisions),
            "recall_95pct": interval(recalls), "bootstrap_valid_resamples": len(aucs)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "collected")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "visual_model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "visual")
    args = parser.parse_args(argv)
    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=True)
    config = checkpoint.get("config", {})
    model = build_model(config.get("backbone", "efficientnet_b0"))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    rows = rows_for_test(args.data_dir)
    if not rows:
        raise SystemExit("Fixed test split is empty")
    loader = DataLoader(TestDataset(rows), batch_size=16, shuffle=False, num_workers=0)
    y, p = [], []
    with torch.no_grad():
        for images, labels in loader:
            p.extend(torch.sigmoid(model(images)).numpy().ravel().tolist())
            y.extend(labels.numpy().ravel().tolist())
    if len(set(y)) < 2:
        raise SystemExit("Fixed test split has only one class; ROC/PR metrics unavailable")
    threshold = float(checkpoint.get("threshold", .5))
    pred = (np.asarray(p) >= threshold).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    report = classification_report(y, pred, labels=[0, 1], target_names=["legitimate", "phishing"],
                                   output_dict=True, zero_division=0)
    site_groups = defaultdict(list)
    for row, prob in zip(rows, p):
        site_groups[host(row["url"])].append((row["label"], prob, row["sid"], row["url"]))
    mixed_label_hosts = [h for h, entries in site_groups.items()
                         if len({entry[0] for entry in entries}) > 1]
    site_hosts, site_y, site_p = [], [], []
    for hostname, entries in sorted(site_groups.items()):
        site_hosts.append((hostname, entries))
        site_y.append(int(round(float(np.mean([entry[0] for entry in entries])))))
        site_p.append(float(np.mean([entry[1] for entry in entries])))
    site_pred = (np.asarray(site_p) >= threshold).astype(int)
    site_cm = confusion_matrix(site_y, site_pred, labels=[0, 1])
    stn, sfp, sfn, stp = site_cm.ravel()
    website_metrics = {"n": len(site_y), "phishing": int(sum(site_y)),
                       "accuracy": accuracy_score(site_y, site_pred),
                       "precision": precision_score(site_y, site_pred, zero_division=0),
                       "recall": recall_score(site_y, site_pred, zero_division=0),
                       "f1": f1_score(site_y, site_pred, zero_division=0),
                       "roc_auc": roc_auc_score(site_y, site_p) if len(set(site_y)) == 2 else None,
                       "pr_auc": average_precision_score(site_y, site_p) if len(set(site_y)) == 2 else None,
                       "specificity": stn / max(stn + sfp, 1),
                       "false_positive_rate": sfp / max(sfp + stn, 1),
                       "false_negative_rate": sfn / max(sfn + stp, 1),
                       "confusion_matrix_TN_FP_FN_TP": site_cm.tolist(),
                       "bootstrap_uncertainty": bootstrap_ci(site_y, site_p, threshold)}
    metrics = {"n": len(y), "phishing": int(sum(y)), "distinct_websites": len(site_y),
               "mixed_label_websites": mixed_label_hosts,
               "threshold_from_grouped_oof": threshold,
               "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
               "recall": recall_score(y, pred, zero_division=0), "f1": report["phishing"]["f1-score"],
               "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
               "specificity": tn / max(tn + fp, 1), "false_positive_rate": fp / max(fp + tn, 1),
               "false_negative_rate": fn / max(fn + tp, 1), "confusion_matrix_TN_FP_FN_TP": cm.tolist(),
               "classification_report": report,
               "uncertainty": bootstrap_ci(y, p, threshold),
               "website_level_metrics": website_metrics}
    threshold_rows = []
    for t in (.2, .3, .4, .5, threshold):
        q = (np.asarray(p) >= t).astype(int)
        threshold_rows.append({"threshold": float(t), "precision": precision_score(y, q, zero_division=0),
                               "recall": recall_score(y, q, zero_division=0),
                               "f1": f1_score(y, q, zero_division=0),
                               "false_positive_rate": float(((q == 1) & (np.asarray(y) == 0)).sum() / max((np.asarray(y) == 0).sum(), 1))})
    metrics["threshold_comparison_test_report_only"] = threshold_rows
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    with (args.output_dir / "test_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["sample_id", "hostname", "url", "label", "probability", "prediction", "error"])
        for row, prob, actual, guess in zip(rows, p, y, pred):
            writer.writerow([row["sid"], host(row["url"]), row["url"], actual, prob, int(guess), "FN" if actual and not guess else "FP" if not actual and guess else ""])
    with (args.output_dir / "test_website_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["hostname", "page_count", "labels", "mean_probability", "prediction", "sample_ids"])
        for hostname, entries in site_hosts:
            prob = float(np.mean([entry[1] for entry in entries]))
            label_set = sorted({entry[0] for entry in entries})
            writer.writerow([hostname, len(entries), ",".join(map(str, label_set)), prob,
                             int(prob >= threshold), ",".join(entry[2] for entry in entries)])
    fpr, tpr, _ = roc_curve(y, p)
    prec, rec, _ = precision_recall_curve(y, p)
    svg_plot(args.output_dir / "test_roc_curve.svg", [("ROC", fpr, tpr), ("Chance", [0, 1], [0, 1])], "Fixed test ROC", "False positive rate", "True positive rate")
    svg_plot(args.output_dir / "test_pr_curve.svg", [("Precision-recall", rec, prec)], "Fixed test precision-recall", "Recall", "Precision")
    if len(set(site_y)) == 2:
        site_fpr, site_tpr, _ = roc_curve(site_y, site_p)
        site_prec, site_rec, _ = precision_recall_curve(site_y, site_p)
        svg_plot(args.output_dir / "test_website_roc_curve.svg", [("Website ROC", site_fpr, site_tpr), ("Chance", [0, 1], [0, 1])], "Fixed test ROC by website", "False positive rate", "True positive rate")
        svg_plot(args.output_dir / "test_website_pr_curve.svg", [("Website precision-recall", site_rec, site_prec)], "Fixed test precision-recall by website", "Recall", "Precision")
    history_files = sorted(args.output_dir.glob("fold_*/history.csv"))
    if history_files:
        epochs = {}
        for path in history_files:
            with path.open() as handle:
                for row in csv.DictReader(handle):
                    e = int(row["epoch"])
                    epochs.setdefault(e, {"train": [], "val": [], "train_auc": [], "val_auc": []})
                    epochs[e]["train"].append(float(row["train_loss"]))
                    epochs[e]["val"].append(float(row["val_loss"]))
                    if "train_roc_auc" in row and row["train_roc_auc"] != "nan":
                        epochs[e]["train_auc"].append(float(row["train_roc_auc"]))
                    if row["val_roc_auc"] != "nan": epochs[e]["val_auc"].append(float(row["val_roc_auc"]))
        ex = sorted(epochs)
        train = [np.mean(epochs[e]["train"]) for e in ex]
        val = [np.mean(epochs[e]["val"]) for e in ex]
        train_auc = [np.mean(epochs[e]["train_auc"]) if epochs[e]["train_auc"] else 0 for e in ex]
        val_auc = [np.mean(epochs[e]["val_auc"]) if epochs[e]["val_auc"] else 0 for e in ex]
        svg_plot(args.output_dir / "training_validation_loss.svg", [("train", ex, train), ("validation", ex, val)], "Grouped CV loss", "Epoch", "Loss", max(ex), max(max(train+val), .01))
        svg_plot(args.output_dir / "training_validation_auc.svg", [("train ROC-AUC", ex, train_auc), ("validation ROC-AUC", ex, val_auc)], "Grouped CV ROC-AUC", "Epoch", "ROC-AUC", max(ex), 1)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
