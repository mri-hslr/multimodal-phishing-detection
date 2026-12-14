"""Grouped cross-validation trainer for webpage screenshot phishing classification.

The MD5 website holdout (bucket >= 85) is never loaded by this training script.
Use evaluate_visual.py once, after choosing settings, for the final test report.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import torch
from PIL import Image, ImageFilter
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[2]


def host_for(url):
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def website_bucket(url):
    return int(hashlib.md5(host_for(url).encode()).hexdigest(), 16) % 100


def load_rows(data_dir):
    rows = []
    for metadata in sorted(data_dir.glob("*/shot.json")):
        try:
            item = json.loads(metadata.read_text(encoding="utf-8"))
            image_path = metadata.parent / "screenshot.png"
            if not item.get("ok") or not image_path.is_file():
                continue
            with Image.open(image_path) as image:
                image.verify()
            rows.append({"path": str(image_path), "label": int(item["label"]),
                         "url": item["url"], "host": host_for(item["url"]),
                         "sid": metadata.parent.name,
                         "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest()})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return rows


class MildBlur:
    def __call__(self, image):
        if random.random() < .12:
            return image.filter(ImageFilter.GaussianBlur(radius=random.uniform(.1, .45)))
        return image


class MildCompression:
    def __call__(self, image):
        if random.random() >= .15:
            return image
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=random.randint(82, 96))
        buffer.seek(0)
        with Image.open(buffer) as compressed:
            return compressed.convert("RGB")


class ScreenshotDataset(Dataset):
    def __init__(self, rows, transform):
        self.rows, self.transform = rows, transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row["path"]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(row["label"], dtype=torch.float32)


def make_transforms(augmentation):
    norm = transforms.Normalize([.485, .456, .406], [.229, .224, .225])
    common = [transforms.Resize((224, 224))]
    if augmentation == "baseline":
        aug = [transforms.ColorJitter(.2, .2, .2)]
    elif augmentation == "mild":
        aug = [transforms.RandomAffine(degrees=0, translate=(.02, .02), scale=(.97, 1.03)),
               transforms.ColorJitter(.12, .12, .08), MildBlur(), MildCompression()]
    else:
        aug = []
    train = transforms.Compose(common + aug + [transforms.ToTensor(), norm])
    evaluate = transforms.Compose(common + [transforms.ToTensor(), norm])
    return train, evaluate


def make_model(backbone, pretrained=True):
    if backbone == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
        head, backbone, tail = model.classifier, model.features, model.features[6:]
    elif backbone == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, 1)
        head = model.fc
        backbone = nn.Sequential(model.conv1, model.bn1, model.relu,
                                 model.maxpool, model.layer1, model.layer2,
                                 model.layer3, model.layer4)
        tail = model.layer4
    elif backbone == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v3_small(weights=weights)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
        head, backbone, tail = model.classifier, model.features, model.features[-3:]
    else:
        raise ValueError(f"Unsupported backbone: {backbone}")
    return model, head, backbone, tail


class FocalLoss(nn.Module):
    def __init__(self, alpha, gamma=2.0):
        super().__init__()
        self.alpha, self.gamma = alpha, gamma

    def forward(self, logits, targets):
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = torch.where(targets == 1, probs, 1 - probs)
        alpha_t = torch.where(targets == 1, self.alpha, 1 - self.alpha)
        return (alpha_t * (1 - pt).pow(self.gamma) * bce).mean()


def build_loss(name, labels, device):
    positives = sum(labels)
    negatives = len(labels) - positives
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted":
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor([negatives / max(positives, 1)], device=device))
    return FocalLoss(negatives / max(len(labels), 1)).to(device)


def score_model(model, loader, device, criterion=None):
    model.eval()
    labels, scores, losses = [], [], []
    with torch.no_grad():
        for images, target in loader:
            images, target = images.to(device), target.to(device).view(-1, 1)
            logits = model(images)
            scores.extend(torch.sigmoid(logits).cpu().numpy().ravel().tolist())
            labels.extend(target.cpu().numpy().ravel().astype(int).tolist())
            if criterion is not None:
                losses.append(float(criterion(logits, target).item()))
    return labels, scores, float(np.mean(losses)) if losses else float("nan")


def fit_fold(train_rows, val_rows, args, device, fold_dir=None):
    train_tf, eval_tf = make_transforms(args.augmentation)
    train_ds = ScreenshotDataset(train_rows, train_tf)
    train_eval_ds = ScreenshotDataset(train_rows, eval_tf)
    val_ds = ScreenshotDataset(val_rows, eval_tf)
    sampler = None
    if args.sampler == "weighted":
        counts = Counter(row["label"] for row in train_rows)
        sample_weights = [1.0 / counts[row["label"]] for row in train_rows]
        sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=sampler is None, sampler=sampler, num_workers=0)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model, head, backbone, tail = make_model(args.backbone)
    model = model.to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    labels = [row["label"] for row in train_rows]
    criterion = build_loss(args.loss, labels, device)
    max_epochs = args.epochs
    unfreeze_module = backbone if args.unfreeze_scope == "all" else tail
    if args.unfreeze_scope == "none":
        unfreeze_epoch = max_epochs + 1
    else:
        unfreeze_epoch = args.unfreeze_epoch
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr)
    history = []
    best_auc, best_loss, best_epoch, best_state = -1.0, float("inf"), 0, None
    stale = 0
    for epoch in range(1, max_epochs + 1):
        if epoch == unfreeze_epoch:
            for parameter in unfreeze_module.parameters():
                parameter.requires_grad = True
            model.train()
            backbone.eval()
            tail.train()
            optimizer = torch.optim.AdamW([
                {"params": [p for p in unfreeze_module.parameters() if p.requires_grad], "lr": args.backbone_lr},
                {"params": head.parameters(), "lr": args.head_lr},
            ])
        model.train()
        if epoch < unfreeze_epoch:
            backbone.eval()
        else:
            if args.unfreeze_scope == "all":
                backbone.train()
            else:
                backbone.eval()
                tail.train()
        running = []
        for images, target in train_loader:
            images, target = images.to(device), target.to(device).view(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), target)
            loss.backward()
            optimizer.step()
            running.append(float(loss.item()))
        train_y, train_p, _ = score_model(model, train_eval_loader, device, criterion)
        train_auc = roc_auc_score(train_y, train_p) if len(set(train_y)) == 2 else float("nan")
        val_y, val_p, val_loss = score_model(model, val_loader, device, criterion)
        auc = roc_auc_score(val_y, val_p) if len(set(val_y)) == 2 else float("nan")
        history.append({"epoch": epoch, "train_loss": float(np.mean(running)),
                        "val_loss": val_loss, "train_roc_auc": train_auc,
                        "val_roc_auc": auc})
        metric = auc if np.isfinite(auc) else -val_loss
        improved = metric > best_auc if np.isfinite(auc) else val_loss < best_loss
        if improved:
            best_auc = metric if np.isfinite(auc) else best_auc
            best_loss = val_loss
            best_epoch = epoch
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    y, p, _ = score_model(model, val_loader, device)
    val_auc = roc_auc_score(y, p) if len(set(y)) == 2 else float("nan")
    if fold_dir:
        fold_dir.mkdir(parents=True, exist_ok=True)
        with (fold_dir / "history.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=history[0].keys())
            writer.writeheader(); writer.writerows(history)
    del model
    return y, p, best_epoch, val_auc, history, best_state


def binary_metrics(labels, scores, threshold):
    prediction = (np.asarray(scores) >= threshold).astype(int)
    cm = confusion_matrix(labels, prediction, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {"accuracy": float(accuracy_score(labels, prediction)),
            "precision": float(precision_score(labels, prediction, zero_division=0)),
            "recall": float(recall_score(labels, prediction, zero_division=0)),
            "f1": float(f1_score(labels, prediction, zero_division=0)),
            "specificity": float(tn / max(tn + fp, 1)),
            "false_positive_rate": float(fp / max(fp + tn, 1)),
            "false_negative_rate": float(fn / max(fn + tp, 1)),
            "confusion_matrix_TN_FP_FN_TP": cm.tolist()}


def threshold_from_oof(labels, scores):
    candidates = np.unique(np.r_[np.arange(.10, .91, .02), .5])
    # Favor recall while requiring usable precision and a bounded false-positive rate.
    options = []
    table = []
    for threshold in candidates:
        metrics = binary_metrics(labels, scores, float(threshold))
        table.append({"threshold": float(threshold), **metrics})
        if metrics["precision"] >= .50 and metrics["false_positive_rate"] <= .20:
            options.append((metrics["recall"], metrics["precision"], float(threshold)))
    selected = max(options)[2] if options else .5
    return selected, table


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "collected")
    parser.add_argument("--model-path", type=Path, default=ROOT / "models" / "visual_model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "visual")
    parser.add_argument("--backbone", choices=["efficientnet_b0", "resnet50", "mobilenet_v3_small"], default="efficientnet_b0")
    parser.add_argument("--loss", choices=["bce", "weighted", "focal"], default="weighted")
    parser.add_argument("--sampler", choices=["none", "weighted"], default="none")
    parser.add_argument("--augmentation", choices=["baseline", "mild", "none"], default="mild")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--unfreeze-epoch", type=int, default=4)
    parser.add_argument("--unfreeze-scope", choices=["upper", "all", "none"], default="upper")
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rows = load_rows(args.data_dir)
    # Keep the existing hash-based test partition immutable. Exact screenshot copies
    # spanning development and test are removed from development, and grouped in CV.
    fixed = {"train": [], "val": [], "test": []}
    for row in rows:
        bucket = website_bucket(row["url"])
        fixed["train" if bucket < 70 else "val" if bucket < 85 else "test"].append(row)
    test_shas = {row["sha256"] for row in fixed["test"]}
    development = [row for name in ("train", "val") for row in fixed[name]
                   if row["sha256"] not in test_shas]
    print("Fixed hash partition (phishing / total):", {k: (sum(r['label'] for r in v), len(v)) for k, v in fixed.items()})
    print(f"Development records after cross-test exact-duplicate exclusion: {len(development)}")
    if len(development) < 10 or len({r["label"] for r in development}) < 2:
        raise SystemExit("Not enough two-class development data for grouped cross-validation")
    counts = Counter(row["label"] for row in development)
    folds = min(args.folds, counts[0], counts[1])
    if folds < 2:
        raise SystemExit("Grouped CV needs at least two records from each class")
    parent = list(range(len(development)))
    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index
    def union(left, right):
        parent[find(left)] = find(right)
    seen = {}
    for index, row in enumerate(development):
        for key in ("host", "sha256"):
            value = row[key]
            if value in seen:
                union(index, seen[value])
            else:
                seen[value] = index
    groups = [find(index) for index in range(len(development))]
    y = np.asarray([row["label"] for row in development])
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=args.seed)
    oof_y, oof_p, oof_records, chosen_epochs, fold_metrics = [], [], [], [], []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for fold, (train_idx, val_idx) in enumerate(splitter.split(np.zeros(len(y)), y, groups), 1):
        train_rows = [development[i] for i in train_idx]
        val_rows = [development[i] for i in val_idx]
        if len({r['label'] for r in train_rows}) < 2 or len({r['label'] for r in val_rows}) < 2:
            print(f"Skipping fold {fold}: one class missing")
            continue
        print(f"fold={fold}/{folds} train={len(train_rows)} train_phishing={sum(r['label'] for r in train_rows)} val={len(val_rows)} val_phishing={sum(r['label'] for r in val_rows)}")
        seed = args.seed + fold
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        fold_started = time.perf_counter()
        yy, pp, best_epoch, auc, history, _ = fit_fold(train_rows, val_rows, args, device,
                                                       args.output_dir / f"fold_{fold}")
        oof_y.extend(yy); oof_p.extend(pp); chosen_epochs.append(best_epoch)
        oof_records.extend((development[i]["sid"], development[i]["host"], label, probability, fold)
                           for i, label, probability in zip(val_idx, yy, pp))
        fold_seconds = time.perf_counter() - fold_started
        best_history = next((h for h in history if h["epoch"] == best_epoch), history[-1])
        fold_metrics.append({"fold": fold, "roc_auc": auc, "best_epoch": best_epoch,
                             "n": len(yy), "phishing_pages": int(sum(yy)),
                             "phishing_hosts": len({development[i]["host"] for i in val_idx if development[i]["label"] == 1}),
                             "legitimate_hosts": len({development[i]["host"] for i in val_idx if development[i]["label"] == 0}),
                             "train_loss_at_best_epoch": best_history["train_loss"],
                             "validation_loss_at_best_epoch": best_history["val_loss"],
                             "training_seconds": fold_seconds})
        print(f"fold={fold} val_roc_auc={auc:.4f} best_epoch={best_epoch} seconds={fold_seconds:.1f}")
    if len(set(oof_y)) < 2:
        raise SystemExit("Grouped CV produced no valid two-class out-of-fold predictions")
    site_oof = {}
    for _, hostname, label, probability, fold_id in oof_records:
        site_oof.setdefault(hostname, {"labels": set(), "scores": [], "fold": fold_id})
        site_oof[hostname]["labels"].add(label)
        site_oof[hostname]["scores"].append(probability)
    site_oof_y = [int(round(float(np.mean(list(v["labels"])))) ) for v in site_oof.values()]
    site_oof_p = [float(np.mean(v["scores"])) for v in site_oof.values()]
    threshold, threshold_table = threshold_from_oof(site_oof_y, site_oof_p)
    pooled = {"page_level_roc_auc": roc_auc_score(oof_y, oof_p),
              "page_level_pr_auc": average_precision_score(oof_y, oof_p),
              "page_level_at_website_threshold": binary_metrics(oof_y, oof_p, threshold),
              "website_level_roc_auc": roc_auc_score(site_oof_y, site_oof_p),
              "website_level_pr_auc": average_precision_score(site_oof_y, site_oof_p),
              "website_level_at_selected_threshold": binary_metrics(site_oof_y, site_oof_p, threshold)}
    for fold_result in fold_metrics:
        f = fold_result["fold"]
        page_records = [r for r in oof_records if r[4] == f]
        fold_y = [r[2] for r in page_records]
        fold_p = [r[3] for r in page_records]
        fold_hosts = sorted({r[1] for r in page_records})
        fold_site_y = [int(round(float(np.mean(list(site_oof[h]["labels"])))) ) for h in fold_hosts]
        fold_site_p = [float(np.mean(site_oof[h]["scores"])) for h in fold_hosts]
        fold_result["page_level_at_selected_threshold"] = binary_metrics(fold_y, fold_p, threshold)
        fold_result["website_level_at_selected_threshold"] = binary_metrics(fold_site_y, fold_site_p, threshold)
        fold_result["website_roc_auc"] = roc_auc_score(fold_site_y, fold_site_p) if len(set(fold_site_y)) == 2 else None
        fold_result["website_pr_auc"] = average_precision_score(fold_site_y, fold_site_p) if len(set(fold_site_y)) == 2 else None
    (args.output_dir / "cv_summary.json").write_text(json.dumps({
        "config": {"backbone": args.backbone, "pretrained": "ImageNet",
                   "loss": args.loss, "sampler": args.sampler,
                   "augmentation": args.augmentation, "folds": folds,
                   "seed": args.seed, "batch_size": args.batch_size,
                   "head_lr": args.head_lr, "backbone_lr": args.backbone_lr,
                   "early_stopping_patience": args.patience,
                   "unfreeze_epoch": args.unfreeze_epoch,
                   "unfreeze_scope": args.unfreeze_scope},
        "folds": fold_metrics, "pooled_oof": pooled,
        "oof_threshold": threshold, "oof_threshold_table": threshold_table,
        "threshold_policy": "website-level grouped OOF; maximize recall subject to precision >= 0.50 and false-positive rate <= 0.20"}, indent=2))
    with (args.output_dir / "oof_predictions.csv").open("w", newline="") as handle:
        writer = csv.writer(handle); writer.writerow(["sample_id", "hostname", "label", "probability", "fold"])
        writer.writerows(oof_records)
    # Final model uses only development data; the epoch count comes from CV.
    final_epochs = max(1, int(np.median(chosen_epochs)))
    train_tf, _ = make_transforms(args.augmentation)
    train_ds = ScreenshotDataset(development, train_tf)
    final_sampler = None
    if args.sampler == "weighted":
        label_counts = Counter(row["label"] for row in development)
        final_sampler = WeightedRandomSampler(
            [1.0 / label_counts[row["label"]] for row in development],
            len(development), replacement=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size,
                        shuffle=final_sampler is None, sampler=final_sampler,
                        num_workers=0)
    final_started = time.perf_counter()
    model, head, backbone, tail = make_model(args.backbone)
    model = model.to(device)
    for parameter in backbone.parameters():
        parameter.requires_grad = False
    criterion = build_loss(args.loss, [row["label"] for row in development], device)
    unfreeze_module = backbone if args.unfreeze_scope == "all" else tail
    unfreeze_at = min(args.unfreeze_epoch, final_epochs + 1) if args.unfreeze_scope != "none" else final_epochs + 1
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.head_lr)
    for epoch in range(1, final_epochs + 1):
        if epoch == unfreeze_at:
            for parameter in unfreeze_module.parameters():
                parameter.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": [p for p in unfreeze_module.parameters() if p.requires_grad], "lr": args.backbone_lr},
                {"params": head.parameters(), "lr": args.head_lr},
            ])
        model.train(); backbone.eval()
        if epoch >= unfreeze_at:
            if args.unfreeze_scope == "all":
                backbone.train()
            elif args.unfreeze_scope == "upper":
                tail.train()
        for images, target in loader:
            images, target = images.to(device), target.to(device).view(-1, 1)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), target)
            loss.backward(); optimizer.step()
    final_seconds = time.perf_counter() - final_started
    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.cpu().state_dict(), "threshold": threshold,
                "config": {"backbone": args.backbone, "pretrained": "ImageNet",
                           "loss": args.loss, "sampler": args.sampler,
                           "augmentation": args.augmentation, "seed": args.seed,
                           "selected_epochs": final_epochs, "unfreeze_epoch": args.unfreeze_epoch,
                           "unfreeze_scope": args.unfreeze_scope, "batch_size": args.batch_size,
                           "head_lr": args.head_lr, "backbone_lr": args.backbone_lr,
                           "final_fit_seconds": final_seconds}},
               args.model_path)
    print(f"OOF: {json.dumps(pooled)}; threshold={threshold:.2f}; final_fit_seconds={final_seconds:.1f}; checkpoint={args.model_path}")


if __name__ == "__main__":
    main()
