"""Audit existing screenshots and review-only visual staging data.

Reads screenshot PNGs and JSON/CSV metadata only; never opens saved HTML or visits URLs.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[2]
KNOWN_MULTI_SUFFIX = {
    "co.uk", "org.uk", "gov.uk", "ac.uk", "net.uk", "com.au", "net.au", "org.au",
    "edu.au", "gov.au", "co.nz", "org.nz", "net.nz", "co.jp", "ne.jp", "or.jp",
    "co.in", "firm.in", "net.in", "org.in", "gen.in", "ind.in", "co.kr", "or.kr",
    "co.za", "org.za", "com.br", "net.br", "com.mx", "com.tr", "com.cn", "com.hk",
    "com.sg", "com.ar", "com.tw", "com.my", "com.ph", "com.pk", "com.ua", "com.eg",
    "pages.dev", "workers.dev", "vercel.app", "blogspot.com", "github.io", "appspot.com",
    "herokuapp.com", "netlify.app", "web.app", "firebaseapp.com", "cloudfront.net",
}


def hostname(url):
    try:
        host = (urlsplit(url).hostname or "").lower().rstrip(".")
        return host[4:] if host.startswith("www.") else host
    except ValueError:
        return ""


def domain_estimate(host):
    parts = host.split(".")
    if len(parts) <= 2:
        return host
    last_two = ".".join(parts[-2:])
    return ".".join(parts[-3:]) if last_two in KNOWN_MULTI_SUFFIX else last_two


def public_url(url):
    """Remove query and fragment values from reports so URL secrets are not copied."""
    try:
        p = urlsplit(url)
        return urlunsplit((p.scheme, p.netloc.rsplit("@", 1)[-1], p.path, "", ""))
    except ValueError:
        return ""


def sid_from_url(url):
    return hashlib.md5(url.encode("utf-8")).hexdigest()[:12]


def split_for(host):
    value = int(hashlib.md5(host.encode("utf-8")).hexdigest(), 16) % 100
    return "train" if value < 70 else "validation" if value < 85 else "test"


def dhash64(image):
    gray = image.convert("L").resize((9, 8))
    pixels = list(gray.get_flattened_data())
    value = 0
    for y in range(8):
        for x in range(8):
            value |= int(pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
    return f"{value:016x}"


def existing_sources():
    result = {}
    path = ROOT / "data" / "url_lists" / "urls.csv"
    if path.exists():
        with path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                result[row.get("url", "")] = row.get("label", "")
    return result


def read_staging(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def inspect_record(path, row, label, label_status, source, evidence, captured_at,
                   split, source_id="", candidate_label="", capture_status=""):
    host = hostname(row)
    record = {
        "sample_id": path.stem if path.suffix else "",
        "url": public_url(row), "hostname": host, "domain_estimate": domain_estimate(host),
        "source": source, "source_record_id": source_id,
        "source_revision": "", "source_license": "", "source_image_sha256": "",
        "staged_at_utc": "", "exact_duplicate_of": "", "near_duplicate_of": "",
        "candidate_label": candidate_label, "label": label,
        "label_status": label_status, "label_evidence": evidence,
        "captured_at_utc": captured_at, "split": split, "capture_status": capture_status,
        "reviewer": "", "reviewed_at_utc": "", "review_notes": "",
        "image_path": str(path.relative_to(ROOT)), "sha256": "", "dhash64": "",
        "width": "", "height": "", "decode_ok": False, "quality_flag": "",
    }
    try:
        raw = path.read_bytes()
        record["sha256"] = hashlib.sha256(raw).hexdigest()
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            image.load()
            record["width"], record["height"] = image.size
            record["dhash64"] = dhash64(image)
            gray_stats = ImageStat.Stat(image.convert("L"))
            stddev = gray_stats.stddev[0]
        record["decode_ok"] = True
        flags = []
        if record["width"] != 1280 or record["height"] != 800:
            flags.append("unexpected_dimensions")
        if stddev < 2.0:
            flags.append("near_uniform_or_blank")
        record["quality_flag"] = ";".join(flags)
    except Exception as exc:
        record["quality_flag"] = f"unreadable:{type(exc).__name__}"
    return record


def collect_records(collected_dir, staging_dir):
    labels_by_url = existing_sources()
    records = []
    for meta in sorted(collected_dir.glob("*/shot.json")):
        try:
            item = json.loads(meta.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not item.get("ok"):
            continue
        image = meta.parent / "screenshot.png"
        if not image.is_file():
            continue
        url = item.get("url", "")
        label = str(item.get("label", ""))
        source = "OpenPhish feed (inferred)" if label == "1" else "Tranco sample (inferred)"
        if url not in labels_by_url:
            source = "legacy collected metadata; source unknown"
        records.append(inspect_record(image, url, label, "legacy_source_label_unreviewed",
                                     source, "legacy label; no per-sample review evidence in shot.json",
                                     item.get("captured_at_utc", ""),
                                     split_for(hostname(url)), candidate_label=label,
                                     capture_status="legacy_capture"))
    manifest = read_staging(staging_dir / "manifest.csv")
    for row in manifest:
        image = ROOT / row.get("image_path", "")
        if not image.is_file():
            records.append({"sample_id": row.get("sample_id", ""), "url": public_url(row.get("url", "")),
                            "hostname": row.get("hostname", hostname(row.get("url", ""))),
                            "domain_estimate": domain_estimate(hostname(row.get("url", ""))),
                            "source": row.get("source", ""), "source_record_id": row.get("source_record_id", ""),
                            "source_revision": row.get("source_revision", ""),
                            "source_license": row.get("source_license", ""),
                            "source_image_sha256": row.get("source_image_sha256", ""),
                            "staged_at_utc": row.get("staged_at_utc", ""),
                            "exact_duplicate_of": row.get("exact_duplicate_of", ""),
                            "near_duplicate_of": row.get("near_duplicate_of", ""),
                            "candidate_label": row.get("candidate_label", ""), "label": row.get("label", ""),
                            "label_status": row.get("label_status", "pending_review"),
                            "label_evidence": row.get("label_evidence", ""),
                            "captured_at_utc": row.get("captured_at_utc", ""), "split": "staging",
                            "image_path": row.get("image_path", ""), "sha256": row.get("sha256", ""),
                            "dhash64": row.get("dhash64", ""), "width": row.get("width", ""),
                            "height": row.get("height", ""), "decode_ok": False,
                            "quality_flag": "missing_staged_image"})
            continue
        inspected = inspect_record(
            image, row.get("url", ""), row.get("label", ""), row.get("label_status", "pending_review"),
            row.get("source", ""), row.get("label_evidence", ""), row.get("captured_at_utc", ""),
            "staging", row.get("source_record_id", ""), row.get("candidate_label", ""),
            row.get("capture_status", ""))
        inspected["reviewer"] = row.get("reviewer", "")
        inspected["reviewed_at_utc"] = row.get("reviewed_at_utc", "")
        inspected["review_notes"] = row.get("review_notes", "")
        for field in ("source_revision", "source_license", "source_image_sha256", "staged_at_utc",
                      "exact_duplicate_of", "near_duplicate_of"):
            inspected[field] = row.get(field, "")
        records.append(inspected)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collected-dir", type=Path, default=ROOT / "data" / "collected")
    parser.add_argument("--staging-dir", type=Path, default=ROOT / "data" / "visual_staging")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "reports" / "visual")
    parser.add_argument("--near-hamming", type=int, default=2)
    parser.add_argument("--strict", action="store_true", help="exit nonzero for fixed split leakage/label conflicts")
    args = parser.parse_args(argv)
    records = collect_records(args.collected_dir, args.staging_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    by_sha, by_host, by_hash = defaultdict(list), defaultdict(list), defaultdict(list)
    for r in records:
        if r.get("sha256"):
            by_sha[r["sha256"]].append(r)
        if r.get("hostname"):
            by_host[r["hostname"]].append(r)
        if r.get("dhash64"):
            by_hash[r["dhash64"]].append(r)
    duplicate_groups = [g for g in by_sha.values() if len(g) > 1]
    exact_pairs = []
    for group in duplicate_groups:
        for i, a in enumerate(group):
            for b in group[i + 1:]:
                exact_pairs.append((a, b))

    near_pairs = []
    hash_records = [r for r in records if r.get("dhash64")]
    hashes = [int(r["dhash64"], 16) for r in hash_records]
    for i, first in enumerate(hash_records):
        for j in range(i + 1, len(hash_records)):
            second = hash_records[j]
            distance = (hashes[i] ^ hashes[j]).bit_count()
            if distance <= args.near_hamming and first["sha256"] != second["sha256"]:
                near_pairs.append((first, second, distance))

    fixed = [r for r in records if r["split"] in {"train", "validation", "test"}]
    host_splits = defaultdict(set)
    for r in fixed:
        host_splits[r["hostname"]].add(r["split"])
    host_leaks = {h: sorted(s) for h, s in host_splits.items() if len(s) > 1}
    exact_leaks = [(a, b) for a, b in exact_pairs if a["split"] != b["split"]]
    near_leaks = [(a, b, d) for a, b, d in near_pairs if a["split"] != b["split"]]

    def is_approved(r):
        try:
            width, height = int(r["width"]), int(r["height"])
            dimensions_ok = width >= 320 and height >= 200 and width * height <= 20_000_000
        except (TypeError, ValueError):
            dimensions_ok = False
        blocking_flags = {flag for flag in r.get("quality_flag", "").split(";")
                          if flag and flag != "unexpected_dimensions"}
        status = r.get("capture_status")
        provenance_ok = (status != "imported" or
                         bool(r.get("source_revision") and r.get("source_license")
                              and r.get("source_image_sha256")))
        return (r["split"] == "staging" and r.get("label_status") == "approved"
                and r.get("label") in {"0", "1"} and r.get("reviewer")
                and r.get("reviewed_at_utc") and r.get("review_notes")
                and r.get("label_evidence") and status in {"captured", "imported"} and provenance_ok
                and dimensions_ok and not blocking_flags and not r.get("exact_duplicate_of")
                and not r.get("near_duplicate_of"))

    label_by_sha, label_by_host = defaultdict(set), defaultdict(set)
    observed_sha_labels, observed_host_labels = defaultdict(set), defaultdict(set)
    for r in records:
        if r.get("label") in {"0", "1"}:
            if r.get("sha256"):
                observed_sha_labels[r["sha256"]].add(r["label"])
            if r.get("hostname"):
                observed_host_labels[r["hostname"]].add(r["label"])
        if is_approved(r):
            if r.get("sha256"):
                label_by_sha[r["sha256"]].add(r["label"])
            if r.get("hostname"):
                label_by_host[r["hostname"]].add(r["label"])
    label_conflicts = {sha: sorted(labels) for sha, labels in label_by_sha.items() if len(labels) > 1}
    host_label_conflicts = {h: sorted(labels) for h, labels in label_by_host.items() if len(labels) > 1}
    observed_sha_conflicts = {sha: sorted(labels) for sha, labels in observed_sha_labels.items() if len(labels) > 1}
    observed_host_conflicts = {h: sorted(labels) for h, labels in observed_host_labels.items() if len(labels) > 1}
    quality = Counter(r["quality_flag"] or "ok" for r in records)
    all_label_counts = Counter(r["label"] for r in records if r["label"] in {"0", "1"})
    approved_counts = Counter(r["label"] for r in records if is_approved(r))
    train_rows = [r for r in records if r["split"] == "train"]
    staging_hosts = {r["hostname"] for r in records if r["split"] == "staging"}
    test_hosts = {r["hostname"] for r in records if r["split"] == "test"}
    test_hashes = {r["sha256"] for r in records if r["split"] == "test" and r["sha256"]}
    staging_test_host_overlap = sorted(staging_hosts & test_hosts)
    staging_test_exact_overlap = [r["sample_id"] for r in records
                                  if r["split"] == "staging" and r.get("sha256") in test_hashes]

    fields = ["sample_id", "url", "hostname", "domain_estimate", "source", "source_record_id",
              "source_revision", "source_license", "source_image_sha256", "staged_at_utc",
              "candidate_label", "label", "label_status", "label_evidence", "captured_at_utc",
              "reviewer", "reviewed_at_utc", "review_notes", "capture_status", "split",
              "image_path", "sha256", "dhash64", "width", "height", "decode_ok", "quality_flag",
              "exact_duplicate_of", "near_duplicate_of"]
    with (args.output_dir / "dataset_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    with (args.output_dir / "duplicate_pairs.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "sample_id_a", "sample_id_b", "split_a", "split_b", "hamming_distance"])
        for a, b in exact_pairs:
            writer.writerow(["exact", a["sample_id"], b["sample_id"], a["split"], b["split"], 0])
        for a, b, distance in near_pairs:
            writer.writerow(["perceptual_near", a["sample_id"], b["sample_id"], a["split"], b["split"], distance])
    with (args.output_dir / "label_conflicts.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["kind", "group_id", "labels", "scope"])
        for scope, kind, groups in (("approved", "sha256", label_conflicts),
                                    ("approved", "hostname", host_label_conflicts),
                                    ("all_labeled", "sha256", observed_sha_conflicts),
                                    ("all_labeled", "hostname", observed_host_conflicts)):
            writer.writerows((kind, group_id, ",".join(labels), scope) for group_id, labels in groups.items())

    phish_domains = {domain_estimate(r["hostname"]) for r in records if r["label"] == "1"}
    legit_domains = {domain_estimate(r["hostname"]) for r in records if r["label"] == "0"}
    stats = {
        "dataset_record_count": len(records),
        "legacy_existing": {"pages": len([r for r in records if r["split"] != "staging"]),
                             "labels_unreviewed": dict(all_label_counts),
                             "train_pages": len(train_rows),
                             "train_phishing": sum(r["label"] == "1" for r in train_rows),
                             "unique_hostnames": len({r["hostname"] for r in fixed}),
                             "unique_domain_estimates": len({domain_estimate(r["hostname"]) for r in fixed}),
                             "domain_method": "known multi-label suffix table; estimate only"},
        "staging": {"records": len([r for r in records if r["split"] == "staging"]),
                    "captured_images": len([r for r in records if r["split"] == "staging" and r["decode_ok"]]),
                    "approved_labels": dict(approved_counts),
                    "pending_review": sum(r["split"] == "staging" and r["label_status"] != "approved" for r in records)},
        "targets": {"phishing": 300, "legitimate": 500,
                    "approved_phishing_remaining": max(0, 300 - approved_counts["1"]),
                    "approved_legitimate_remaining": max(0, 500 - approved_counts["0"])},
        "all_labelled_rows_domain_estimate": {"phishing_domains": len(phish_domains),
                                               "legitimate_domains": len(legit_domains)},
        "dimensions": dict(Counter(f"{r['width']}x{r['height']}" for r in records if r["decode_ok"])),
        "quality_flags": dict(quality),
        "duplicates": {"exact_groups": len(duplicate_groups),
                       "exact_group_members": sum(len(g) for g in duplicate_groups),
                       "exact_cross_split_pairs": len(exact_leaks),
                       "dhash_near_hamming_threshold": args.near_hamming,
                       "dhash_near_pairs": len(near_pairs),
                       "dhash_near_cross_split_pairs": len(near_leaks),
                       "near_hash_is_review_signal_only": True},
        "split_integrity": {"hostname_cross_split_count": len(host_leaks),
                             "exact_duplicate_cross_split_count": len(exact_leaks),
                             "staging_hostname_overlap_with_fixed_test": len(staging_test_host_overlap),
                             "staging_exact_overlap_with_fixed_test": len(staging_test_exact_overlap),
                             "fixed_test_rows_modified": 0},
        "label_consistency": {"approved_exact_duplicate_conflict_groups": len(label_conflicts),
                              "approved_hostname_label_conflicts": len(host_label_conflicts),
                              "all_labeled_exact_duplicate_conflict_groups": len(observed_sha_conflicts),
                              "all_labeled_hostname_conflicts": len(observed_host_conflicts)},
    }
    (args.output_dir / "dataset_statistics.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    dedup = {"exact_duplicate_groups": [[r["sample_id"] for r in group] for group in duplicate_groups],
             "exact_duplicate_cross_split_pairs": [[a["sample_id"], b["sample_id"]] for a, b in exact_leaks],
             "near_duplicate_pairs_hamming_le_" + str(args.near_hamming): [
                 {"sample_id_a": a["sample_id"], "sample_id_b": b["sample_id"], "distance": d,
                  "split_a": a["split"], "split_b": b["split"]} for a, b, d in near_pairs],
             "near_cross_split_pairs": len(near_leaks),
             "note": "Difference-hash pairs are candidates for manual review, not automatic removals."}
    (args.output_dir / "deduplication_report.json").write_text(json.dumps(dedup, indent=2), encoding="utf-8")
    (args.output_dir / "split_leakage_report.json").write_text(json.dumps({
        "hostname_cross_split": host_leaks,
        "exact_duplicate_cross_split": [[a["sample_id"], b["sample_id"]] for a, b in exact_leaks],
        "near_duplicate_cross_split_pair_count": len(near_leaks),
        "staging_hostname_overlap_with_fixed_test": staging_test_host_overlap,
        "staging_exact_overlap_with_fixed_test": staging_test_exact_overlap,
        "policy": "Staging is never assigned to the fixed test split; do not merge until reviewed."}, indent=2))
    print(json.dumps(stats, indent=2))
    if args.strict and (host_leaks or exact_leaks or label_conflicts or host_label_conflicts):
        raise SystemExit("Strict validation failed: inspect leakage and label conflict reports")


if __name__ == "__main__":
    main()
