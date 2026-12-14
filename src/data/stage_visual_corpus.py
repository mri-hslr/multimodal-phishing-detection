"""Copy image-only records from a locally acquired corpus into review staging.

Required CSV fields: image_path,url,label,source_record_id,label_evidence.
Labels remain candidate labels. This importer never reads HTML or archive files.
"""
import argparse
import csv
import hashlib
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image, ImageStat

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from collect_visual_staging import FIELDS, dhash64, host_of, safe_url, duplicate_refs, read_manifest, legacy_records


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_sample_id(source, record_id, image_sha):
    return hashlib.sha256(f"{source}\0{record_id}\0{image_sha}".encode("utf-8")).hexdigest()[:20]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--staging-dir", type=Path, default=ROOT / "data" / "visual_staging")
    parser.add_argument("--source", required=True, help="Dataset/repository name")
    parser.add_argument("--source-revision", required=True, help="DOI, release, commit, or pinned dataset revision")
    parser.add_argument("--license", required=True, help="License identifier or documented access terms")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    args.input_csv = args.input_csv.resolve()
    args.staging_dir = args.staging_dir.resolve()
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.staging_dir / "manifest.csv"
    manifest = read_manifest(manifest_path)
    legacy, _ = legacy_records()
    existing = manifest + legacy
    seen = {row.get("sample_id") for row in manifest}
    output = []
    with args.input_csv.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"image_path", "url", "label", "source_record_id", "label_evidence"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise SystemExit("CSV must include image_path,url,label,source_record_id,label_evidence")
        rows = list(reader)
    if args.limit:
        rows = rows[:args.limit]
    for row in rows:
        label = str(row["label"]).strip()
        if label not in {"0", "1"}:
            continue
        source_image = Path(row["image_path"]).expanduser().resolve()
        if not source_image.is_file():
            continue
        try:
            parsed = urlparse(row["url"].strip())
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
                continue
        except ValueError:
            continue
        raw = source_image.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        sid = safe_sample_id(args.source, row["source_record_id"], sha)
        if sid in seen:
            continue
        destination = args.staging_dir / "images" / f"{sid}.png"
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            with Image.open(source_image) as source:
                source.load()
                if source.width < 320 or source.height < 200 or source.width * source.height > 20_000_000:
                    continue
                image = source.convert("RGB")
                image.save(destination, format="PNG", optimize=True)
            with Image.open(destination) as image:
                image.load()
                width, height = image.size
                fingerprint = dhash64(image)
                stddev = ImageStat.Stat(image.convert("L")).stddev[0]
                saved_sha = hashlib.sha256(destination.read_bytes()).hexdigest()
        except Exception:
            destination.unlink(missing_ok=True)
            continue
        exact, near = duplicate_refs(saved_sha, fingerprint, existing)
        relative_path = (destination.relative_to(ROOT).as_posix()
                         if destination.is_relative_to(ROOT) else str(destination))
        record = {
            "sample_id": sid, "url": safe_url(row["url"]), "final_url": "",
            "hostname": host_of(row["url"]), "final_hostname": "",
            "captured_at_utc": row.get("captured_at_utc", row.get("capture_date", "")),
            "source": args.source, "source_record_id": row["source_record_id"],
            "source_revision": args.source_revision, "source_license": args.license,
            "source_image_sha256": sha, "staged_at_utc": utc_now(),
            "candidate_label": label, "label": "", "label_status": "pending_review",
            "label_evidence": row["label_evidence"], "reviewer": "", "reviewed_at_utc": "",
            "review_notes": "", "capture_status": "imported", "http_status": "",
            "error": "", "image_path": relative_path, "sha256": saved_sha,
            "dhash64": fingerprint, "width": width, "height": height,
            "viewport_width": "", "viewport_height": "", "exact_duplicate_of": exact,
            "near_duplicate_of": near,
        }
        if stddev < 2.0:
            record["error"] = "Image is near-uniform; manual review required"
        output.append(record)
        existing.append(record)
        seen.add(sid)
    if output:
        with manifest_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
            if not manifest:
                writer.writeheader()
            writer.writerows(output)
    print(f"Staged {len(output)} images as pending review from {args.source}; no labels approved")


if __name__ == "__main__":
    main()
