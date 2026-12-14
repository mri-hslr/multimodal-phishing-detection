"""Capture candidate pages into a review-only visual staging area.

CSV columns: url,source,source_record_id,candidate_label,label_evidence.
A candidate label is never promoted to a training label by this collector.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

from PIL import Image
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from security import is_public_url

DEFAULT_STAGE = ROOT / "data" / "visual_staging"
FIELDS = [
    "sample_id", "url", "final_url", "hostname", "final_hostname", "captured_at_utc",
    "source", "source_record_id", "source_revision", "source_license", "source_image_sha256",
    "staged_at_utc", "candidate_label", "label", "label_status",
    "label_evidence", "reviewer", "reviewed_at_utc", "review_notes",
    "capture_status", "http_status", "error", "image_path", "sha256", "dhash64",
    "width", "height", "viewport_width", "viewport_height", "exact_duplicate_of",
    "near_duplicate_of",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def host_of(url):
    try:
        return (urlparse(url).hostname or "").lower().rstrip(".")
    except ValueError:
        return ""


def sample_id(url):
    return hashlib.sha256(url.strip().encode("utf-8")).hexdigest()[:20]


def host_bucket(host):
    normalized = host.lower().rstrip(".")
    if normalized.startswith("www."):
        normalized = normalized[4:]
    return int(hashlib.md5(normalized.encode("utf-8")).hexdigest(), 16) % 100


def safe_url(url):
    """Keep origin/path for provenance; never persist query values or URL fragments."""
    try:
        p = urlparse(url.strip())
        return p._replace(netloc=p.netloc.rsplit("@", 1)[-1], query="", fragment="").geturl()
    except ValueError:
        return ""


def contains_sensitive_query(url):
    try:
        query = urlparse(url).query.lower()
    except ValueError:
        return True
    return bool(re.search(r"(?:^|&)(?:token|access[_-]?token|refresh[_-]?token|id[_-]?token|auth(?:orization)?|api[_-]?key|client[_-]?secret|password|passwd|secret|session(?:id)?|jwt|code|credential|signature|sig)=", query))


def dhash64(image):
    gray = image.convert("L").resize((9, 8))
    pixels = list(gray.get_flattened_data())
    value = 0
    for y in range(8):
        for x in range(8):
            value |= int(pixels[y * 9 + x] > pixels[y * 9 + x + 1]) << (y * 8 + x)
    return f"{value:016x}"


def legacy_records():
    records, urls = [], set()
    for metadata in sorted((ROOT / "data" / "collected").glob("*/shot.json")):
        try:
            item = json.loads(metadata.read_text(encoding="utf-8"))
            url = item.get("url", "")
            if url:
                urls.add(url)
            image_path = metadata.parent / "screenshot.png"
            if not item.get("ok") or not image_path.is_file():
                continue
            with Image.open(image_path) as image:
                image.load()
                fingerprint = dhash64(image)
            records.append({"sample_id": metadata.parent.name,
                            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                            "dhash64": fingerprint})
        except Exception:
            continue
    return records, urls


def guard(route):
    request = route.request
    if request.resource_type in {"media", "font"}:
        route.abort()
    elif request.url.startswith(("data:", "blob:", "about:")) or is_public_url(request.url):
        route.continue_()
    else:
        route.abort()


def read_manifest(path):
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def duplicate_refs(image_hash, dhash, existing):
    exact = next((r.get("sample_id", "") for r in existing
                  if image_hash and r.get("sha256") == image_hash), "")
    near = ""
    if dhash:
        value = int(dhash, 16)
        for row in existing:
            old = row.get("dhash64", "")
            if not old:
                continue
            try:
                if (value ^ int(old, 16)).bit_count() <= 2:
                    near = row.get("sample_id", "")
                    break
            except ValueError:
                continue
    return exact, near


def capture(browser, row, stage_dir, existing, width, height):
    url = row["url"].strip()
    sid = sample_id(url)
    candidate = row.get("candidate_label", row.get("label", "")).strip()
    if candidate not in {"", "0", "1"}:
        raise ValueError(f"candidate_label must be 0, 1, or blank: {candidate!r}")
    if not row.get("source", "").strip() or not row.get("label_evidence", "").strip():
        raise ValueError("Each candidate requires source and label_evidence fields")
    image_path = stage_dir / "images" / f"{sid}.png"
    image_path.parent.mkdir(parents=True, exist_ok=True)
    result = {
        "sample_id": sid, "url": safe_url(url), "final_url": "", "hostname": host_of(url),
        "final_hostname": "", "captured_at_utc": utc_now(),
        "source": row["source"].strip(), "source_record_id": row.get("source_record_id", "").strip(),
        "candidate_label": candidate, "label": "", "label_status": "pending_review",
        "label_evidence": row["label_evidence"].strip(), "reviewer": "",
        "reviewed_at_utc": "", "review_notes": "", "capture_status": "failed",
        "http_status": "", "error": "", "image_path": str(image_path.relative_to(ROOT)),
        "sha256": "", "dhash64": "", "width": "", "height": "",
        "viewport_width": width, "viewport_height": height,
        "exact_duplicate_of": "", "near_duplicate_of": "",
    }
    if image_path.exists():
        result["capture_status"] = "already_captured"
        return result
    parsed_url = urlparse(url)
    if parsed_url.username or parsed_url.password:
        result["error"] = "URL contains user credentials; candidate was not visited"
        return result
    if contains_sensitive_query(url):
        result["error"] = "URL contains a sensitive query parameter; candidate was not visited"
        return result
    if host_bucket(result["hostname"]) >= 85:
        result["capture_status"] = "excluded_fixed_test_host"
        result["error"] = "Hostname is reserved for the fixed test partition; candidate was not visited"
        return result
    if not is_public_url(url):
        result["error"] = "Initial URL is not a public HTTP(S) URL"
        return result
    context = browser.new_context(
        viewport={"width": width, "height": height}, accept_downloads=False,
        ignore_https_errors=True, service_workers="block",
    )
    try:
        page = context.new_page()
        page.route("**/*", guard)
        response = page.goto(url, timeout=15000, wait_until="load")
        result["final_url"] = safe_url(page.url)
        result["final_hostname"] = host_of(page.url)
        result["http_status"] = response.status if response else ""
        if not response or not 200 <= response.status < 300:
            result["error"] = "No successful 2xx response"
            return result
        page.wait_for_timeout(1200)
        page.screenshot(path=str(image_path), full_page=False)
        with Image.open(image_path) as image:
            image.load()
            result["width"], result["height"] = image.size
            result["sha256"] = hashlib.sha256(image_path.read_bytes()).hexdigest()
            result["dhash64"] = dhash64(image)
        exact, near = duplicate_refs(result["sha256"], result["dhash64"], existing)
        result["exact_duplicate_of"], result["near_duplicate_of"] = exact, near
        result["capture_status"] = "captured"
        if exact:
            result["capture_status"] = "captured_exact_duplicate"
        elif near:
            result["capture_status"] = "captured_near_duplicate_review"
    except Exception as exc:
        result["error"] = f"Browser capture failed: {type(exc).__name__}"
        if image_path.exists():
            image_path.unlink()
    finally:
        context.close()
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--staging-dir", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--limit", type=int, default=0, help="0 means no limit")
    parser.add_argument("--delay-ms", type=int, default=750)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=800)
    args = parser.parse_args(argv)
    args.staging_dir = args.staging_dir.resolve()
    args.input_csv = args.input_csv.resolve()
    manifest_path = args.staging_dir / "manifest.csv"
    args.staging_dir.mkdir(parents=True, exist_ok=True)
    existing = read_manifest(manifest_path)
    legacy_fingerprints, legacy_urls = legacy_records()
    existing.extend(legacy_fingerprints)
    seen = {r.get("sample_id") for r in read_manifest(manifest_path)}
    with args.input_csv.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        required = {"url", "source", "label_evidence"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise SystemExit("CSV must include url,source,label_evidence; candidate_label and source_record_id are recommended")
        candidates = list(reader)
    if args.limit:
        candidates = candidates[:args.limit]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
        try:
            for row in candidates:
                sid = sample_id(row["url"].strip())
                if sid in seen:
                    print(f"skip existing sample_id={sid} url={safe_url(row['url'])}", flush=True)
                    continue
                if row["url"].strip() in legacy_urls:
                    result = {"sample_id": sid, "url": safe_url(row["url"]),
                              "final_url": "", "hostname": host_of(row["url"]),
                              "final_hostname": "", "captured_at_utc": utc_now(),
                              "source": row["source"].strip(),
                              "source_record_id": row.get("source_record_id", "").strip(),
                              "candidate_label": row.get("candidate_label", row.get("label", "")).strip(),
                              "label": "", "label_status": "pending_review",
                              "label_evidence": row["label_evidence"].strip(), "reviewer": "",
                              "reviewed_at_utc": "", "review_notes": "",
                              "capture_status": "already_in_legacy_dataset", "http_status": "",
                              "error": "Exact URL already exists in data/collected; no recapture",
                              "image_path": "", "sha256": "", "dhash64": "", "width": "",
                              "height": "", "viewport_width": args.width, "viewport_height": args.height,
                              "exact_duplicate_of": "", "near_duplicate_of": ""}
                else:
                    result = capture(browser, row, args.staging_dir, existing, args.width, args.height)
                    existing.append(result)
                seen.add(sid)
                new_file = not manifest_path.exists()
                with manifest_path.open("a", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
                    if new_file:
                        writer.writeheader()
                    writer.writerow(result)
                print(f"status={result['capture_status']} candidate_label={result['candidate_label'] or 'unset'} http={result['http_status']} id={sid} url={result['url']}", flush=True)
                if args.delay_ms:
                    time.sleep(args.delay_ms / 1000)
        finally:
            browser.close()
    print(f"Staged manifest: {manifest_path}; captures are pending manual review")


if __name__ == "__main__":
    main()
