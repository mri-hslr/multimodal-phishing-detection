import csv
import hashlib
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from security import is_public_url

ROOT = Path(__file__).resolve().parents[2]
URLS = ROOT / "data" / "url_lists" / "urls.csv"
OUT = ROOT / "data" / "collected"


def sample_id(url):
    return hashlib.md5(url.encode()).hexdigest()[:12]


def guard(route):
    url = route.request.url
    resource_type = route.request.resource_type
    if resource_type in {"media", "font"}:
        route.abort()
    elif url.startswith(("data:", "blob:", "about:")) or is_public_url(url):
        route.continue_()
    else:
        route.abort()


def collect(browser, url, label):
    sid = sample_id(url)
    folder = OUT / sid
    folder.mkdir(parents=True, exist_ok=True)
    result = {"url": url, "label": int(label), "ok": False,
              "status": None, "error": None}
    context = browser.new_context(
        viewport={"width": 1280, "height": 800},
        accept_downloads=False,
        ignore_https_errors=True,
    )
    try:
        page = context.new_page()
        page.route("**/*", guard)
        response = page.goto(url, timeout=15000, wait_until="load")
        result["status"] = response.status if response else None
        page.wait_for_timeout(1500)
        if response and 200 <= response.status < 300:
            page.screenshot(path=str(folder / "screenshot.png"), full_page=False)
            result["ok"] = True
        else:
            result["error"] = "No successful 2xx HTTP response"
    except Exception as exc:
        result["error"] = str(exc)[:500]
    finally:
        context.close()
        (folder / "shot.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    target = int(args[0]) if args else 300
    counts = {0: 0, 1: 0}
    with URLS.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
        try:
            for row in rows:
                label = int(row["label"])
                if label not in counts or counts[0] >= target and counts[1] >= target:
                    if counts[0] >= target and counts[1] >= target:
                        break
                    continue
                url = row["url"]
                folder = OUT / sample_id(url)
                shot_path = folder / "shot.json"
                if shot_path.exists():
                    try:
                        previous = json.loads(shot_path.read_text(encoding="utf-8"))
                        result = previous
                        if previous.get("ok") and (folder / "screenshot.png").exists():
                            counts[label] += 1
                    except (OSError, ValueError):
                        result = collect(browser, url, label)
                        if result["ok"]:
                            counts[label] += 1
                else:
                    result = collect(browser, url, label)
                    if result["ok"]:
                        counts[label] += 1
                print(f"label={label} ok={result.get('ok')} status={result.get('status')} counts={counts} url={url}", flush=True)
        finally:
            browser.close()
    print(f"Finished: legitimate={counts[0]}/{target}, phishing={counts[1]}/{target}")


if __name__ == "__main__":
    main()
