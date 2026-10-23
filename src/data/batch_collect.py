import csv
import hashlib
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
URLS = ROOT / "data" / "url_lists" / "urls.csv"
OUT = ROOT / "data" / "collected"
TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 300  # good pages per class


def sid(url):
    return hashlib.md5(url.encode()).hexdigest()[:12]


def block_heavy(route):
    if route.request.resource_type in ("image", "media", "font"):
        route.abort()
    else:
        route.continue_()


def main():
    rows = list(csv.DictReader(open(URLS)))
    done = {"0": 0, "1": 0}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        for i, row in enumerate(rows):
            url, label = row["url"], row["label"]
            folder = OUT / sid(url)
            mf = folder / "meta.json"

            if mf.exists():
                m = json.loads(mf.read_text())
                if m.get("good"):
                    done[label] += 1
                continue
            if done[label] >= TARGET:
                continue

            folder.mkdir(parents=True, exist_ok=True)
            meta = {"url": url, "label": label, "good": False, "error": None}
            ctx = browser.new_context(accept_downloads=False,
                                      ignore_https_errors=True)
            page = ctx.new_page()
            page.route("**/*", block_heavy)
            try:
                resp = page.goto(url, timeout=10000,
                                 wait_until="domcontentloaded")
                meta["status"] = resp.status if resp else None
                meta["final_url"] = page.url
                body = resp.body().decode("utf-8", "ignore") if resp else ""
                (folder / "raw.html").write_text(body, encoding="utf-8")
                meta["good"] = bool(resp) and 200 <= resp.status < 300 \
                    and len(body) > 0
            except Exception as e:
                meta["error"] = str(e)[:150]
            finally:
                ctx.close()

            if meta["good"]:
                done[label] += 1
            mf.write_text(json.dumps(meta))
            print(f"[{i+1}/{len(rows)}] label={label} good={meta['good']} "
                  f"| legit={done['0']} phish={done['1']}")

            if done["0"] >= TARGET and done["1"] >= TARGET:
                break
        browser.close()


if __name__ == "__main__":
    main()