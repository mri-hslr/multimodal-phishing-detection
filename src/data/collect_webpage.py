import hashlib
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from security import is_public_url

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "collected"


def sample_id(url):
    # same URL always gives same short ID, so URL/HTML/screenshot stay linked
    return hashlib.md5(url.encode()).hexdigest()[:12]


def guard(route):
    # Check EVERY request the browser makes (also redirects and sub-resources).
    u = route.request.url
    if u.startswith(("data:", "blob:", "about:")) or is_public_url(u):
        route.continue_()
    else:
        route.abort()


def collect(url, timeout_ms=15000):
    sid = sample_id(url)
    folder = OUT / sid
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"id": sid, "url": url, "ok": False, "error": None}

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True,
                                    args=["--disable-dev-shm-usage"])
        context = browser.new_context(
            viewport={"width": 1280, "height": 800},
            accept_downloads=False,
        )
        page = context.new_page()
        page.route("**/*", guard)
        try:
            resp = page.goto(url, timeout=timeout_ms, wait_until="load")
            meta["status"] = resp.status if resp else None
            meta["final_url"] = page.url
            (folder / "raw.html").write_text(
                resp.text() if resp else "", encoding="utf-8"
            )
            (folder / "page.html").write_text(page.content(), encoding="utf-8")
            page.screenshot(path=str(folder / "screenshot.png"))
            meta["ok"] = True
        except Exception as e:
            meta["error"] = str(e)[:200]
        finally:
            browser.close()

    (folder / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


if __name__ == "__main__":
    url = sys.argv[1]
    print(collect(url))