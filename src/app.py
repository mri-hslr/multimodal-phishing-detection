import shutil
import sys
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from urllib.parse import urlsplit, urlunsplit

def normalize_url(url):
    url = url.strip()
    parts = urlsplit(url)

    # Remove only the slash after the domain
    path = "" if parts.path == "/" else parts.path

    return urlunsplit((
        parts.scheme,
        parts.netloc,
        path,
        parts.query,
        parts.fragment
    ))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_html import predict
from predict_url import predict_url
from fusion.adaptive_fusion import predict_fused
from fusion.static_fusion import fuse_probabilities
from data.collect_webpage import OUT, sample_id
from security import is_public_url

app = FastAPI(title="HTML Phishing Detector")

MAX_PER_MIN = 10                      # checks per visitor, per endpoint, per minute
_hits = defaultdict(deque)
_lock = threading.Lock()
_slots = threading.BoundedSemaphore(2)  # at most 2 browsers at the same time

class Req(BaseModel):
    url: str

def client_ip(request):
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def rate_limited(ip, endpoint):
    now = time.time()
    with _lock:
        # Keep the feature buttons independent: URL checks should not consume
        # the HTML check allowance (or vice versa).
        q = _hits[(ip, endpoint)]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= MAX_PER_MIN:
            return True
        q.append(now)
        return False


@app.post("/api/check")
def check(req: Req, request: Request):  # plain def: runs in a thread (Playwright needs that)
    if rate_limited(client_ip(request), request.url.path):
        raise HTTPException(429, f"Rate limit reached: {MAX_PER_MIN} checks per minute for this feature.")

    url = normalize_url(req.url)
    # if len(url) > 2000 or not is_public_url(url):
    #     raise HTTPException(400, "Please enter a full public URL starting with http:// or https://")

    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "The server is busy. Please try again in a minute.")
    try:
        r = predict(url)
    finally:
        _slots.release()
        # do not keep other people's pages on the server
        shutil.rmtree(OUT / sample_id(url), ignore_errors=True)

    if "error" in r:
        raise HTTPException(502, "Could not open this page (it may be offline, blocked or too slow).")

    p = r["phishing_probability"]
    f = r["features"]
    notes = []
    if f["HasPasswordField"]:
        notes.append("The page asks for a password.")
    if f["HasExternalFormSubmit"]:
        notes.append("A form sends data to a different website.")
    if f["NoOfiFrame"]:
        notes.append("The page uses hidden frames (iframes).")
    if f["HtmlLength"] < 3000:
        notes.append("The page is very small. Our model treats small pages as risky, "
                     "but many safe pages are small too.")
    return {"url": url, "verdict": r["verdict"],
            "phishing_probability": p, "notes": notes}

@app.post("/api/check-url")
def check_url(req: Req, request: Request):

    if rate_limited(client_ip(request), request.url.path):
        raise HTTPException(429, f"Rate limit reached: {MAX_PER_MIN} checks per minute for this feature.")

    url = normalize_url(req.url.strip())

    # if len(url) > 2000 or not is_public_url(url):
    #     raise HTTPException(
    #         400,
    #         "Please enter a full public URL starting with http:// or https://"
    #     )

    try:
        return predict_url(url)
    except Exception as e:
        print("URL prediction error:", repr(e))
        raise HTTPException(500, "URL prediction failed.")

@app.post("/api/check-fused")
def check_fused(req: Req, request: Request):

    if rate_limited(client_ip(request), request.url.path):
        raise HTTPException(429, f"Rate limit reached: {MAX_PER_MIN} checks per minute for this feature.")

    url = normalize_url(req.url.strip())

    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "The server is busy. Please try again in a minute.")

    try:
        result = predict_fused(url)
        return result

    except Exception as e:
        print("Adaptive fusion prediction error:", repr(e))
        raise HTTPException(500, "Adaptive prediction failed.")

    finally:
        _slots.release()
        shutil.rmtree(OUT / sample_id(url), ignore_errors=True)

@app.post("/api/check-static")
def check_static(req: Req, request: Request):

    if rate_limited(client_ip(request), request.url.path):
        raise HTTPException(429, f"Rate limit reached: {MAX_PER_MIN} checks per minute for this feature.")

    url = normalize_url(req.url.strip())

    if not _slots.acquire(blocking=False):
        raise HTTPException(503, "The server is busy. Please try again in a minute.")

    try:
        url_result = predict_url(url)
        html_result = predict(url)

        if "error" in html_result:
            html_probability = None
        else:
            html_probability = html_result["phishing_probability"]

        result = fuse_probabilities(
            url_result["phishing_probability"],
            html_probability
        )

        return {
            "url": url,
            **result,
            "url_probability": url_result["phishing_probability"],
            "html_probability": html_probability
        }

    except Exception as e:
        print("Static fusion prediction error:", repr(e))
        raise HTTPException(500, "Static fusion prediction failed.")

    finally:
        _slots.release()
        shutil.rmtree(OUT / sample_id(url), ignore_errors=True)

PAGE = """<!doctype html>
<html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="theme-color" content="#f2f1eb">
<title>Link Check</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:light;--ink:#202923;--muted:#69736d;--line:#e2e0d9;--green:#294f3d;--green-hover:#1d3e2f;--paper:#f1f0e9}
body{margin:0;min-height:100vh;padding:48px 22px;font-family:"Helvetica Neue",Arial,sans-serif;color:var(--ink);background:var(--paper);-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
.shell{width:min(100%,790px);margin:0 auto}
.topline{display:flex;align-items:center;justify-content:space-between;margin:0 3px 23px;color:#314438;font-size:11px;font-weight:700;letter-spacing:.14em}
.wordmark{font-family:"Helvetica Neue",Arial,sans-serif;font-size:12px;font-weight:700;letter-spacing:.14em;text-transform:uppercase}
.topline-note{color:#7b847e;font-size:10px;font-weight:600;letter-spacing:.1em;text-transform:uppercase}
.card{overflow:hidden;border:1px solid #d9d8d0;border-radius:10px;background:#fffefa;box-shadow:0 1px 2px rgba(29,42,33,.035),0 14px 36px -30px rgba(29,42,33,.28)}
.hero{padding:39px 43px 31px;border-bottom:1px solid #ebe9e2;background:#fffefa}
.eyebrow{margin:0 0 12px;color:#587261;font-size:10px;font-weight:750;letter-spacing:.17em;text-transform:uppercase}
h1{max-width:670px;margin:0;color:#202923;font-family:"Baskerville","Iowan Old Style","Palatino Linotype",Georgia,serif;font-size:clamp(37px,6vw,52px);font-weight:400;line-height:1.08;letter-spacing:-.03em}
.intro{max-width:565px;margin:15px 0 0;color:#68736c;font-size:14px;line-height:1.7;letter-spacing:.005em}
.form-area{padding:28px 42px 30px}
label{display:block;margin:0 0 8px;color:#35453b;font-size:11px;font-weight:700;letter-spacing:.055em}
.url-input,.mode-select{width:100%;min-height:49px;border:1px solid #d8d7cf;border-radius:5px;background:#fffefa;color:#202923;font:inherit;transition:border-color .15s,box-shadow .15s,background .15s}
.url-input{padding:0 13px;font-size:14px;letter-spacing:.005em}
.mode-select{padding:0 38px 0 12px;font-size:12px}
.url-input::placeholder{color:#98a19a}
.url-input:focus,.mode-select:focus{outline:none;border-color:#5b806b;background:#fff;box-shadow:0 0 0 3px rgba(56,105,76,.11)}
.mode-select option{background:#fffefa;color:#202a24}
.field-help{margin:8px 0 21px;color:#78827a;font-size:11px;line-height:1.5}
.controls{display:grid;grid-template-columns:1fr auto;gap:14px;align-items:end}
.mode-wrap{min-width:0}
.submit{min-height:49px;padding:0 22px;border:1px solid #294f3d;border-radius:5px;background:#294f3d;color:#fff;font:inherit;font-size:12px;font-weight:700;letter-spacing:.015em;cursor:pointer;box-shadow:0 1px 2px rgba(27,56,40,.12);transition:background .15s,border-color .15s,box-shadow .15s}
.submit:hover{border-color:var(--green-hover);background:var(--green-hover)}
.submit:focus-visible{outline:3px solid #9bb7a4;outline-offset:3px}
.submit:disabled{cursor:wait;opacity:.7;transform:none}
.result{display:none;margin:0 42px 28px;padding:17px 19px;border:1px solid #dce5dd;border-radius:5px;background:#f5f8f4}
.result.visible{display:block;animation:rise .22s ease-out}
.result.clean{border-color:#cbdccf;background:#f3f8f3;color:#245b39}
.result.phishing{border-color:#e5cfca;background:#fbf3f1;color:#8b302a}
.result.review{border-color:#e5dcc5;background:#faf7ef;color:#74591f}
.result.error{border-color:#d5dce1;background:#f5f7f8;color:#465568}
.result-top{display:flex;align-items:center;justify-content:space-between;gap:15px}
.result-title{margin:0;font-family:"Baskerville","Iowan Old Style","Palatino Linotype",Georgia,serif;font-size:24px;font-weight:500;letter-spacing:-.015em}
.result-score{flex:none;color:inherit;font-size:12px;font-weight:700;font-variant-numeric:tabular-nums;letter-spacing:.015em}
.result-message{margin:7px 0 0;color:#5e6b62;font-size:12px;line-height:1.6}
.footer{padding:0 42px 25px;color:#7a847d;font-size:11px;line-height:1.6}
.footer p{margin:0}
.footer strong{color:#57645b;font-weight:700}
@keyframes rise{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
@media(max-width:600px){body{padding:24px 14px}.topline{margin:0 2px 15px}.card{border-radius:8px}.hero{padding:27px 23px 23px}.form-area{padding:22px 23px 24px}.controls{grid-template-columns:1fr}.submit{width:100%}.result{margin:0 23px 21px;padding:15px}.footer{padding:0 23px 21px}.result-top{align-items:flex-start;flex-direction:column;gap:6px}}
@media(prefers-reduced-motion:reduce){*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;scroll-behavior:auto!important;transition-duration:.01ms!important}}
</style></head><body>
<main class="shell">
  <div class="topline"><span class="wordmark">Link Check</span><span class="topline-note">URL &amp; page analysis</span></div>
  <section class="card" aria-labelledby="page-title">
    <header class="hero">
      <p class="eyebrow">A considered link check</p>
      <h1 id="page-title">Know where a link leads.</h1>
      <p class="intro">Check a URL or page for signs of phishing, then review the model’s result and score.</p>
    </header>
    <form class="form-area" id="check-form">
      <label for="u">Website URL</label>
      <input class="url-input" id="u" name="url" type="url" placeholder="https://example.com" autocomplete="url" required>
      <p class="field-help">Enter the full link, including https://. The checker may open the page for HTML or fusion analysis.</p>
      <div class="controls">
        <div class="mode-wrap">
          <label for="mode">Analysis mode</label>
          <select class="mode-select" id="mode" name="mode">
            <option value="url">URL only — checks link patterns</option>
            <option value="html">Page HTML — opens and checks page structure</option>
            <option value="adaptive">Adaptive — combines URL and page analysis</option>
            <option value="static">Static fusion — combines URL and page scores</option>
          </select>
        </div>
        <button class="submit" id="submit" type="submit">Check link</button>
      </div>
    </form>
    <section class="result" id="out" role="status" aria-live="polite" aria-atomic="true">
      <div class="result-top"><h2 class="result-title" id="result-title"></h2><span class="result-score" id="result-score"></span></div>
      <p class="result-message" id="result-message"></p>
    </section>
    <footer class="footer"><p><strong>Model output only.</strong> A clean result doesn’t guarantee a site is safe, and phishing detection can have false alarms.</p></footer>
  </section>
</main>
<script>
const out = document.getElementById("out");
const form = document.getElementById("check-form");
const submit = document.getElementById("submit");
const title = document.getElementById("result-title");
const score = document.getElementById("result-score");
const message = document.getElementById("result-message");
const modes = {
  url: {endpoint: "/api/check-url", name: "URL analysis"},
  html: {endpoint: "/api/check", name: "Page analysis"},
  adaptive: {endpoint: "/api/check-fused", name: "Adaptive analysis"},
  static: {endpoint: "/api/check-static", name: "Static fusion"}
};

function showState(state, heading, detail, scoreValue=null) {
  out.className = "result visible " + state;
  title.textContent = heading;
  message.textContent = detail;
  if (Number.isFinite(scoreValue)) {
    const bounded = Math.max(0, Math.min(1, scoreValue));
    score.textContent = "Model score " + (bounded * 100).toFixed(2) + "%";
  } else {
    score.textContent = "";
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;
  const url = document.getElementById("u").value.trim();
  const mode = modes[document.getElementById("mode").value];
  submit.disabled = true;
  submit.textContent = "Checking…";
  showState("review", "Checking link", "Running " + mode.name.toLowerCase() + "…");
  try {
    const response = await fetch(mode.endpoint, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({url})
    });
    const data = await response.json();
    if (!response.ok) {
      showState("error", "Check couldn’t be completed", data.detail || "Please try again.");
      return;
    }
    const probability = Number(data.phishing_probability);
    if (data.verdict === "PHISHING") {
      showState("phishing", "Phishing detected", "The model flagged this link as suspicious.", probability);
    } else if (data.verdict === "LEGITIMATE") {
      showState("clean", "Clean", "The model did not detect phishing indicators.", probability);
    } else {
      showState("review", "Review recommended", "The analysis did not return a clear verdict.", probability);
    }
  } catch (error) {
    showState("error", "Connection error", "Could not reach the checker. Make sure the local server is running.");
  } finally {
    submit.disabled = false;
    submit.textContent = "Check link";
  }
});
</script></body></html>"""




@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
