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

MAX_PER_MIN = 5                       # checks per visitor per minute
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


def rate_limited(ip):
    now = time.time()
    with _lock:
        q = _hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= MAX_PER_MIN:
            return True
        q.append(now)
        return False


@app.post("/api/check")
def check(req: Req, request: Request):  # plain def: runs in a thread (Playwright needs that)
    if rate_limited(client_ip(request)):
        raise HTTPException(429, "Too many checks. Please wait a minute.")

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

    if rate_limited(client_ip(request)):
        raise HTTPException(429, "Too many checks. Please wait a minute.")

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

    if rate_limited(client_ip(request)):
        raise HTTPException(429, "Too many checks. Please wait a minute.")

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

    if rate_limited(client_ip(request)):
        raise HTTPException(429, "Too many checks. Please wait a minute.")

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
<title>Phishing Checker</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:640px;margin:40px auto;padding:0 16px}
 input{width:100%;padding:10px;font-size:16px;box-sizing:border-box}
 button{margin-top:10px;padding:10px 18px;font-size:16px;cursor:pointer}
 #out{margin-top:20px;padding:14px;border-radius:8px;display:none}
 .bad{background:#fde2e2}.good{background:#e0f5e4}.err{background:#eee}
 small{color:#555}
</style></head><body>
<h2>Phishing Checker (HTML model)</h2>
<p>Paste a website link. We open it safely, read its HTML, and predict.</p>
<input id="u" placeholder="https://example.com">
<button onClick="checkURL()">Check URL</button>
<button onClick="checkHTML()">Check HTML</button>
<button onClick="checkAdaptive()">Check Adaptive (URL + HTML)</button>
<button onClick="checkStatic()">Check Static Fusion (URL + HTML)</button>
<div id="out"></div>
<p><small>Prototype. It looks only at the page HTML and the URL or the look of the page.
It can be wrong.</small></p>
<script>
const out = document.getElementById("out");

async function runCheck(endpoint, modelName) {

    const url = document.getElementById("u").value;

    out.style.display = "block";
    out.className = "err";
    out.textContent = "Checking using " + modelName + "...";

    try {

        const response = await fetch(endpoint, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({url: url})
        });

        const data = await response.json();

        if (!response.ok) {
            out.textContent = data.detail || "Something went wrong.";
            return;
        }

        out.className =
            data.verdict === "PHISHING" ? "bad" : "good";

        out.textContent = "";

        const heading = document.createElement("h3");

        heading.textContent =
            modelName + ": " + data.verdict;

        out.appendChild(heading);

        const probability = document.createElement("p");

        probability.textContent =
            "Phishing Probability: " +
            (data.phishing_probability * 100).toFixed(2) + "%";

        out.appendChild(probability);

    } catch (error) {

        out.className = "err";
        out.textContent = "Something went wrong.";

    }
}
function checkURL() {
    runCheck("/api/check-url", "URL Model");
}

function checkHTML() {
    runCheck("/api/check", "HTML Model");
}

function checkAdaptive() {
    runCheck("/api/check-fused", "Adaptive Fusion");
}

function checkStatic() {
    runCheck("/api/check-static", "Static Fusion");
}
</script></body></html>"""




@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)