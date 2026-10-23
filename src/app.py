import ipaddress
import socket
import sys
from pathlib import Path
from urllib.parse import urlparse

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predict_html import predict

app = FastAPI(title="HTML Phishing Detector")


class Req(BaseModel):
    url: str


def check_url_is_safe_to_open(url):
    p = urlparse(url)
    if p.scheme not in ("http", "https") or not p.hostname:
        raise HTTPException(400, "Please enter a full URL starting with http:// or https://")
    try:
        infos = socket.getaddrinfo(p.hostname, None)
    except socket.gaierror:
        raise HTTPException(400, "This website name could not be found.")
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (ip.is_private or ip.is_loopback or ip.is_link_local
                or ip.is_reserved or ip.is_multicast):
            raise HTTPException(400, "This address is not allowed.")


@app.post("/api/check")
def check(req: Req):  # plain def: FastAPI runs it in a thread, Playwright needs that
    url = req.url.strip()
    check_url_is_safe_to_open(url)
    r = predict(url)
    if "error" in r:
        raise HTTPException(502, "Could not open this page: " + r["error"])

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
<button id="b">Check</button>
<div id="out"></div>
<p><small>Prototype. It looks only at the page HTML, not the URL or the look of the page.
It can be wrong. Never trust it alone.</small></p>
<script>
const out=document.getElementById("out");
document.getElementById("b").onclick=async()=>{
  out.style.display="block"; out.className="err"; out.textContent="Checking... (can take 10-20 seconds)";
  try{
    const r=await fetch("/api/check",{method:"POST",headers:{"Content-Type":"application/json"},
      body:JSON.stringify({url:document.getElementById("u").value})});
    const d=await r.json();
    if(!r.ok){out.textContent=d.detail;return;}
    out.className=d.verdict==="PHISHING"?"bad":"good";
    out.textContent="";
    const h=document.createElement("b");
    h.textContent=d.verdict+" (phishing probability "+(d.phishing_probability*100).toFixed(1)+"%)";
    out.appendChild(h);
    d.notes.forEach(n=>{const p=document.createElement("div");p.textContent="- "+n;out.appendChild(p);});
  }catch(e){out.textContent="Something went wrong.";}
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)