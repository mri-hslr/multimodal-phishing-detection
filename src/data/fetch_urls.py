import io
import random
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "url_lists"
OUT.mkdir(parents=True, exist_ok=True)
random.seed(42)


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=60).read()


# legit (label 0)
z = zipfile.ZipFile(io.BytesIO(get("https://tranco-list.eu/top-1m.csv.zip")))
rows = z.read(z.namelist()[0]).decode().splitlines()[:300000]
domains = [r.split(",")[1] for r in rows]
legit = ["https://" + d for d in random.sample(domains, 800)]

# phishing (label 1)
feed = get("https://openphish.com/feed.txt").decode().splitlines()
phish = [u.strip() for u in feed if u.startswith("http")]
phish = random.sample(phish, min(2000, len(phish)))

data = [(u, 0) for u in legit] + [(u, 1) for u in phish]
random.shuffle(data)

with open(OUT / "urls.csv", "w") as f:
    f.write("url,label\n")
    for u, l in data:
        f.write(f'"{u}",{l}\n')

print("legit:", len(legit), "phishing:", len(phish))