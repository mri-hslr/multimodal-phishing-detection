import re
import ipaddress
from pathlib import Path
from urllib.parse import urlparse

import joblib
import pandas as pd
import tldextract

# Project root: new_major/
ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = ROOT / "HTML_features" / "models" / "url_model_xgb_17features.joblib"

# Load the trained model once
bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
FEATURES = bundle["features"]
THRESHOLD = float(bundle["threshold"])

extractor = tldextract.TLDExtract(
    suffix_list_urls=(),
    include_psl_private_domains=True
)

def extract_features(url):
    url = str(url).strip()

    parsed = urlparse(url if "://" in url else "http://" + url)
    hostname = parsed.hostname or ""

    extracted = extractor(hostname)

    domain = hostname
    subdomain = extracted.subdomain
    tld = extracted.suffix

    try:
        ipaddress.ip_address(hostname)
        is_ip = 1
    except ValueError:
        is_ip = 0

    url_length = len(url)
    letters = sum(c.isalpha() for c in url)
    digits = sum(c.isdigit() for c in url)

    obfuscated = re.findall(r"%[0-9a-fA-F]{2}", url)
    no_obfuscated = len(obfuscated)

    equals_count = url.count("=")
    qmark_count = url.count("?")
    ampersand_count = url.count("&")

    other_special = sum(
        not c.isalnum() and c not in "=?&"
        for c in url
    )

    return {
        "URLLength": url_length,
        "DomainLength": len(domain),
        "IsDomainIP": is_ip,
        "TLDLength": len(tld),
        "NoOfSubDomain": len(subdomain.split(".")) if subdomain else 0,
        "HasObfuscation": int(no_obfuscated > 0),
        "NoOfObfuscatedChar": no_obfuscated,
        "ObfuscationRatio": no_obfuscated / url_length if url_length else 0,
        "NoOfLettersInURL": letters,
        "LetterRatioInURL": letters / url_length if url_length else 0,
        "NoOfDegitsInURL": digits,
        "DegitRatioInURL": digits / url_length if url_length else 0,
        "SpacialCharRatioInURL": other_special / url_length if url_length else 0,
        "NoOfEqualsInURL": equals_count,
        "NoOfQMarkInURL": qmark_count,
        "NoOfAmpersandInURL": ampersand_count,
        "NoOfOtherSpecialCharsInURL": other_special,
        "SpacialCharRatioInURL": other_special / url_length if url_length else 0
    }

def predict_url(url):
    features = extract_features(url)

    # Keep exactly the feature order used during training
    X = pd.DataFrame([features])[FEATURES]

    probability = float(model.predict_proba(X)[0, 1])

    prediction = int(probability >= THRESHOLD)

    verdict = "PHISHING" if prediction == 1 else "LEGITIMATE"

    return {
        "url": url,
        "verdict": verdict,
        "phishing_probability": round(probability, 4),
        "threshold": THRESHOLD
    }
