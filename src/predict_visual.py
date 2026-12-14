import sys
import tempfile
from pathlib import Path

import torch
from PIL import Image
from playwright.sync_api import sync_playwright
from torch import nn
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from security import is_public_url


def _guard(route):
    url = route.request.url
    if route.request.resource_type in {"media", "font"}:
        route.abort()
    elif url.startswith(("data:", "blob:", "about:")) or is_public_url(url):
        route.continue_()
    else:
        route.abort()


def _unavailable(url, reason):
    return {"url": url, "phishing_probability": None,
            "verdict": "UNAVAILABLE", "error": str(reason)[:300]}


def _model_for(backbone):
    if backbone == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    elif backbone == "resnet50":
        model = models.resnet50(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 1)
    elif backbone == "mobilenet_v3_small":
        model = models.mobilenet_v3_small(weights=None)
        model.classifier[3] = nn.Linear(model.classifier[3].in_features, 1)
    else:
        raise ValueError(f"Unsupported checkpoint backbone: {backbone}")
    return model


def predict(url):
    if not is_public_url(url):
        return _unavailable(url, "URL must use HTTP(S) and resolve only to public IP addresses")
    checkpoint_path = ROOT / "models" / "visual_model.pt"
    if not checkpoint_path.is_file():
        return _unavailable(url, "Visual model checkpoint is missing")
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        config = checkpoint.get("config", {})
        model = _model_for(config.get("backbone", "efficientnet_b0"))
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
    except Exception as exc:
        return _unavailable(url, f"Could not load visual model: {exc}")

    try:
        with tempfile.TemporaryDirectory(prefix="visual-predict-") as temporary:
            screenshot = Path(temporary) / "screenshot.png"
            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(headless=True, args=["--disable-dev-shm-usage"])
                context = browser.new_context(viewport={"width": 1280, "height": 800},
                                              accept_downloads=False,
                                              ignore_https_errors=True)
                try:
                    page = context.new_page()
                    page.route("**/*", _guard)
                    response = page.goto(url, timeout=15000, wait_until="load")
                    if not response or not 200 <= response.status < 300:
                        return _unavailable(url, f"Page returned HTTP {response.status if response else 'no response'}")
                    page.wait_for_timeout(1500)
                    page.screenshot(path=str(screenshot), full_page=False)
                finally:
                    context.close()
                    browser.close()
            preprocessing = transforms.Compose([
                transforms.Resize((224, 224)), transforms.ToTensor(),
                transforms.Normalize([.485, .456, .406], [.229, .224, .225]),
            ])
            with Image.open(screenshot) as image:
                image = image.convert("RGB")
                if image.getbbox() is None:
                    return _unavailable(url, "Screenshot is blank")
                tensor = preprocessing(image).unsqueeze(0)
            with torch.no_grad():
                probability = torch.sigmoid(model(tensor)).item()
        threshold = float(checkpoint.get("threshold", .5))
        return {"url": url, "phishing_probability": probability,
                "verdict": "PHISHING" if probability >= threshold else "LEGITIMATE"}
    except Exception as exc:
        return _unavailable(url, f"Visual capture or prediction failed: {exc}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python src/predict_visual.py <url>")
    print(predict(sys.argv[1]))
