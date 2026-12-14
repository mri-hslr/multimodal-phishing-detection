---
title: Phishing Checker
sdk: docker
app_port: 7860
pinned: false
---

# HTML-based phishing checker

Prototype that reads a webpage's HTML and predicts phishing or legitimate.

## Retrain the URL model in Google Colab

For the recommended character-level model, open [`notebooks/train_url_char_model_colab.ipynb`](notebooks/train_url_char_model_colab.ipynb) in Google Colab and run the cells from top to bottom. It fetches the CC BY 4.0 UCI PhiUSIIL URL dataset, trains a URL-text model with registered-domain-disjoint train/validation/test groups, selects its threshold on validation data, reports held-out test metrics, and downloads `url_model_xgb_17features.joblib` (the legacy filename is retained for the app path; the bundle contains a TF-IDF text pipeline, not an XGBoost model). The notebook also adds the two user-confirmed legitimate false positives as weighted training corrections and excludes those domains from the benchmark splits; the corrections must not be counted as independent evaluation results.

[`train_url_model_colab.ipynb`](notebooks/train_url_model_colab.ipynb) is the earlier handcrafted-feature XGBoost option. It remains available for comparison, but long URLs with benign numeric paths can receive extreme scores from coarse URL counts.

To use the downloaded bundle locally, replace `models/url_model_xgb_17features.joblib` and install requirements. The app reads the bundle's feature version so the exported model and URL feature extractor stay matched. Keep the old bundle as a backup and compare validation/test results before deployment.
