#!/bin/sh
# Usage: sh deploy_space.sh   (commit your work on main first)
set -e
HF_USER="johan3231"
SPACE="phishing-checker"
SRC="$(pwd)"
TMP="$(mktemp -d)"
git clone -q --depth 1 "file://$SRC" "$TMP/app"
cd "$TMP/app"
rm -rf .git data models/url_model.joblib
git init -q -b main
git lfs install --local
git lfs track "*.joblib"
git add -A
git commit -q -m "Deploy to Hugging Face Space"
git remote add space "https://huggingface.co/spaces/$HF_USER/$SPACE"
git push space main --force
cd "$SRC"
rm -rf "$TMP"y