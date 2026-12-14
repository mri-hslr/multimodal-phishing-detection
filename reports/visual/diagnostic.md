# Visual modality diagnostic

## Initial audit

Audit run against the existing `data/collected/*/shot.json` and `screenshot.png` files, without opening any saved HTML. All 460 `ok=true` records had a readable screenshot, and all screenshots were 1280×800.

| Existing hash split | Pages | Phishing | Distinct hostnames |
|---|---:|---:|---:|
| Train | 330 | 37 | 325 |
| Validation | 76 | 4 | 76 |
| Test | 54 | 12 | 50 |

Hostnames did not cross splits. The tiny validation positive count makes validation ROC-AUC extremely unstable: with four positive examples, the reported 0.9757 is not strong evidence of generalization. The test set has 12 positive pages across only 8 phishing hostnames. Its page-level 0.6468 ROC-AUC is the better warning, though its uncertainty is also wide.

SHA-256 found 9 groups of byte-identical screenshots (22 records total); 2 groups cross split boundaries (7 records). A 64-bit difference hash at Hamming distance ≤2 found 34 cross-split pairs involving 23 records. This low-resolution hash is only a review signal: its largest connected visual-similarity cluster spans 19 screenshots, likely merging unrelated sparse/error pages. It is therefore not used to remove samples or define folds. The improved trainer excludes development images whose exact SHA-256 also occurs in the fixed test set, and groups same-host and exact-copy records together during development cross-validation. The original fixed test membership is unchanged.

Campaign IDs, brand labels, and layout annotations are absent. Therefore campaign-level leakage and whether the test set represents future phishing layouts cannot be determined from available metadata. The uniform 1280×800 size reflects the collector viewport, not a diverse resolution distribution.

## Evaluation correctness

Labels are read as `label=1` phishing; the predicted probability is sigmoid(logit), so higher scores mean more likely phishing. Confusion matrices use `[[TN, FP], [FN, TP]]`. The saved baseline checkpoint was evaluated independently on the fixed 54-page test split; the result reproduces the user's reported confusion matrix and metrics. Training and inference both resize to 224×224 and use ImageNet normalization. The original trainer selected weights on the four-positive validation set and used threshold 0.5; the updated trainer selects a threshold from grouped out-of-fold development predictions only.

## Baseline checkpoint on fixed test

- Accuracy: 0.741
- Precision: 0.429; recall: 0.500; F1: 0.462
- ROC-AUC: 0.647; PR-AUC: 0.482
- Specificity: 0.810; false-positive rate: 0.190; false-negative rate: 0.500
- Page-level confusion matrix: `[[34, 8], [6, 6]]`
- Page-level bootstrap 95% percentile intervals: ROC-AUC [0.421, 0.844], precision [0.154, 0.706], recall [0.200, 0.800]. These intervals are wide because the test split is small.
- At website level (mean page probability per hostname): 50 sites / 8 phishing sites; accuracy 0.800, precision 0.429, recall 0.750, ROC-AUC 0.786, PR-AUC 0.565, confusion matrix `[[34, 8], [2, 6]]`. Website bootstrap intervals are also broad: ROC-AUC [0.553, 0.967], precision [0.154, 0.714], recall [0.400, 1.000]. This is the more relevant unit for unseen-site generalization, but eight positive websites are still far too few for a stable estimate.

The 0.2 threshold catches 8/12 phishing pages but falsely flags 31/42 legitimate pages. The test threshold table is descriptive only; thresholds must be chosen from grouped out-of-fold development predictions.

See `test_metrics.json`, `test_predictions.csv`, `test_website_predictions.csv`, `test_roc_curve.svg`, `test_pr_curve.svg`, and the website-level ROC/PR SVG files for full metrics and sample IDs. Prediction CSV marks false negatives and false positives for manual screenshot review. A CSV URL is included to locate the corresponding screenshot; it is not loaded by this report. `cv_smoke/` contains the two-fold, one-epoch smoke histories and explicitly labeled training/validation loss and AUC plots; those plots are pipeline checks, not a full learning-curve analysis.

## Controlled model work

`src/models/train_visual.py` now supports reproducible grouped CV experiments. Default configuration uses ImageNet EfficientNet-B0, a frozen backbone followed by upper-block fine-tuning with separate head/backbone learning rates, early stopping, mild screenshot-safe augmentation, and weighted BCE. Alternatives are available through CLI flags for ResNet50 and MobileNetV3-Small; ordinary BCE, focal loss, and weighted sampling; baseline or mild augmentation.

A two-fold, one-epoch pipeline smoke run (not a model comparison and not enough to recommend a model) completed on development data: page-level OOF ROC-AUC 0.638 and PR-AUC 0.153; website-level OOF ROC-AUC 0.618 and PR-AUC 0.125. The two folds took about 4.6 minutes total and final development fit about 1.3 minutes on this CPU environment. It confirms grouped splitting, training, OOF prediction, threshold selection, and checkpoint writing work. Its deliberately short settings are not comparable to the reported baseline and are not evidence of improvement. Do not use this smoke score as a final result.

To compare settings fairly, run each configuration with the same five folds, seed, epoch budget, and batch size, writing each run to a separate output directory. Keep the final test set untouched until selecting the configuration. Given only 39 development phishing pages after exact cross-test duplicate exclusion and 12 test phishing pages, uncertainty remains high; adding newer, independently collected phishing websites is needed for a reliable generalization claim.

## Screenshot error review

The false negatives cluster into two website/campaign groups: three paths on the same `pages.dev` host show Amazon-branded gift-card/product pages, and two `facebooknenys.blogspot.com` paths show nearly identical Facebook-styled pages. The model assigns low probabilities to these brand imitations, consistent with the visual resemblance to legitimate commerce/social pages. They are correlated examples, not five independent failures.

False positives are spread across unrelated legitimate hosts. The reviewed captures include a “coming soon” business site, a service shutdown notice, a telecom/product landing page, and ordinary storefront or software pages. The current model appears to treat some forms, cards, or unusual layouts as suspicious without recognizing the legitimate site context. This is a visual-only diagnosis from saved screenshots and labels; no saved HTML or live page was opened. The screenshot sheet is not committed; sample IDs and probabilities are preserved in the prediction CSVs.
