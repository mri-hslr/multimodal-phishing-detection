# Baseline versus improved pipeline

| Run | Evaluation partition | Pages / phishing | ROC-AUC | PR-AUC | Interpretation |
|---|---|---:|---:|---:|---|
| Existing EfficientNet checkpoint | Fixed hash test, page-level | 54 / 12 (8 phishing hosts) | 0.647 | 0.482 | Baseline held-out result; metrics and confusion matrix reproduce the supplied output. Website-aggregated ROC-AUC is 0.786, based on only 8 positive sites. |
| New trainer pipeline smoke | 2-fold grouped OOF on development, 1 epoch per fold | 401 / 39 (34 phishing hosts) | 0.638 page / 0.618 website | 0.153 page / 0.125 website | Pipeline validation only; intentionally too short to compare as a trained model. |

These rows are not an apples-to-apples model comparison: they use different evaluation protocols and the smoke run trained only one epoch. No model improvement is claimed. A fair comparison requires running E0-E5 with matching five-fold grouped CV settings, selecting one configuration using development OOF results, then evaluating that final configuration once on the fixed test set.
