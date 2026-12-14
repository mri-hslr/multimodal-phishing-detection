# Reproducible visual experiments

Each command uses the same five grouped folds, seed, batch size, and early-stopping rule. Each writes its configuration, fold histories, OOF sample IDs and scores, pooled OOF metrics, and selected OOF threshold to a separate folder. None trains on the fixed test split. Run `src/models/evaluate_visual.py` only after selecting the configuration; its threshold comparison is reporting only.

Run E0 first to establish a grouped-CV reference resembling the old EfficientNet training recipe. E1 is the hash and duplicate audit documented in `diagnostic.md`. E2 is conservative upper-block transfer learning. Change one factor at a time for E3-E5; select E6 based on grouped OOF metrics, never the fixed test metrics.

```sh
# E0: EfficientNet-B0, ImageNet, old-style augmentation and full unfreeze after 5 head epochs
.venv/bin/python src/models/train_visual.py --backbone efficientnet_b0 --loss weighted --sampler none --augmentation baseline --unfreeze-scope all --unfreeze-epoch 6 --epochs 10 --head-lr 1e-3 --backbone-lr 1e-4 --output-dir reports/visual/E0 --model-path models/visual_E0.pt

# E2: conservative upper-block fine-tuning
.venv/bin/python src/models/train_visual.py --backbone efficientnet_b0 --loss weighted --sampler none --augmentation baseline --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E2 --model-path models/visual_E2.pt

# E3a/E3b: compare ordinary BCE and focal loss with E2 settings
.venv/bin/python src/models/train_visual.py --backbone efficientnet_b0 --loss bce --sampler none --augmentation baseline --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E3_bce --model-path models/visual_E3_bce.pt
.venv/bin/python src/models/train_visual.py --backbone efficientnet_b0 --loss focal --sampler none --augmentation baseline --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E3_focal --model-path models/visual_E3_focal.pt

# E3c: weighted sampler with ordinary BCE (sampling occurs within training folds only)
.venv/bin/python src/models/train_visual.py --backbone efficientnet_b0 --loss bce --sampler weighted --augmentation baseline --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E3_sampler --model-path models/visual_E3_sampler.pt

# E4: realistic mild augmentation, compared with E2's baseline augmentation
.venv/bin/python src/models/train_visual.py --backbone efficientnet_b0 --loss weighted --sampler none --augmentation mild --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E4 --model-path models/visual_E4.pt

# E5a/E5b: architecture comparison using E2 loss, augmentation and fine-tuning
.venv/bin/python src/models/train_visual.py --backbone resnet50 --loss weighted --sampler none --augmentation baseline --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E5_resnet50 --model-path models/visual_E5_resnet50.pt
.venv/bin/python src/models/train_visual.py --backbone mobilenet_v3_small --loss weighted --sampler none --augmentation baseline --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E5_mobilenet --model-path models/visual_E5_mobilenet.pt

# E6: after comparing E2-E5 OOF results, substitute the selected settings below
# (this example shows E2 plus E4's augmentation only if those runs justify it)
.venv/bin/python src/models/train_visual.py --backbone efficientnet_b0 --loss weighted --sampler none --augmentation mild --unfreeze-scope upper --unfreeze-epoch 4 --epochs 10 --head-lr 3e-4 --backbone-lr 1e-5 --output-dir reports/visual/E6 --model-path models/visual_model.pt
.venv/bin/python src/models/evaluate_visual.py --model-path models/visual_model.pt --output-dir reports/visual/E6
```

For an apples-to-apples decision, compare pooled grouped OOF ROC-AUC, PR-AUC, and the precision/recall at each model's OOF-selected threshold. Do not select on the fixed test. A robust final claim needs more independent phishing domains and preferably a later-time test set. Full five-fold runs take substantially longer than the one-epoch smoke check.
