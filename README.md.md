# Solar Panel Defect Classification - Phase 2 (code, MLOps, Explainable AI)

Course: Selected Topics in AI (SOIT, Newgiza University). Continues the Phase 1 paper
*Solar Panel Defect Detection Using Artificial Intelligence for Sustainable Energy*.

**Task.** Classify a single RGB photo of a PV panel into six states: bird droppings, clean, dusty,
electrical damage, physical damage, snow cover. **Dataset.** PV Panel Defect Dataset (Kaggle,
`alicjalena/pv-panel-defect-dataset`), 1,574 images in the provided train/val/test folders.

## Pipeline (stages follow the Phase 2 brief)

| Stage | Script | What it does |
|---|---|---|
| A. Data audit | `scripts/01_audit.py` | class counts, image sizes, unreadable files, two-stage duplicate detection (pHash + colour-thumbnail check), clusters, **label-conflict check**, leakage in the provided split |
| B. Split first | `scripts/02_split.py` | keeps one image per duplicate cluster, drops clusters with conflicting labels, then a seeded, class-stratified, **group-aware** 70/15/15 split; automatic leakage test |
| C. Preprocess | `solarxai/train.py`, `03_...py` | scaler, PCA, class weights are fitted on **train only**; augmentation is applied to train only |
| D. Baseline | `scripts/03_train_classical.py` | logistic regression on HOG + colour + LBP features is the bar to beat (SVM and Random Forest are extra reference rows); every C candidate is logged as a `tune` run |
| E. Main models | `scripts/04_train_deep.py` | ResNet-50 and EfficientNet-B0 (ImageNet transfer, two-phase fine-tuning) and a 4-block CNN from scratch; stage-2 learning rate tuned on **validation** only (1e-4, 3e-4, 1e-3); 3 training seeds |
| Register | `scripts/05_select_register.py` | ranks families by mean validation macro-F1, registers them in the MLflow Model Registry, sets aliases `champion`, `challenger`, `baseline` |
| F. Test once | `scripts/06_test_once.py` | evaluates every final model on the test split once (a lock file blocks a second run); accuracy, macro-F1, per-class recall, ROC-AUC, confusion matrix, misclassified list, bootstrap 95% CI; McNemar test champion vs challenger / baseline (in 08) |
| G. XAI | `scripts/07_xai_gradcam.py` | Grad-CAM on the registered champion: global view, local view (correct and misclassified), shortcut check, three sanity checks |
| Report | `scripts/08_report.py` | tables/figures for the paper and the exported MLflow run table |

`run_pipeline.sh` runs everything in order. `python -m pytest -q` runs the leakage tests.

## Reproduce

```bash
pip install -r requirements.txt
# put the unzipped dataset in data/raw/  (data/raw/train/Bird-drop/..., val/..., test/...)
bash run_pipeline.sh
mlflow ui --backend-store-uri sqlite:///mlflow.db     # browse runs and the Model Registry
```
Settings live in `config.yaml`. Seeds: split seed 42, training seeds 42/43/44. A GPU is optional;
The notebook [`notebooks/solar-phase2-pipeline-kaggle.ipynb`](notebooks/solar-phase2-pipeline-kaggle.ipynb) runs the same scripts on a free Kaggle GPU (about 30 minutes; about 10x faster than CPU) and is saved with its outputs.

ImageNet weights: ResNet-50 uses the classic torchvision weights (`resnet50-0676ba61.pth`), EfficientNet-B0 the
`timm` "RA" weights (GitHub release asset). The URL actually used is logged to MLflow as `pretrained_weights`.

## MLflow

* Tracking: `sqlite:///mlflow.db`, one experiment `solar-defect-phase2`. Every run stores parameters, metrics,
  curves, the model and (after stage F) the test metrics and confusion matrix.
  Tags: `stage` (`data` / `tune` / `final` / `xai`), `family`, `seed`. The `data` run stores the split table, `splits.csv`, the audit summary and `config.yaml`, so every model run can be traced to the exact split (`split_fingerprint`).
* Registry: model `solar-panel-classifier`, one version per model family (best-validation seed),
  aliases `champion` / `challenger` / `baseline`. The XAI script loads `models:/solar-panel-classifier@champion`.
* Evidence for the submission: `mlflow_evidence/` (exported run table, registry table, screenshots).

## Roles and responsibilities

Each member committed their own part from their own GitHub account.

| Member | Responsibilities | Files |
|---|---|---|
| Asmaa Ibrahim (202300620) | Repository setup, data loading, data audit and duplicate detection, leakage-safe grouped split and leakage test, hand-crafted features and classical baselines, one-time test evaluation (bootstrap CI, McNemar), Kaggle notebook | `README.md`, `requirements.txt`, `config.yaml`, `.gitignore`, `solarxai/common.py`, `data.py`, `features.py`, `evalutil.py`, `scripts/01_audit.py`, `02_split.py`, `03_train_classical.py`, `06_test_once.py`, `tests/`, `outputs/` tables, `notebooks/` |
| Hana Ahmed (202301071) | CNN and transfer-learning models and training, MLflow tracking and Model Registry (champion/challenger), Grad-CAM explanations and sanity checks, results report and figures, paper | `solarxai/models.py`, `train.py`, `gradcam.py`, `scripts/04_train_deep.py`, `05_select_register.py`, `07_xai_gradcam.py`, `08_report.py`, `run_pipeline.sh`, `mlflow.db`, `mlflow_evidence/`, `outputs/figures/`, `outputs/xai_*`, `paper/` |

Do not commit `data/`, `mlartifacts/` or `outputs/cache/` (see `.gitignore`).

## Layout

```
config.yaml  run_pipeline.sh  requirements.txt
solarxai/    data.py  features.py  models.py  train.py  gradcam.py  evalutil.py  common.py
scripts/     01_audit ... 08_report
tests/       test_leakage.py
notebooks/   solar-phase2-pipeline-kaggle.ipynb (saved with outputs)
outputs/     audit, split table, results, figures   (cache is git-ignored)
mlflow_evidence/   exported runs, registry table, screenshots
paper/       updated paper (PDF)
```
