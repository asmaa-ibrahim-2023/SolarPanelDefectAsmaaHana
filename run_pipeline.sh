#!/usr/bin/env bash
# Runs the whole Phase 2 pipeline in the order required by the brief (A -> B -> C/D -> E -> register -> F -> G).
# Usage: bash run_pipeline.sh        (expects the dataset in data/raw/, see config.yaml)
set -euo pipefail
cd "$(dirname "$0")"
python scripts/01_audit.py                       # A. data audit
python scripts/02_split.py                       # B. split first + leakage test
python -m pytest -q tests                        #    automatic leakage tests
python scripts/03_train_classical.py --stage final   # C/D. train-only preprocessing + baseline (and SVM, RF)
python scripts/04_train_deep.py --stage tune     # E. tune on validation only
python scripts/04_train_deep.py --stage final    #    final runs, 3 seeds
python scripts/05_select_register.py             # Model Registry: champion / challenger / baseline
python scripts/06_test_once.py                   # F. test once (lock file prevents a second run)
python scripts/07_xai_gradcam.py                 # G. Grad-CAM + sanity checks on the champion
python scripts/08_report.py                      # tables, figures, MLflow run export
