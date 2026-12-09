"""Stages C/D/E for classical models. Baseline = logistic regression on HOG+colour+LBP.
Scaler / PCA are fitted on the TRAIN split only; C is chosen on VALIDATION only."""
import argparse
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from solarxai.common import ROOT, load_cfg, load_split, out_dir, setup_mlflow, split_fingerprint
from solarxai.data import load_rgb
from solarxai.evalutil import metrics
from solarxai.features import handcrafted

cfg = load_cfg()
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="final", choices=["tune", "final"])
args = ap.parse_args()
od = out_dir(cfg)
df = load_split(cfg)
fp = split_fingerprint(df)
fc = od / "cache" / f"feat_{cfg['classical']['feat_size']}_{fp}.npy"
fc.parent.mkdir(exist_ok=True)
if fc.exists():
    X = np.load(fc)
else:
    X = np.stack([handcrafted(load_rgb(ROOT / cfg["data_dir"] / p), cfg["classical"]["feat_size"]) for p in df.rel_path])
    np.save(fc, X)
y = df.label.to_numpy()
tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
cc = cfg["classical"]
mlflow, exp = setup_mlflow(cfg)


def make(family, C, seed):
    if family == "logreg_baseline":
        return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000, class_weight="balanced"))
    if family == "svm_rbf":
        return make_pipeline(StandardScaler(), PCA(min(200, int(tr.sum()) - 1), random_state=seed),
                             SVC(C=C, kernel="rbf", probability=True, class_weight="balanced", random_state=seed))
    return RandomForestClassifier(n_estimators=cc["rf_trees"], class_weight="balanced", random_state=seed, n_jobs=-1)


grids = {"logreg_baseline": cc["logreg_C"], "svm_rbf": cc["svm_C"], "random_forest": [None]}


def log_run(family, C, seed, stage, model, pv):
    with mlflow.start_run(run_name=f"{family}-C{C}-s{seed}") as run:
        mlflow.set_tags(dict(stage=stage, family=family, kind="classical", seed=str(seed)))
        mlflow.log_params(dict(family=family, C=C, seed=seed, features="HOG+HSV+RGBstats+LBP", n_features=X.shape[1],
                               feat_size=cc["feat_size"], split_fingerprint=fp, n_train=int(tr.sum()), n_val=int(va.sum()),
                               fitted_on="train only (scaler/PCA/model)"))
        vm = metrics(y[va], pv, prefix="val_")
        mlflow.log_metrics(vm)
        if stage == "final":
            with tempfile.TemporaryDirectory() as t:
                f = Path(t) / "model.joblib"
                joblib.dump(model, f)
                mlflow.log_metric("model_size_mb", f.stat().st_size / 1e6)
            info = mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")
            mlflow.set_tag("model_uri", info.model_uri)
        print(f"[{stage}] {family} C={C} seed {seed}: val macro-F1 {vm['val_macro_f1']:.3f}")
        return vm["val_macro_f1"]


for family, Cs in grids.items():
    # 1) tuning: every candidate C on seed 42, scored on VALIDATION only, each one logged as a 'tune' run
    scores = {}
    for C in Cs:
        m = make(family, C, cfg["seed"]).fit(X[tr], y[tr])
        scores[C] = log_run(family, C, cfg["seed"], "tune", m, m.predict_proba(X[va]))
    bestC = max(scores, key=scores.get)
    if len(Cs) > 1 and bestC in (Cs[0], Cs[-1]):
        print(f"WARNING: {family} picked C={bestC}, an edge of the grid {Cs}; consider widening it")
    if args.stage == "tune":
        continue
    # 2) final: the chosen C with every training seed (logistic regression is deterministic, so its seeds agree)
    for seed in cfg["train_seeds"]:
        m = make(family, bestC, seed).fit(X[tr], y[tr])
        log_run(family, bestC, seed, "final", m, m.predict_proba(X[va]))
