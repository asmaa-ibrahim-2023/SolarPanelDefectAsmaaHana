"""Stage F - evaluate every final model on the held-out TEST split exactly once.

A lock file makes a second run refuse to start (use --force only for a smoke test)."""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from solarxai.common import ROOT, find_runs, image_cache, load_cfg, load_split, out_dir, setup_mlflow
from solarxai.data import load_rgb
from solarxai.evalutil import bootstrap_ci, conf_mat, metrics
from solarxai.features import handcrafted
from solarxai.train import predict_probs

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
args = ap.parse_args()
cfg = load_cfg()
od = out_dir(cfg)
lock = od / "test_done.lock"
if lock.exists() and not args.force:
    sys.exit(f"{lock} exists: the test set was already used. Refusing to evaluate again.")
mlflow, exp = setup_mlflow(cfg)
df = load_split(cfg)
te = (df.split == "test").to_numpy()
y_te = df.label.to_numpy()[te]
X_te = image_cache(cfg, df, cfg["img_size"])[te]
paths_te = df.rel_path[te].tolist()
# optional "leak study": the originally provided test folder (mostly duplicates of training images)
aud = pd.read_csv(od / "audit_images.csv")
orig = aud[aud.orig_split == "test"]
has_orig = len(orig) > 0
if has_orig:
    from solarxai.common import ROOT
    import cv2
    X_orig = np.stack([cv2.resize(load_rgb(ROOT / cfg["data_dir"] / p), (cfg["img_size"],) * 2, interpolation=cv2.INTER_AREA) for p in orig.rel_path])
    y_orig = orig.label.to_numpy()
runs = find_runs(cfg, "tags.stage = 'final'")
cls = cfg["classes"]
rows = []
for _, r in runs.iterrows():
    kind, fam, run_id, uri = r["tags.kind"], r["tags.family"], r["run_id"], r["tags.model_uri"]
    if kind == "deep":
        model = mlflow.pytorch.load_model(uri).cpu()
        pt = predict_probs(model, X_te, "cpu")
        po = predict_probs(model, X_orig, "cpu") if has_orig else None
        torch.set_num_threads(1)
        one = X_te[:1]
        predict_probs(model, one, "cpu")
        t0 = time.time()
        for i in range(30):
            predict_probs(model, X_te[i % len(X_te):i % len(X_te) + 1], "cpu")
        ms = (time.time() - t0) / 30 * 1000
        torch.set_num_threads(2)
    else:
        model = mlflow.sklearn.load_model(uri)
        fs = cfg["classical"]["feat_size"]
        Xf = np.stack([handcrafted(load_rgb(ROOT / cfg["data_dir"] / p), fs) for p in paths_te])
        pt = model.predict_proba(Xf)
        po = model.predict_proba(np.stack([handcrafted(load_rgb(ROOT / cfg["data_dir"] / p), fs) for p in orig.rel_path])) if has_orig else None
        t0 = time.time()
        for p in paths_te[:20]:
            model.predict_proba(handcrafted(load_rgb(ROOT / cfg["data_dir"] / p), fs)[None])
        ms = (time.time() - t0) / 20 * 1000
    m = metrics(y_te, pt, prefix="test_")
    lo, hi = bootstrap_ci(y_te, pt, lambda a, b: accuracy_score(a, b.argmax(1)))
    f_lo, f_hi = bootstrap_ci(y_te, pt, lambda a, b: f1_score(a, b.argmax(1), average="macro", labels=range(6), zero_division=0))
    m.update(test_accuracy_ci_lo=lo, test_accuracy_ci_hi=hi, test_macro_f1_ci_lo=f_lo, test_macro_f1_ci_hi=f_hi,
             inference_ms_per_img_cpu=ms)
    if has_orig:
        m["origtest_accuracy"] = float(accuracy_score(y_orig, po.argmax(1)))
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics(m)
        with tempfile.TemporaryDirectory() as t:
            cm = conf_mat(y_te, pt)
            fig, ax = plt.subplots(figsize=(4.6, 4))
            ax.imshow(cm, cmap="Blues")
            for i in range(6):
                for j in range(6):
                    ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_xticks(range(6)); ax.set_yticks(range(6))
            ax.set_xticklabels(cls, rotation=45, ha="right", fontsize=7); ax.set_yticklabels(cls, fontsize=7)
            ax.set_xlabel("predicted"); ax.set_ylabel("true")
            fig.tight_layout(); fig.savefig(Path(t) / "test_confusion.png", dpi=150); plt.close(fig)
            np.save(Path(t) / "test_probs.npy", pt)
            pred = pt.argmax(1)
            wrong = pd.DataFrame(dict(rel_path=np.array(paths_te)[pred != y_te], true=np.array(cls)[y_te[pred != y_te]],
                                      pred=np.array(cls)[pred[pred != y_te]], confidence=pt.max(1)[pred != y_te]))
            wrong.to_csv(Path(t) / "test_misclassified.csv", index=False)
            for f in ["test_confusion.png", "test_probs.npy", "test_misclassified.csv"]:
                mlflow.log_artifact(str(Path(t) / f))
    rows.append(dict(run_id=run_id, family=fam, seed=r["tags.seed"], **m))
    print(f"{fam:18s} seed {r['tags.seed']}: test acc {m['test_accuracy']:.3f}  macro-F1 {m['test_macro_f1']:.3f}")
lock.write_text(json.dumps(dict(runs=[x["run_id"] for x in rows], when=time.strftime("%Y-%m-%d %H:%M:%S"))))
pd.DataFrame(rows).to_csv(od / "test_results_all_runs.csv", index=False)
