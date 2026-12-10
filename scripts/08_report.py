"""Collect results from MLflow into the tables and figures used in the paper; export the MLflow run table."""
import json
import shutil
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from solarxai.common import load_cfg, out_dir, setup_mlflow

cfg = load_cfg()
od = out_dir(cfg)
fd = od / "figures"
fd.mkdir(exist_ok=True)
ev = Path(__file__).resolve().parents[1] / "mlflow_evidence"
ev.mkdir(exist_ok=True)
mlflow, exp = setup_mlflow(cfg)
client = MlflowClient()
cls = cfg["classes"]
runs = mlflow.search_runs([exp.experiment_id], output_format="pandas")
runs = runs[runs["tags.stage"].isin(["data", "tune", "final", "xai"])]

# ---- exported run table (deliverable 2) ----
keep = [c for c in runs.columns if c.startswith(("params.", "metrics.", "tags.stage", "tags.family", "tags.seed", "tags.kind"))
        or c in ("run_id", "tags.mlflow.runName", "start_time", "status")]
runs[keep].to_csv(ev / "mlflow_runs_export.csv", index=False)

fin = runs[runs["tags.stage"] == "final"].copy()
fin["family"] = fin["tags.family"]
m = lambda c: fin["metrics." + c]
order = ["logreg_baseline", "svm_rbf", "random_forest", "cnn_scratch", "efficientnet_b0", "resnet50"]
names = {"logreg_baseline": "Logistic regression (baseline)", "svm_rbf": "SVM (HOG+colour+LBP)", "random_forest": "Random Forest (HOG+colour+LBP)",
         "cnn_scratch": "CNN from scratch", "efficientnet_b0": "EfficientNet-B0 (transfer)", "resnet50": "ResNet-50 (transfer)"}
rows = []
for f in order:
    g = fin[fin.family == f]
    if g.empty:
        continue
    ms = lambda c: (g["metrics." + c].mean(), g["metrics." + c].std(ddof=1) if len(g) > 1 else 0.0)
    r = dict(model=names[f], family=f, n_seeds=len(g))
    for c in ["test_accuracy", "test_macro_f1", "test_roc_auc_macro_ovr", "val_macro_f1", "origtest_accuracy"]:
        r[c + "_mean"], r[c + "_std"] = ms(c)
    for c in ["model_size_mb", "inference_ms_per_img_cpu", "train_time_min", "params_m"]:
        if "metrics." + c in g:
            r[c] = g["metrics." + c].mean()
    for k in range(6):
        r[f"recall_{cls[k]}_mean"], r[f"recall_{cls[k]}_std"] = ms(f"test_recall_c{k}")
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv(od / "results_summary.csv", index=False)

# ---- markdown/LaTeX-ready table ----
def pm(a, b, pct=True):
    return f"{100*a:.1f} $\\pm$ {100*b:.1f}" if pct else f"{a:.3f} $\\pm$ {b:.3f}"
lines = []
for _, r in R.iterrows():
    lines.append(" & ".join([r.model, pm(r.test_accuracy_mean, r.test_accuracy_std), pm(r.test_macro_f1_mean, r.test_macro_f1_std, False),
                             pm(r.test_roc_auc_macro_ovr_mean, r.test_roc_auc_macro_ovr_std, False),
                             pm(r.val_macro_f1_mean, r.val_macro_f1_std, False)]) + r" \\")
(od / "table_main.tex").write_text("\n".join(lines))
lines = []
for _, r in R.iterrows():
    params = "-" if pd.isna(r.get("params_m")) else f"{r.params_m:.2f}"
    lines.append(" & ".join([r.model, params, f"{r.model_size_mb:.1f}", f"{r.inference_ms_per_img_cpu:.1f}", f"{r.train_time_min:.1f}" if not pd.isna(r.train_time_min) else "-"]) + r" \\")
(od / "table_efficiency.tex").write_text("\n".join(lines))
lines = []
for _, r in R.iterrows():
    lines.append(" & ".join([r.model] + [f"{100*r[f'recall_{c}_mean']:.1f}" for c in cls]) + r" \\")
(od / "table_recall.tex").write_text("\n".join(lines))
lines = []
for _, r in R.iterrows():
    lines.append(" & ".join([r.model, f"{100*r.test_accuracy_mean:.1f}", f"{100*r.origtest_accuracy_mean:.1f}", f"{100*(r.origtest_accuracy_mean-r.test_accuracy_mean):+.1f}"]) + r" \\")
(od / "table_leak.tex").write_text("\n".join(lines))

# ---- figure: model comparison ----
fig, ax = plt.subplots(1, 3, figsize=(12, 3.3))
lab = [names[f].split(" (")[0] for f in R.family]
ax[0].barh(lab, R.test_macro_f1_mean, xerr=R.test_macro_f1_std, capsize=3, color="#4477aa")
ax[0].set_xlabel("test macro-F1 (mean $\\pm$ sd, 3 seeds)")
ax[1].barh(lab, R.model_size_mb, color="#228833")
ax[1].set_xlabel("model size (MB)")
ax[1].set_yticklabels([])
ax[2].barh(lab, R.inference_ms_per_img_cpu, color="#ee6677")
ax[2].set_xlabel("inference (ms / image, CPU)")
ax[2].set_yticklabels([])
for a in ax:
    a.invert_yaxis()
fig.tight_layout()
fig.savefig(fd / "results_comparison.png", dpi=200)
plt.close(fig)

# ---- figure: per-class recall heatmap ----
H = np.array([[r[f"recall_{c}_mean"] for c in cls] for _, r in R.iterrows()])
fig, ax = plt.subplots(figsize=(7, 3.2))
im = ax.imshow(H, cmap="YlGnBu", vmin=0, vmax=1)
for i in range(H.shape[0]):
    for j in range(H.shape[1]):
        ax.text(j, i, f"{100*H[i,j]:.0f}", ha="center", va="center", fontsize=8, color="white" if H[i, j] > 0.6 else "black")
ax.set_xticks(range(6)); ax.set_xticklabels(cls, rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(R))); ax.set_yticklabels(lab, fontsize=8)
fig.tight_layout()
fig.savefig(fd / "results_recall_heatmap.png", dpi=200)
plt.close(fig)

# ---- champion: confusion matrix, confusion pairs, registry table ----
name = cfg["mlflow"]["registered_model"]
champ = client.get_model_version_by_alias(name, "champion")
run_id = champ.tags["run_id"]
p = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="test_confusion.png")
shutil.copy(p, fd / "champion_confusion_matrix.png")
probs = np.load(mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="test_probs.npy"))
sp = pd.read_csv(od / "splits.csv")
y = sp[sp.split == "test"].label.to_numpy()
pred = probs.argmax(1)
pairs = pd.Series([(cls[a], cls[b]) for a, b in zip(y, pred) if a != b]).value_counts()
pairs.to_csv(od / "champion_confusion_pairs.csv", header=["count"])
reg = []
for v in client.search_model_versions(f"name='{name}'"):
    reg.append(dict(version=v.version, family=v.tags.get("family"), seed=v.tags.get("seed"), val_macro_f1=v.tags.get("val_macro_f1"),
                    mean_val_macro_f1=v.tags.get("mean_val_macro_f1"), aliases=",".join(v.aliases)))
pd.DataFrame(reg).sort_values("version").to_csv(ev / "model_registry_table.csv", index=False)
# ---- is the champion really better? McNemar exact test on the same 119 test images ----
from scipy.stats import binomtest


def test_pred(alias):
    v = client.get_model_version_by_alias(name, alias)
    pr = np.load(mlflow.artifacts.download_artifacts(run_id=v.tags["run_id"], artifact_path="test_probs.npy")).argmax(1)
    return v.tags["family"], pr


sig = []
fam_c, pred_c = test_pred("champion")
for alias in ("challenger", "baseline"):
    try:
        fam_o, pred_o = test_pred(alias)
    except Exception:
        continue
    b = int(((pred_c == y) & (pred_o != y)).sum())     # champion right, other wrong
    c = int(((pred_c != y) & (pred_o == y)).sum())     # champion wrong, other right
    pval = binomtest(b, b + c, 0.5).pvalue if b + c else 1.0
    sig.append(dict(champion=fam_c, other=fam_o, alias=alias, champion_only_correct=b, other_only_correct=c,
                    acc_champion=float((pred_c == y).mean()), acc_other=float((pred_o == y).mean()), mcnemar_exact_p=float(pval)))
pd.DataFrame(sig).to_csv(od / "significance_mcnemar.csv", index=False)
print(pd.DataFrame(sig).round(4).to_string())

print(R[["model", "test_accuracy_mean", "test_accuracy_std", "test_macro_f1_mean", "test_macro_f1_std", "test_roc_auc_macro_ovr_mean"]].round(3).to_string())
print("champion", champ.tags["family"], "v", champ.version)
print(pairs.head(8))
