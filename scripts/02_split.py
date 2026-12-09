"""Stage B - group-aware stratified split of the unique images, then an automatic leakage test."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from solarxai.common import ROOT, load_cfg, out_dir, setup_mlflow, split_fingerprint
from solarxai.data import assert_no_leakage, make_split

cfg = load_cfg()
od = out_dir(cfg)
df = pd.read_csv(od / "audit_images.csv")
fp = np.load(od / "fingerprints.npz")
cache = dict(hashes=fp["hashes"], thumbs=fp["thumbs"])
if cfg.get("smoke_n"):      # tiny subsample, ONLY for pipeline smoke tests
    keep = df[df.is_rep].groupby("class").head(cfg["smoke_n"]).index
    df = df.copy(); df["is_rep"] = df.index.isin(keep)
sp = make_split(df, cache, cfg)
leak = assert_no_leakage(sp, cache, cfg)
sp.to_csv(od / "splits.csv", index=False)
tab = sp.pivot_table(index="class", columns="split", values="rel_path", aggfunc="count").reindex(cfg["classes"])[["train", "val", "test"]]
tab["total"] = tab.sum(axis=1)
tab.loc["Total"] = tab.sum()
tab.to_csv(od / "split_table.csv")
print(tab)
print("leakage test:", leak)
(od / "split_summary.json").write_text(json.dumps(dict(counts=tab.astype(int).to_dict(), leakage=leak, seed=cfg["seed"]), indent=2))
# MLflow: one 'data' run records exactly which images went where, so every model run can be traced to this split
mlflow, exp = setup_mlflow(cfg)
with mlflow.start_run(run_name=f"data-split-{split_fingerprint(sp)}"):
    mlflow.set_tags(dict(stage="data", kind="data"))
    mlflow.log_params(dict(split_seed=cfg["seed"], split_fingerprint=split_fingerprint(sp), n_unique=len(sp),
                           **{f"n_{k}": int((sp.split == k).sum()) for k in ("train", "val", "test")},
                           phash_max_bits=cfg["duplicates"]["phash_max_bits"], thumb_max_mad=cfg["duplicates"]["thumb_max_mad"],
                           group_phash_bits=cfg["duplicates"]["group_phash_bits"], group_thumb_mad=cfg["duplicates"]["group_thumb_mad"]))
    mlflow.log_metrics(leak)
    try:
        mlflow.log_input(mlflow.data.from_pandas(sp[["rel_path", "class", "label", "split"]], name="pv-panel-defect-unique",
                                                 source=str(cfg["data_dir"])), context="split")
    except Exception as e:      # dataset logging is optional metadata; never block the pipeline on it
        print("dataset logging skipped:", e)
    for f in ["splits.csv", "split_table.csv", "audit_summary.json"]:
        mlflow.log_artifact(str(od / f))
    mlflow.log_artifact(str(ROOT / "config.yaml"))
    for f in sorted((od / "figures").glob("audit_*.png")):
        mlflow.log_artifact(str(f), artifact_path="figures")
