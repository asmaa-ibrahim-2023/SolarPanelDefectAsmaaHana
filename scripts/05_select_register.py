"""Pick candidates on VALIDATION macro-F1 only, register them, mark champion / challenger."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd
from mlflow import MlflowClient
from solarxai.common import find_runs, load_cfg, out_dir, setup_mlflow

cfg = load_cfg()
mlflow, exp = setup_mlflow(cfg)
runs = find_runs(cfg, "tags.stage = 'final'")
assert not runs.empty, "run scripts 03 and 04 first"
runs = pd.DataFrame(dict(run_id=runs.run_id, family=runs["tags.family"], seed=runs["tags.seed"],
                         model_uri=runs["tags.model_uri"], val_macro_f1=runs["metrics.val_macro_f1"]))
agg = runs.groupby("family")["val_macro_f1"].agg(["mean", "std", "count"]).sort_values("mean", ascending=False)
print("validation macro-F1 per family (mean over seeds):\n", agg)
name = cfg["mlflow"]["registered_model"]
client = MlflowClient()
try:
    client.create_registered_model(name, description="Solar-panel condition classifier (6 classes). Versions = best-validation seed of each model family.")
except Exception:
    pass
versions = {}
for fam, g in runs.groupby("family"):
    best = g.sort_values("val_macro_f1", ascending=False).iloc[0]
    mv = client.create_model_version(name=name, source=best["model_uri"] if str(best["model_uri"]).startswith("models:/") else f"runs:/{best['run_id']}/model",
                                     run_id=best["run_id"] if not str(best["model_uri"]).startswith("models:/") else None,
                                     tags=dict(family=fam, seed=str(best["seed"]), run_id=best["run_id"],
                                               val_macro_f1=f"{best['val_macro_f1']:.4f}", mean_val_macro_f1=f"{agg.loc[fam, 'mean']:.4f}"))
    versions[fam] = mv.version
    print(f"registered {fam}: version {mv.version}")
ranked = [f for f in agg.index if f != "logreg_baseline"]
client.set_registered_model_alias(name, "champion", versions[ranked[0]])
client.set_registered_model_alias(name, "challenger", versions[ranked[1]])
if "logreg_baseline" in versions:
    client.set_registered_model_alias(name, "baseline", versions["logreg_baseline"])
print(f"champion = {ranked[0]} (v{versions[ranked[0]]}), challenger = {ranked[1]} (v{versions[ranked[1]]})")
agg.to_csv(out_dir(cfg) / "validation_ranking.csv")
