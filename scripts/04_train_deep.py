"""Stage E for deep models: CNN from scratch, ResNet-50, EfficientNet-B0. Train + validation only."""
import argparse
import sys
import tempfile
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from solarxai.common import image_cache, load_cfg, load_split, out_dir, setup_mlflow, split_fingerprint
from solarxai.models import FAMILIES, _USED as WEIGHTS_USED
from solarxai.train import train_deep

ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="final", choices=["tune", "final"])
ap.add_argument("--families", nargs="+", default=FAMILIES)
ap.add_argument("--seeds", nargs="+", type=int, default=None)
ap.add_argument("--lr", type=float, default=None, help="override lr (stage-2 lr for transfer, lr for scratch)")
ap.add_argument("--epochs", type=int, default=None, help="smoke-test only: caps every stage")
args = ap.parse_args()
cfg = load_cfg()
df = load_split(cfg)
fp = split_fingerprint(df)
X = image_cache(cfg, df, cfg["img_size"])
y = df.label.to_numpy()
tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
mlflow, exp = setup_mlflow(cfg)
torch.set_num_threads(max(1, torch.get_num_threads()))


def best_tuning_run(family):
    runs = mlflow.search_runs([exp.experiment_id], filter_string=f"tags.stage = 'tune' and tags.family = '{family}'")
    if runs.empty:
        return None
    return runs.sort_values("metrics.val_macro_f1", ascending=False).iloc[0]


for family in args.families:
    if args.stage == "tune":
        g = cfg["deep"]["tune_grid"]
        plan = [(lr, cfg["seed"]) for lr in (g["scratch_lr"] if family == "cnn_scratch" else g["transfer_lr2"])]
    else:
        best = best_tuning_run(family)
        lr = args.lr or (float(best["params.lr"]) if best is not None else None)
        seeds = list(args.seeds or cfg["train_seeds"])
        if best is not None and cfg["seed"] in seeds and not args.lr:
            # the winning tuning run IS the seed-42 final run: promote it instead of training twice
            mlflow.MlflowClient().set_tag(best["run_id"], "stage", "final")
            print(f"{family}: promoted tuning run {best['run_id'][:8]} (lr={lr}, val macro-F1 {best['metrics.val_macro_f1']:.3f}) to final seed {cfg['seed']}")
            seeds.remove(cfg["seed"])
        plan = [(lr, s) for s in seeds]
    for lr, seed in plan:
        d = cfg["deep"]
        base_lr = d["scratch"]["lr"] if family == "cnn_scratch" else d["transfer"]["lr2"]
        lr_used = lr or base_lr
        eo = None
        if args.epochs:
            eo = dict(e=args.epochs, e1=args.epochs, e2=args.epochs)
        with mlflow.start_run(run_name=f"{family}-lr{lr_used}-s{seed}") as run:
            mlflow.set_tags(dict(stage=args.stage, family=family, kind="deep", seed=str(seed)))
            mlflow.log_params(dict(family=family, seed=seed, lr=lr_used, img_size=cfg["img_size"], batch_size=d["batch_size"],
                                   optimizer="AdamW", weight_decay=d["weight_decay"], label_smoothing=d["label_smoothing"],
                                   class_weights="inverse-frequency (train)", augmentation="hflip,vflip,rot15,brightness/contrast0.2",
                                   pretrained=family != "cnn_scratch", patience=d["patience"], split_fingerprint=fp,
                                   n_train=int(tr.sum()), n_val=int(va.sum())))
            model, hist, summ, pv = train_deep(family, X[tr], y[tr], X[va], y[va], cfg, seed, lr_override=lr_used,
                                               epochs_override=eo,
                                               log=lambda m, s: mlflow.log_metrics(m, step=s))
            mlflow.log_metrics({k: v for k, v in summ.items() if isinstance(v, float)})
            mlflow.log_param("pretrained_weights", WEIGHTS_USED.get(family, "none (random init)"))
            h = pd.DataFrame(hist)
            with tempfile.TemporaryDirectory() as t:
                h.to_csv(Path(t) / "history.csv", index=False)
                mlflow.log_artifact(str(Path(t) / "history.csv"))
                fig, ax = plt.subplots(1, 2, figsize=(8, 3))
                ax[0].plot(h.train_acc, label="train acc")
                ax[0].plot(h.val_acc, label="val acc")
                ax[0].plot(h.val_macro_f1, "--", label="val macro-F1")
                ax[0].legend(fontsize=7)
                ax[0].set_xlabel("epoch (all stages)")
                ax[1].plot(h.train_loss, label="train loss")
                ax[1].plot(h.val_loss, label="val loss")
                ax[1].legend(fontsize=7)
                ax[1].set_xlabel("epoch (all stages)")
                fig.tight_layout()
                fig.savefig(Path(t) / "curves.png", dpi=150)
                mlflow.log_artifact(str(Path(t) / "curves.png"))
                plt.close(fig)
                torch.save(model.state_dict(), Path(t) / "w.pt")
                mlflow.log_metric("model_size_mb", (Path(t) / "w.pt").stat().st_size / 1e6)
            info = mlflow.pytorch.log_model(model.cpu(), name="model", serialization_format="pickle")
            mlflow.set_tag("model_uri", info.model_uri)
            print(f"{family} lr={lr_used} seed={seed}: val macro-F1 {summ['val_macro_f1']:.3f}  acc {summ['val_accuracy']:.3f}  "
                  f"{summ['train_time_min']:.1f} min on {summ['device']}")
