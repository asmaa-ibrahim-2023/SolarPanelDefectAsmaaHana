"""Stage G - Grad-CAM on the registered CHAMPION model, test samples only.

Global view, local view (correct + misclassified), domain/shortcut checks and three sanity checks:
cascading randomisation, input-perturbation stability (+ cross-seed agreement) and a deletion (faithfulness) test."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from mlflow import MlflowClient
from solarxai.common import find_runs, image_cache, load_cfg, load_split, out_dir, setup_mlflow
from solarxai.gradcam import (border_share, cams_for, deletion_drop, mean_spearman, randomize_top, upsample)
from solarxai.train import normalize

cfg = load_cfg()
od = out_dir(cfg)
fd = od / "figures"
fd.mkdir(exist_ok=True)
mlflow, exp = setup_mlflow(cfg)
client = MlflowClient()
name = cfg["mlflow"]["registered_model"]
mv = client.get_model_version_by_alias(name, "champion")
fam, seed_champ = mv.tags["family"], mv.tags["seed"]
assert fam in ("resnet50", "efficientnet_b0", "cnn_scratch"), f"champion {fam} is not a CNN; Grad-CAM does not apply"
model = mlflow.pytorch.load_model(f"models:/{name}@champion").cpu().eval()
df = load_split(cfg)
te = (df.split == "test").to_numpy()
X = image_cache(cfg, df, cfg["img_size"])[te]
y = df.label.to_numpy()[te]
paths = df.rel_path[te].to_numpy()
cls = cfg["classes"]
S = cfg["img_size"]

cam, pred_t, probs = cams_for(model, X)
pred = pred_t.numpy()
conf = probs.max(1)
cam_up = upsample(cam, S)
ok = pred == y
print(f"champion {fam} (v{mv.version}, seed {seed_champ}): test accuracy {ok.mean():.3f} on {len(y)} images")


def overlay(img, c, alpha=0.45):
    h = plt.get_cmap("jet")(c)[..., :3]
    return np.clip((1 - alpha) * img / 255.0 + alpha * h, 0, 1)


res = dict(champion=fam, version=mv.version, seed=seed_champ, test_accuracy=float(ok.mean()))

# ---------------- global view ----------------
fig, axs = plt.subplots(2, 6, figsize=(13, 5))
bs = border_share(cam_up)
area_share = 1 - (1 - 2 * 0.10) ** 2
glob = {}
for k, cname in enumerate(cls):
    sel = y == k
    axs[0, k].imshow(cam_up[sel].mean(0), cmap="jet", vmin=0, vmax=1)
    axs[0, k].set_title(f"{cname}\nmean Grad-CAM (n={sel.sum()})", fontsize=8)
    axs[0, k].axis("off")
    axs[1, k].hist(bs[sel], bins=10, range=(0, 1), color="grey")
    axs[1, k].axvline(area_share, color="r", ls="--", lw=1)
    axs[1, k].set_title("border share of heat", fontsize=8)
    glob[cname] = dict(mean_border_share=float(bs[sel].mean()), median_border_share=float(np.median(bs[sel])))
fig.suptitle(f"Global view: {fam} - average heat map per true class (top) and share of heat in the outer 10% frame (bottom; red = area share {area_share:.2f})", fontsize=9)
fig.tight_layout()
fig.savefig(fd / "xai_global.png", dpi=170)
plt.close(fig)
res["global"] = glob
res["border_share_overall"] = float(bs.mean())
res["border_area_share"] = area_share

# ---------------- local view ----------------
rows = []
for k in range(6):
    corr = np.where((y == k) & ok)[0]
    corr = corr[np.argsort(-conf[corr])][:2]
    wrong = np.where((y == k) & ~ok)[0][:2]
    rows.append(list(corr) + list(wrong))
fig, axs = plt.subplots(6, 4, figsize=(9.5, 14))
for r, idxs in enumerate(rows):
    for c in range(4):
        ax = axs[r, c]
        ax.axis("off")
        if c < len(idxs):
            i = idxs[c]
            ax.imshow(overlay(X[i], cam_up[i]))
            good = ok[i]
            ax.set_title(f"true {cls[y[i]]}\npred {cls[pred[i]]} ({conf[i]:.2f})", fontsize=7, color="green" if good else "red")
fig.suptitle("Local view: Grad-CAM of the predicted class (green = correct, red = misclassified)", fontsize=10)
fig.tight_layout()
fig.savefig(fd / "xai_local_by_class.png", dpi=150)
plt.close(fig)

wrong = np.where(~ok)[0]
nw = min(len(wrong), 20)
if nw:
    cols = 5
    rws = int(np.ceil(nw / cols))
    fig, axs = plt.subplots(rws, cols, figsize=(2.6 * cols, 2.9 * rws), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, i in zip(axs.ravel(), wrong[:nw]):
        ax.imshow(overlay(X[i], cam_up[i]))
        ax.set_title(f"true {cls[y[i]]}\npred {cls[pred[i]]} ({conf[i]:.2f})", fontsize=7, color="red")
    fig.suptitle("All misclassified test images (up to 20) with Grad-CAM of the predicted class", fontsize=9)
    fig.tight_layout()
    fig.savefig(fd / "xai_misclassified.png", dpi=150)
    plt.close(fig)
pd.DataFrame(dict(rel_path=paths[wrong], true=np.array(cls)[y[wrong]], pred=np.array(cls)[pred[wrong]],
                  confidence=conf[wrong], border_share=bs[wrong])).to_csv(od / "xai_misclassified.csv", index=False)
res["border_share_correct"] = float(bs[ok].mean())
res["border_share_wrong"] = float(bs[~ok].mean()) if (~ok).any() else None

# ---------------- sanity check 1: cascading randomisation ----------------
_, n_blocks = randomize_top(model, 1)
casc = []
torch.manual_seed(0)
for nb in range(1, n_blocks + 1):
    m_r, _ = randomize_top(model, nb)
    c_r, _, p_r = cams_for(m_r.eval(), X, target=pred_t)
    mu, sd = mean_spearman(cam, c_r)
    casc.append(dict(randomised_top_blocks=nb, spearman_mean=mu, spearman_std=sd))
    print(f"randomise last {nb}/{n_blocks} layers/blocks: rho = {mu:.3f}")
res["cascading_randomisation"] = casc

# ---------------- sanity check 2: stability under small input changes ----------------
rng = np.random.default_rng(0)
pert = {
    "gaussian noise (sd 0.03)": np.clip(X + rng.normal(0, 0.03 * 255, X.shape), 0, 255).astype(np.uint8),
    "brightness x1.15": np.clip(X * 1.15, 0, 255).astype(np.uint8),
    "shift 8 px": np.roll(X, 8, axis=2),
}
stab = {}
for nm, Xp in pert.items():
    c_p, _, p_p = cams_for(model, Xp, target=pred_t)
    if nm.startswith("shift"):
        c_ref = np.roll(upsample(cam, S), 8, axis=2)
        c_cmp = upsample(c_p, S)
        mu, sd = mean_spearman(c_ref[:, ::4, ::4], c_cmp[:, ::4, ::4])
    else:
        mu, sd = mean_spearman(cam, c_p)
    stab[nm] = dict(spearman_mean=mu, spearman_std=sd, prediction_unchanged=float((p_p.argmax(1) == pred).mean()))
    print(f"stability {nm}: rho = {mu:.3f}, same prediction {stab[nm]['prediction_unchanged']:.2f}")
perm = rng.permutation(len(X))
mu, sd = mean_spearman(cam, cam[perm])
stab["reference: heat map of a different image"] = dict(spearman_mean=mu, spearman_std=sd)
res["stability"] = stab

# cross-seed agreement (other seeds of the champion family, same target class)
runs = find_runs(cfg, f"tags.stage = 'final' and tags.family = '{fam}'")
agree = {}
for _, r in runs.iterrows():
    if str(r["tags.seed"]) == str(seed_champ):
        continue
    m2 = mlflow.pytorch.load_model(r["tags.model_uri"]).cpu().eval()
    c2, _, _ = cams_for(m2, X, target=pred_t)
    mu, sd = mean_spearman(cam, c2)
    agree[f"seed {r['tags.seed']}"] = dict(spearman_mean=mu, spearman_std=sd)
    print(f"cross-seed agreement vs seed {r['tags.seed']}: rho = {mu:.3f}")
res["cross_seed_agreement"] = agree

# ---------------- sanity check 3: deletion (faithfulness) ----------------
dele = []
for frac in (0.1, 0.2, 0.3, 0.5):
    d_cam = deletion_drop(model, X, cam_up, pred_t, frac, "cam")
    d_rnd = np.mean([deletion_drop(model, X, cam_up, pred_t, frac, "random", seed=s) for s in range(3)], axis=0)
    dele.append(dict(fraction_removed=frac, drop_cam_top=float(d_cam.mean()), drop_random=float(d_rnd.mean())))
    print(f"deletion {frac:.0%}: drop CAM-top {d_cam.mean():.3f} vs random {d_rnd.mean():.3f}")
res["deletion"] = dele

fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
ax[0].errorbar([c["randomised_top_blocks"] for c in casc], [c["spearman_mean"] for c in casc],
               yerr=[c["spearman_std"] for c in casc], marker="o", capsize=3)
ax[0].axhline(0, color="grey", lw=0.8)
ax[0].set_xlabel("layers/blocks re-initialised (from the output side)"); ax[0].set_ylabel("Spearman rho vs trained model"); ax[0].set_title("Cascading randomisation (should fall towards 0)", fontsize=9)
labels = list(stab.keys())
ax[1].barh(range(len(labels)), [stab[l]["spearman_mean"] for l in labels], xerr=[stab[l]["spearman_std"] for l in labels], capsize=3)
ax[1].set_yticks(range(len(labels))); ax[1].set_yticklabels([l.replace("reference: ", "ref: ") for l in labels], fontsize=7)
ax[1].set_xlabel("Spearman rho"); ax[1].set_title("Stability", fontsize=9)
ax[2].plot([d["fraction_removed"] * 100 for d in dele], [d["drop_cam_top"] for d in dele], marker="o", label="remove Grad-CAM top patches")
ax[2].plot([d["fraction_removed"] * 100 for d in dele], [d["drop_random"] for d in dele], marker="s", label="remove random patches")
ax[2].set_xlabel("% of patches removed"); ax[2].set_ylabel("drop in predicted-class probability"); ax[2].legend(fontsize=7); ax[2].set_title("Deletion test", fontsize=9)
fig.tight_layout()
fig.savefig(fd / "xai_sanity_checks.png", dpi=170)
plt.close(fig)

(od / "xai_summary.json").write_text(json.dumps(res, indent=2))
with mlflow.start_run(run_name=f"gradcam-{fam}-champion") as run:
    mlflow.set_tags(dict(stage="xai", family=fam, champion_version=str(mv.version)))
    mlflow.log_params(dict(method="Grad-CAM", target="predicted class", n_test_images=len(y), model_alias="champion"))
    mlflow.log_metrics(dict(border_share=res["border_share_overall"], deletion20_cam=dele[1]["drop_cam_top"],
                            deletion20_random=dele[1]["drop_random"], randomisation_all_rho=casc[-1]["spearman_mean"],
                            noise_rho=stab["gaussian noise (sd 0.03)"]["spearman_mean"]))
    for f in ["xai_global.png", "xai_local_by_class.png", "xai_misclassified.png", "xai_sanity_checks.png"]:
        if (fd / f).exists():
            mlflow.log_artifact(str(fd / f))
    mlflow.log_artifact(str(od / "xai_summary.json"))
print(json.dumps({k: v for k, v in res.items() if k in ("champion", "test_accuracy", "border_share_overall", "border_area_share")}, indent=2))
