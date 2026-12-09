"""Stage A - data audit: class counts, sizes, unreadable files, duplicates, label conflicts."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from solarxai.common import ROOT, load_cfg, out_dir
from solarxai.data import audit, load_rgb

cfg = load_cfg()
od = out_dir(cfg)
fig_dir = od / "figures"
fig_dir.mkdir(exist_ok=True)
df, summary, cache = audit(ROOT / cfg["data_dir"], cfg["classes"], cfg["duplicates"])
df.to_csv(od / "audit_images.csv", index=False)
np.savez(od / "fingerprints.npz", hashes=cache["hashes"], thumbs=cache["thumbs"])
(od / "audit_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# class counts: raw vs unique
fig, ax = plt.subplots(figsize=(7, 3.4))
raw = df["class"].value_counts().reindex(cfg["classes"])
uni = df[df.is_rep]["class"].value_counts().reindex(cfg["classes"]).fillna(0)
x = np.arange(len(cfg["classes"]))
ax.bar(x - 0.2, raw.values, 0.4, label="as provided")
ax.bar(x + 0.2, uni.values, 0.4, label="unique")
ax.set_xticks(x)
ax.set_xticklabels(cfg["classes"], rotation=25, ha="right")
ax.set_ylabel("images")
ax.legend()
fig.tight_layout()
fig.savefig(fig_dir / "audit_class_counts.png", dpi=200)

# duplicate examples (largest clusters)
big = df[df.cluster_size > 1].groupby("cluster").size().sort_values(ascending=False).index[:4]
if len(big):
    fig, axs = plt.subplots(2, len(big), figsize=(2.6 * len(big), 5.2), squeeze=False)
    for j, c in enumerate(big):
        g = df[df.cluster == c]
        for i, (_, row) in enumerate(g.head(2).iterrows()):
            axs[i, j].imshow(load_rgb(ROOT / cfg["data_dir"] / row["rel_path"]))
            axs[i, j].set_title(f'{row["class"]} ({row["orig_split"]})', fontsize=8)
            axs[i, j].axis("off")
    fig.suptitle("Duplicate examples (top and bottom are copies)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "audit_duplicate_examples.png", dpi=200)

# contact sheet per class for a visual shortcut check (borders, watermarks, text overlays)
rng = np.random.default_rng(cfg["seed"])
fig, axs = plt.subplots(len(cfg["classes"]), 8, figsize=(14, 11))
for r, cname in enumerate(cfg["classes"]):
    pool = df[(df["class"] == cname) & df.is_rep]
    pick = pool.sample(min(8, len(pool)), random_state=int(rng.integers(1e6)))
    for c in range(8):
        axs[r, c].axis("off")
        if c < len(pick):
            axs[r, c].imshow(cv2.resize(load_rgb(ROOT / cfg["data_dir"] / pick.iloc[c].rel_path), (160, 160)))
    axs[r, 0].set_title(cname, fontsize=8, loc="left")
fig.tight_layout()
fig.savefig(fig_dir / "audit_contact_sheet.png", dpi=110)
