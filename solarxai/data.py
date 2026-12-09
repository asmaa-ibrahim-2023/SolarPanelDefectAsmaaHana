"""Data loading, duplicate detection and the leakage-safe split (stages A and B)."""
from __future__ import annotations
import re
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_NAMES = {"train": "train", "training": "train", "valid": "val", "val": "val",
               "validation": "val", "test": "test"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


def scan_dataset(root: str | Path, classes: list[str]) -> pd.DataFrame:
    """List every image. The class is the nearest parent folder whose name matches a class
    (case/hyphen-insensitive). `orig_split` records which provided folder it came from."""
    root = Path(root)
    cmap = {_norm(c): i for i, c in enumerate(classes)}
    rows, skipped = [], 0
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT or not p.is_file():
            continue
        parts = [_norm(x) for x in p.relative_to(root).parts[:-1]]
        cls = next((x for x in reversed(parts) if x in cmap), None)
        if cls is None:
            skipped += 1
            continue
        orig = next((SPLIT_NAMES[x] for x in parts if x in SPLIT_NAMES), "none")
        rows.append(dict(rel_path=str(p.relative_to(root)), label=cmap[cls],
                         **{"class": classes[cmap[cls]]}, orig_split=orig))
    if not rows:
        raise FileNotFoundError(f"No class-labelled images found under {root}")
    df = pd.DataFrame(rows)
    df.attrs["skipped"] = skipped
    return df


def load_rgb(path: str | Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


def phash64(rgb: np.ndarray) -> int:
    """64-bit perceptual hash: low-frequency DCT of a 32x32 grey copy (as in Phase 1)."""
    g = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g.astype(np.float32))[:8, :8].flatten()
    bits = d > np.median(d[1:])          # ignore the DC term when taking the median
    return int("".join("1" if b else "0" for b in bits), 2)


def compute_fingerprints(root: str | Path, rel_paths: list[str]):
    """Return (hashes uint64 [N], thumbs float32 [N,16,16,3], sizes [N,2], unreadable list)."""
    hashes, thumbs, sizes, bad = [], [], [], []
    for rp in rel_paths:
        try:
            rgb = load_rgb(Path(root) / rp)
        except Exception:
            bad.append(rp)
            rgb = np.zeros((32, 32, 3), np.uint8)
        hashes.append(phash64(rgb))
        thumbs.append(cv2.resize(rgb, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0)
        sizes.append(rgb.shape[:2][::-1])
    return np.array(hashes, dtype=np.uint64), np.stack(thumbs), np.array(sizes), bad


_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def _popcount(x: np.ndarray) -> np.ndarray:
    """Number of set bits per uint64 (np.bitwise_count needs numpy >= 2.0; this also works on older numpy)."""
    if hasattr(np, "bitwise_count"):
        return np.bitwise_count(x)
    return _LUT[np.ascontiguousarray(x).view(np.uint8).reshape(*x.shape, 8)].sum(-1)


def pair_matrices(hashes: np.ndarray, thumbs: np.ndarray, max_bits: int, max_mad: float):
    """Boolean N x N matrix: True where two images meet the two-stage duplicate rule."""
    ham = _popcount(hashes[:, None] ^ hashes[None, :]).astype(np.int16)
    cand = np.argwhere(np.triu(ham <= max_bits, k=1))
    match = np.zeros(ham.shape, bool)
    for i, j in cand:
        if np.abs(thumbs[i] - thumbs[j]).mean() <= max_mad:
            match[i, j] = match[j, i] = True
    return match, ham


def components(match: np.ndarray) -> np.ndarray:
    """Connected components of the duplicate graph (union-find)."""
    n = len(match)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i, j in np.argwhere(np.triu(match, k=1)):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri
    roots = np.array([find(i) for i in range(n)])
    _, comp = np.unique(roots, return_inverse=True)
    return comp


def audit(root: str | Path, classes: list[str], dup_cfg: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Stage A. Returns (per-image table, summary dict, cache dict with hashes/thumbs)."""
    df = scan_dataset(root, classes)
    hashes, thumbs, sizes, bad = compute_fingerprints(root, df.rel_path.tolist())
    df["width"], df["height"] = sizes[:, 0], sizes[:, 1]
    df["unreadable"] = df.rel_path.isin(bad)
    match, ham = pair_matrices(hashes, thumbs, dup_cfg["phash_max_bits"], dup_cfg["thumb_max_mad"])
    df["cluster"] = components(match)
    sz = df.groupby("cluster")["cluster"].transform("size")
    df["cluster_size"] = sz
    nlab = df.groupby("cluster")["label"].transform("nunique")
    df["label_conflict"] = nlab > 1
    # representative = first member, preferring images from the provided train folder
    prio = df.orig_split.map({"train": 0, "val": 1, "test": 2, "none": 3})
    order = df.assign(_p=prio).sort_values(["cluster", "_p", "rel_path"])
    reps = order.groupby("cluster").head(1).index
    df["is_rep"] = False
    df.loc[reps, "is_rep"] = True
    df.loc[df.label_conflict, "is_rep"] = False       # ambiguous labels are dropped entirely
    # leakage in the PROVIDED split: image whose duplicate lives in another provided split
    cross = np.zeros(len(df), bool)
    if (df.orig_split != "none").all():
        rank = df.orig_split.map({"train": 0, "val": 1, "test": 2})
        for c, g in df.groupby("cluster"):
            if g.orig_split.nunique() > 1:
                # every member that lives in a LATER provided split than the earliest copy is leaked data
                cross[g.index[rank[g.index] > rank[g.index].min()]] = True
    df["leaks_across_provided_split"] = cross
    summary = dict(
        n_images=len(df), n_unreadable=int(df.unreadable.sum()),
        n_clusters=int(df.cluster.nunique()),
        n_duplicates_removed=int(len(df) - df.cluster.nunique()),
        pct_duplicates=float(100 * (len(df) - df.cluster.nunique()) / len(df)),
        n_label_conflict_clusters=int(df[df.label_conflict].cluster.nunique()),
        n_unique_after_dedup=int(df.is_rep.sum()),
        provided_split_counts=df.orig_split.value_counts().to_dict(),
        provided_test_images_leaking=int(df[(df.orig_split == "test") & df.leaks_across_provided_split].shape[0]),
        provided_val_images_leaking=int(df[(df.orig_split == "val") & df.leaks_across_provided_split].shape[0]),
        n_images_in_label_conflict_clusters=int(df.label_conflict.sum()),
        dup_within_provided_train=int(((df.orig_split == "train") & ~df.is_rep & ~df.label_conflict & ~df.leaks_across_provided_split).sum()),
        classes_raw=df["class"].value_counts().to_dict(),
        classes_unique=df[df.is_rep]["class"].value_counts().to_dict(),
        skipped_files_without_class=int(df.attrs.get("skipped", 0)),
        size_min=[int(df.width.min()), int(df.height.min())],
        size_max=[int(df.width.max()), int(df.height.max())],
    )
    return df, summary, dict(hashes=hashes, thumbs=thumbs)


def make_split(df: pd.DataFrame, cache: dict, cfg: dict) -> pd.DataFrame:
    """Stage B. Group-aware, class-stratified 70/15/15 split of the unique images.

    Groups are built with a LOOSER duplicate rule, so look-alikes that slipped past the strict
    rule are forced into the same split. The split is fixed by `cfg['seed']`."""
    from sklearn.model_selection import StratifiedGroupKFold
    reps = df[df.is_rep].copy()
    idx = reps.index.to_numpy()
    match, _ = pair_matrices(cache["hashes"][idx], cache["thumbs"][idx],
                             cfg["duplicates"]["group_phash_bits"], cfg["duplicates"]["group_thumb_mad"])
    reps["group"] = components(match)
    n_folds = 20
    n_val = round(cfg["split"]["val"] * n_folds)
    n_test = round(cfg["split"]["test"] * n_folds)
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=cfg["seed"])
    fold = np.zeros(len(reps), int)
    for k, (_, te) in enumerate(skf.split(reps, reps.label, reps.group)):
        fold[te] = k
    reps["split"] = np.where(fold < n_test, "test", np.where(fold < n_test + n_val, "val", "train"))
    return reps.drop(columns=["unreadable"]).reset_index().rename(columns={"index": "audit_idx"})


def assert_no_leakage(split_df: pd.DataFrame, cache: dict, cfg: dict) -> dict:
    """Automatic leakage test: no pair of images in DIFFERENT splits may match either duplicate rule."""
    idx = split_df.audit_idx.to_numpy()
    h, t = cache["hashes"][idx], cache["thumbs"][idx]
    sp = split_df.split.to_numpy()
    out = {}
    for name, bits, mad in [("strict", cfg["duplicates"]["phash_max_bits"], cfg["duplicates"]["thumb_max_mad"]),
                            ("loose", cfg["duplicates"]["group_phash_bits"], cfg["duplicates"]["group_thumb_mad"])]:
        m, _ = pair_matrices(h, t, bits, mad)
        cross = m & (sp[:, None] != sp[None, :])
        out[f"cross_split_pairs_{name}"] = int(cross.sum() // 2)
    assert out["cross_split_pairs_strict"] == 0 and out["cross_split_pairs_loose"] == 0, out
    return out
