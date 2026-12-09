"""Config, seeding, image cache, MLflow helpers."""
from __future__ import annotations
import hashlib
import json
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_cfg(path: str | Path | None = None) -> dict:
    path = path or os.environ.get("SOLARXAI_CONFIG", ROOT / "config.yaml")   # override lets tests use a scratch config
    with open(path) as f:
        return yaml.safe_load(f)


def out_dir(cfg) -> Path:
    p = ROOT / cfg["out_dir"]
    p.mkdir(parents=True, exist_ok=True)
    return p


def seed_everything(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_split(cfg) -> pd.DataFrame:
    return pd.read_csv(out_dir(cfg) / "splits.csv")


def split_fingerprint(df: pd.DataFrame) -> str:
    s = "\n".join(f"{r.rel_path}|{r.split}" for r in df.sort_values("rel_path").itertuples())
    return hashlib.md5(s.encode()).hexdigest()[:10]


def image_cache(cfg, df: pd.DataFrame, size: int) -> np.ndarray:
    """uint8 array [N,size,size,3] in the row order of `df` (cached on disk)."""
    import cv2
    from .data import load_rgb
    cache_dir = out_dir(cfg) / "cache"
    cache_dir.mkdir(exist_ok=True)
    f = cache_dir / f"imgs_{size}_{split_fingerprint(df)}.npy"
    if f.exists():
        return np.load(f)
    arr = np.stack([cv2.resize(load_rgb(Path(ROOT) / cfg["data_dir"] / p), (size, size), interpolation=cv2.INTER_AREA)
                    for p in df.rel_path])
    np.save(f, arr)
    return arr


def setup_mlflow(cfg):
    import mlflow
    uri = cfg["mlflow"]["tracking_uri"]
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = "sqlite:///" + str(ROOT / uri[len("sqlite:///"):])
        Path(uri[len("sqlite:///"):]).parent.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(uri)
    exp = mlflow.set_experiment(cfg["mlflow"]["experiment"])
    return mlflow, exp


def find_runs(cfg, filter_string: str):
    mlflow, exp = setup_mlflow(cfg)
    return mlflow.search_runs([exp.experiment_id], filter_string=filter_string, output_format="pandas")
