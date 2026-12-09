"""Automatic leakage checks. Run with `pytest -q` after scripts 01-02."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import pytest
from solarxai.common import load_cfg, out_dir
from solarxai.data import assert_no_leakage, pair_matrices
from solarxai.train import class_weights

cfg = load_cfg()
od = out_dir(cfg)
needs_data = pytest.mark.skipif(not (od / "splits.csv").exists(), reason="run scripts/01_audit.py and 02_split.py first")


@needs_data
def test_no_duplicate_pair_crosses_splits():
    sp = pd.read_csv(od / "splits.csv")
    fp = np.load(od / "fingerprints.npz")
    out = assert_no_leakage(sp, dict(hashes=fp["hashes"], thumbs=fp["thumbs"]), cfg)
    assert out["cross_split_pairs_strict"] == 0


@needs_data
def test_splits_are_disjoint_and_stratified():
    sp = pd.read_csv(od / "splits.csv")
    assert sp.rel_path.is_unique
    assert set(sp.split) == {"train", "val", "test"}
    frac = sp.split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.70) < 0.04 and abs(frac["test"] - 0.15) < 0.04
    for c, g in sp.groupby("label"):        # every class present in every split
        assert set(g.split) == {"train", "val", "test"}


@needs_data
def test_label_conflicts_removed():
    sp = pd.read_csv(od / "splits.csv")
    assert not sp.label_conflict.any()


def test_class_weights_use_only_training_labels():
    w = class_weights(np.array([0] * 10 + [1] * 30), k=2)
    assert w[0] > w[1]
    assert abs(float(w[0]) - 40 / (2 * 10)) < 1e-6


def test_duplicate_rule_detects_exact_copy():
    h = np.array([5, 5, 2 ** 40], dtype=np.uint64)
    t = np.zeros((3, 16, 16, 3), np.float32)
    t[2] += 0.5
    m, _ = pair_matrices(h, t, 10, 0.01)
    assert m[0, 1] and not m[0, 2]
