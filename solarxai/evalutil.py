"""Metrics shared by validation, test and reporting code."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support,
                             roc_auc_score)


def metrics(y_true, probs, n_classes=6, prefix=""):
    y_true = np.asarray(y_true)
    pred = probs.argmax(1)
    out = {f"{prefix}accuracy": float(accuracy_score(y_true, pred)),
           f"{prefix}macro_f1": float(f1_score(y_true, pred, average="macro", labels=range(n_classes), zero_division=0))}
    try:
        out[f"{prefix}roc_auc_macro_ovr"] = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro",
                                                                 labels=list(range(n_classes))))
    except ValueError:
        out[f"{prefix}roc_auc_macro_ovr"] = float("nan")
    p, r, f, _ = precision_recall_fscore_support(y_true, pred, labels=range(n_classes), zero_division=0)
    for k in range(n_classes):
        out[f"{prefix}recall_c{k}"] = float(r[k])
        out[f"{prefix}precision_c{k}"] = float(p[k])
        out[f"{prefix}f1_c{k}"] = float(f[k])
    return out


def conf_mat(y_true, probs, n_classes=6):
    return confusion_matrix(y_true, probs.argmax(1), labels=range(n_classes))


def bootstrap_ci(y_true, probs, fn, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        vals.append(fn(y_true[i], probs[i]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))
