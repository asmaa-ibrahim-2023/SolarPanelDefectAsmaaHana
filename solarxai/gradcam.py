"""Grad-CAM (Selvaraju et al., 2017) written out in full so every step can be explained in the discussion."""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

from .train import normalize


def gradcam(model, x_norm: torch.Tensor, target: torch.Tensor | None = None):
    """x_norm: normalised batch [B,3,H,W]. Returns (cam [B,h,w] in 0..1 at feature resolution, target, probs)."""
    model.eval()
    for p in model.parameters():
        p.requires_grad_(True)
    x_norm = x_norm.contiguous(memory_format=torch.channels_last)
    feats = model.forward_features(x_norm)            # last convolutional feature maps A^k
    feats.retain_grad()
    logits = model.forward_head(feats)
    probs = torch.softmax(logits, 1).detach()
    if target is None:
        target = logits.argmax(1)
    model.zero_grad(set_to_none=True)
    logits.gather(1, target[:, None]).sum().backward()
    w = feats.grad.mean((2, 3), keepdim=True)        # alpha_k = global-average of dy_c/dA^k
    cam = F.relu((w * feats).sum(1)).detach()        # ReLU(sum_k alpha_k A^k)
    cam = cam / (cam.flatten(1).max(1)[0][:, None, None] + 1e-8)
    return cam, target, probs


def cams_for(model, x_uint8: np.ndarray, target=None, bs=16):
    xs = torch.from_numpy(x_uint8).permute(0, 3, 1, 2)
    cams, tg, pr = [], [], []
    for i in range(0, len(xs), bs):
        t = None if target is None else target[i:i + bs]
        c, t, p = gradcam(model, normalize(xs[i:i + bs]), t)
        cams.append(c); tg.append(t); pr.append(p)
    return torch.cat(cams).numpy(), torch.cat(tg), torch.cat(pr).numpy()


def upsample(cam: np.ndarray, size: int) -> np.ndarray:
    t = torch.from_numpy(cam)[:, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[:, 0].numpy()


def mean_spearman(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Mean/std over images of the Spearman rank correlation between two sets of heatmaps."""
    r = []
    for x, y in zip(a.reshape(len(a), -1), b.reshape(len(b), -1)):
        if x.std() < 1e-9 or y.std() < 1e-9:
            r.append(0.0)       # a constant map carries no ranking information
        else:
            r.append(spearmanr(x, y)[0])
    return float(np.mean(r)), float(np.std(r))


def _units(model):
    """Parameterised layers from input to output, one level finer than the top-level children:
    a Sequential child with several parameterised parts (timm EfficientNet `blocks`, the scratch CNN `features`)
    is split into those parts, so the cascade goes stage by stage instead of 'whole backbone at once'."""
    has_p = lambda mod: any(True for _ in mod.parameters())
    out = []
    for _, c in model.named_children():
        if not has_p(c):
            continue
        kids = [k for k in c.children() if has_p(k)] if isinstance(c, torch.nn.Sequential) else []
        out.extend(kids if len(kids) > 1 else [c])
    return out


def randomize_top(model, n_units: int):
    """Cascading randomisation (Adebayo et al., 2018): re-initialise the last n parameterised units (output side first)."""
    m = copy.deepcopy(model)
    units = _units(m)
    for c in units[len(units) - n_units:]:
        for sub in c.modules():
            if hasattr(sub, "reset_parameters"):
                sub.reset_parameters()
            if hasattr(sub, "reset_running_stats"):
                sub.reset_running_stats()
    return m, len(units)


def border_share(cam_up: np.ndarray, frac: float = 0.10) -> np.ndarray:
    """Share of heat-map energy in the outer frame (width = frac of the side). Area share is 1-(1-2*frac)^2."""
    n = cam_up.shape[-1]
    b = int(round(frac * n))
    inner = cam_up[:, b:n - b, b:n - b].reshape(len(cam_up), -1).sum(1)
    total = cam_up.reshape(len(cam_up), -1).sum(1) + 1e-8
    return 1 - inner / total


@torch.no_grad()
def deletion_drop(model, x_uint8: np.ndarray, cam_up: np.ndarray, target: torch.Tensor, frac: float,
                  mode: str, patch: int = 16, seed: int = 0) -> np.ndarray:
    """Drop in the predicted-class probability after grey-ing out `frac` of the 16x16 patches,
    chosen by Grad-CAM score ('cam') or at random ('random')."""
    rng = np.random.default_rng(seed)
    n = x_uint8.shape[1] // patch
    xs = torch.from_numpy(x_uint8).permute(0, 3, 1, 2).clone()
    base = torch.softmax(model.forward_head(model.forward_features(normalize(xs).contiguous(memory_format=torch.channels_last))), 1)
    base = base.gather(1, target[:, None])[:, 0]
    k = max(1, int(round(frac * n * n)))
    for i in range(len(xs)):
        score = cam_up[i].reshape(n, patch, n, patch).mean((1, 3)).ravel()
        idx = np.argsort(-score)[:k] if mode == "cam" else rng.choice(n * n, k, replace=False)
        for j in idx:
            r, c = divmod(int(j), n)
            xs[i, :, r * patch:(r + 1) * patch, c * patch:(c + 1) * patch] = 124   # ~ImageNet mean grey
    after = torch.softmax(model.forward_head(model.forward_features(normalize(xs).contiguous(memory_format=torch.channels_last))), 1)
    return (base - after.gather(1, target[:, None])[:, 0]).numpy()
