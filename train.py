"""Deep-model training (stage E). Everything here sees TRAIN and VALIDATION data only."""
from __future__ import annotations
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

from .evalutil import metrics
from .models import build_model, count_params, forward_all

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def normalize(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [B,3,H,W] -> ImageNet-normalised float."""
    return (x_uint8.float() / 255.0 - MEAN.to(x_uint8.device)) / STD.to(x_uint8.device)


class ArrDS(Dataset):
    def __init__(self, x, y, train):
        self.x = torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()   # uint8
        self.y = torch.from_numpy(np.asarray(y)).long()
        self.aug = v2.Compose([v2.RandomHorizontalFlip(), v2.RandomVerticalFlip(),
                               v2.RandomRotation(15),
                               v2.ColorJitter(brightness=0.2, contrast=0.2)]) if train else None

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i]
        if self.aug is not None:
            x = self.aug(x)
        return x, self.y[i]


def class_weights(y_train, k=6):
    n = np.bincount(y_train, minlength=k).astype(float)
    return torch.tensor(len(y_train) / (k * n), dtype=torch.float32)   # inverse frequency (train only)


@torch.no_grad()
def predict_probs(model, x_uint8: np.ndarray, device, bs=64) -> np.ndarray:
    model.eval()
    xs = torch.from_numpy(x_uint8).permute(0, 3, 1, 2)
    out = []
    for i in range(0, len(xs), bs):
        out.append(torch.softmax(forward_all(model, normalize(xs[i:i + bs]).to(device).contiguous(memory_format=torch.channels_last)), 1).cpu())
    return torch.cat(out).numpy()


def _set_backbone_eval(model):
    head = set(id(p) for p in model.get_classifier().parameters())
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(id(p) in head for p in m.parameters()):
            m.eval()


def train_deep(family: str, x_tr, y_tr, x_va, y_va, cfg: dict, seed: int, lr_override: float | None = None,
               epochs_override: dict | None = None, log=None, device=None):
    """Train one model. Returns (model with best-val weights, history list, summary dict)."""
    from .common import seed_everything
    seed_everything(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    d = cfg["deep"]
    model = build_model(family, 6, pretrained=family != "cnn_scratch").to(device).to(memory_format=torch.channels_last)
    cw = class_weights(y_tr).to(device)
    crit = nn.CrossEntropyLoss(weight=cw, label_smoothing=d["label_smoothing"])
    g = torch.Generator().manual_seed(seed)
    tl = DataLoader(ArrDS(x_tr, y_tr, True), batch_size=d["batch_size"], shuffle=True, generator=g, drop_last=False)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    if family == "cnn_scratch":
        stages = [dict(name="all", lr=lr_override or d["scratch"]["lr"], epochs=(epochs_override or {}).get("e", d["scratch"]["epochs"]), freeze=False)]
    else:
        t = d["transfer"]
        stages = [dict(name="head", lr=t["lr1"], epochs=(epochs_override or {}).get("e1", t["epochs1"]), freeze=True),
                  dict(name="finetune", lr=lr_override or t["lr2"], epochs=(epochs_override or {}).get("e2", t["epochs2"]), freeze=False)]

    best = dict(f1=-1, state=None, epoch=-1)
    hist, bad, step, t0 = [], 0, 0, time.time()
    for st in stages:
        for p in model.parameters():
            p.requires_grad = not st["freeze"]
        if st["freeze"]:
            for p in model.get_classifier().parameters():
                p.requires_grad = True
        params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=st["lr"], weight_decay=d["weight_decay"])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, st["epochs"]))
        bad = 0
        for ep in range(st["epochs"]):
            model.train()
            if st["freeze"]:
                _set_backbone_eval(model)
            tot, n, correct = 0.0, 0, 0
            for xb, yb in tl:
                xb, yb = normalize(xb).to(device).contiguous(memory_format=torch.channels_last), yb.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                    logits = forward_all(model, xb)
                    loss = crit(logits, yb)
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                tot += loss.item() * len(yb)
                n += len(yb)
                correct += (logits.argmax(1) == yb).sum().item()
            sched.step()
            pv = predict_probs(model, x_va, device)
            vm = metrics(y_va, pv, prefix="val_")
            vloss = float(-np.log(np.clip(pv[np.arange(len(y_va)), y_va], 1e-8, 1)).mean())
            rec = dict(step=step, stage=st["name"], epoch=ep + 1, train_loss=tot / n, train_acc=correct / n,
                       val_loss=vloss, val_acc=vm["val_accuracy"], val_macro_f1=vm["val_macro_f1"])
            hist.append(rec)
            if log:   # per-epoch curves get an "epoch_" prefix so they never overwrite the best-checkpoint val_* summary
                log({f"epoch_{k}": v for k, v in rec.items() if isinstance(v, float)}, step)
            step += 1
            if vm["val_macro_f1"] > best["f1"]:
                best.update(f1=vm["val_macro_f1"], state=copy.deepcopy(model.state_dict()), epoch=step)
                bad = 0
            else:
                bad += 1
                if bad >= d["patience"]:
                    break
    model.load_state_dict(best["state"])
    pv = predict_probs(model, x_va, device)
    summary = dict(**metrics(y_va, pv, prefix="val_"), best_epoch=best["epoch"], train_time_min=(time.time() - t0) / 60,
                   params_m=count_params(model), device=device)
    return model, hist, summary, pv
