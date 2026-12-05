"""Training loop for blockage predictors."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import TrainConfig
from .data.features import build_window_index, make_loader, window_labels
from .metrics import average_precision, operating_point, roc_auc
from .models.net import build_model, count_parameters


@dataclass
class TrainResult:
    arch: str
    seed: int
    checkpoint: Path
    threshold: float
    n_params: int
    history: list[dict]
    val_metrics: dict
    train_seconds: float


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)


@torch.no_grad()
def predict_loader(model, loader, device: str = "cpu") -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    scores, labels = [], []
    for batch in loader:
        x = batch["x"].to(device)
        lead = batch["lead"].to(device)
        images = batch.get("images")
        if images is not None:
            images = images.to(device)
        logits, _ = model(x, lead, images)
        scores.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch["y"].numpy())
    if not scores:
        return np.zeros(0), np.zeros(0)
    return np.concatenate(scores), np.concatenate(labels)


def train_model(
    dataset,
    arch: str = "tcn",
    seed: int = 0,
    cfg: TrainConfig | None = None,
    out_dir: str | Path = "runs",
    device: str = "cpu",
    verbose: bool = True,
    max_epochs: int | None = None,
) -> TrainResult:
    """Train one model and freeze its operating threshold on validation."""
    cfg = cfg or TrainConfig()
    _set_seed(seed)
    history_len = int(dataset.manifest["config"]["labels"]["history_samples"])
    use_images = arch == "fusion"
    in_frames = int(dataset.manifest["config"]["render"]["fusion_frames"])
    if use_images and dataset.images is None:
        raise ValueError("fusion model requested but the dataset has no images")

    train_idx = build_window_index(
        dataset,
        "train",
        history=history_len,
        stride=cfg.stride,
        leads_ms="random",
        seed=seed,
        max_windows=cfg.max_train_windows,
        guard_db=float(dataset.manifest["config"]["labels"].get("guard_db", 6.0)),
    )
    val_idx = build_window_index(
        dataset,
        "val",
        history=history_len,
        stride=max(cfg.stride, 2),
        leads_ms=(100.0,),
        seed=seed + 1,
        max_windows=cfg.max_val_windows,
        guard_db=float(dataset.manifest["config"]["labels"].get("guard_db", 6.0)),
    )
    train_loader = make_loader(
        dataset,
        train_idx,
        history_len,
        use_images=use_images,
        batch_size=cfg.batch_size,
        shuffle=True,
    )
    val_loader = make_loader(
        dataset, val_idx, history_len, use_images=use_images, batch_size=cfg.batch_size
    )

    y_train, _ = window_labels(dataset, train_idx)
    pos = float(y_train.sum())
    neg = float(y_train.size - pos)
    pos_weight = torch.tensor([max(neg / max(pos, 1.0), 1.0)], dtype=torch.float32, device=device)

    model = build_model(arch, hidden=cfg.hidden, dropout=cfg.dropout, in_frames=in_frames).to(
        device
    )
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    epochs = int(max_epochs or cfg.epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    huber = nn.SmoothL1Loss(reduction="none")

    best_ap = -np.inf
    best_state = None
    best_epoch = -1
    hist: list[dict] = []
    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        running = 0.0
        n_batches = 0
        for batch in train_loader:
            x = batch["x"].to(device)
            lead = batch["lead"].to(device)
            y = batch["y"].to(device)
            images = batch.get("images")
            if images is not None:
                images = images.to(device)
            logits, tto_hat = model(x, lead, images)
            loss = bce(logits, y)
            tto = batch["tto"].to(device)
            mask = torch.isfinite(tto) & (y > 0.5)
            if mask.any():
                loss = (
                    loss
                    + cfg.aux_tto_weight * huber(tto_hat[mask] / 500.0, tto[mask] / 500.0).mean()
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += float(loss.detach())
            n_batches += 1
        sched.step()
        scores, labels = predict_loader(model, val_loader, device)
        ap = average_precision(labels, scores)
        auc = roc_auc(labels, scores)
        op = operating_point(labels, scores, cfg.target_fpr)
        hist.append(
            {
                "epoch": epoch,
                "train_loss": running / max(n_batches, 1),
                "val_ap": ap,
                "val_auc": auc,
                "val_tpr_at_fpr": op["tpr"],
            }
        )
        if verbose:
            print(
                f"  [{arch} seed={seed}] epoch {epoch + 1}/{epochs} "
                f"loss={running / max(n_batches, 1):.4f} val_AP={ap:.3f} "
                f"TPR@1%FPR={op['tpr']:.3f}",
                flush=True,
            )
        if ap > best_ap:
            best_ap = ap
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= cfg.early_stop_patience:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    scores, labels = predict_loader(model, val_loader, device)
    op = operating_point(labels, scores, cfg.target_fpr)
    val_metrics = {
        "ap": average_precision(labels, scores),
        "auc": roc_auc(labels, scores),
        "tpr_at_fpr": op["tpr"],
        "fpr": op["fpr"],
        "threshold": op["threshold"],
        "n_pos": op["n_pos"],
        "n_neg": op["n_neg"],
        "best_epoch": best_epoch,
    }

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = out / f"{arch}-seed{seed}.pt"
    payload = {
        "format_version": 1,
        "arch": arch,
        "hidden": cfg.hidden,
        "dropout": cfg.dropout,
        "history_samples": history_len,
        "n_beams": int(dataset.n_beams),
        "in_frames": in_frames,
        "threshold": op["threshold"],
        "target_fpr": cfg.target_fpr,
        "val_metrics": val_metrics,
        "train_config": {
            "epochs": epochs,
            "batch_size": cfg.batch_size,
            "lr": cfg.lr,
            "stride": cfg.stride,
            "seed": seed,
        },
        "dataset": {
            "name": dataset.manifest["name"],
            "config_hash": dataset.manifest["config_hash"],
            "provenance": dataset.manifest["provenance"]["kind"],
        },
        "state_dict": model.state_dict(),
    }
    torch.save(payload, ckpt)
    (out / f"{arch}-seed{seed}.json").write_text(
        json.dumps(
            {"history": hist, "val": val_metrics, "n_params": count_parameters(model)}, indent=2
        )
        + "\n",
        encoding="utf-8",
    )
    return TrainResult(
        arch=arch,
        seed=seed,
        checkpoint=ckpt,
        threshold=op["threshold"],
        n_params=count_parameters(model),
        history=hist,
        val_metrics=val_metrics,
        train_seconds=time.time() - t0,
    )
