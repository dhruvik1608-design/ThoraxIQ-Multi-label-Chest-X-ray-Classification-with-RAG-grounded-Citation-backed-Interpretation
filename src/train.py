"""Training loop: AMP, MLflow tracking, per-label threshold tuning, best-checkpoint saving.

Selection metric is validation **mean AUROC** (the project's primary metric).
After each epoch we re-tune per-label thresholds on the validation set and store
them in the checkpoint so evaluation/inference use a consistent decision rule.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from .config import resolve_path
from .constants import NUM_LABELS
from .data.dataset import build_dataloaders, compute_pos_weight
from .inference import collect_predictions, save_checkpoint
from .losses import build_loss
from .metrics import find_best_thresholds, per_label_auroc, thresholded_metrics
from .models import build_model
from .models.factory import get_backbone_parameters
from .utils import count_parameters, get_device, get_logger, set_seed

logger = get_logger()


# --------------------------------------------------------------------------- #
# Experiment tracking (MLflow), with a no-op fallback                          #
# --------------------------------------------------------------------------- #
class Tracker:
    def __init__(self, cfg):
        self.enabled = cfg.tracking.backend == "mlflow"
        self.mlflow = None
        if self.enabled:
            import mlflow

            self.mlflow = mlflow
            mlruns = resolve_path(cfg.paths.mlruns_dir)
            mlruns.mkdir(parents=True, exist_ok=True)
            mlflow.set_tracking_uri(mlruns.as_uri())
            mlflow.set_experiment(cfg.tracking.experiment_name)
            run_name = cfg.tracking.run_name or f"{cfg.model.name}_{cfg.loss.type}"
            mlflow.start_run(run_name=run_name)

    def log_params(self, params: dict):
        if self.enabled:
            self.mlflow.log_params(params)

    def log_metrics(self, metrics: dict, step: int):
        if self.enabled:
            self.mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path):
        if self.enabled and Path(path).exists():
            self.mlflow.log_artifact(str(path))

    def end(self):
        if self.enabled:
            self.mlflow.end_run()


# --------------------------------------------------------------------------- #
# Optimizer / scheduler / freezing                                            #
# --------------------------------------------------------------------------- #
def _build_optimizer(model, cfg):
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(params, lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)


def _build_scheduler(optimizer, cfg):
    sched = cfg.train.scheduler.lower()
    if sched == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.train.epochs)
    if sched == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    return None


def _set_backbone_requires_grad(model, name: str, requires_grad: bool):
    for p in get_backbone_parameters(model, name):
        p.requires_grad = requires_grad


# --------------------------------------------------------------------------- #
# One epoch                                                                   #
# --------------------------------------------------------------------------- #
def _train_one_epoch(model, loader, criterion, optimizer, scaler, device, use_amp, grad_clip):
    from tqdm import tqdm

    model.train()
    running, seen = 0.0, 0
    for images, labels, _ in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, labels)
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        scaler.step(optimizer)
        scaler.update()
        running += loss.item() * images.size(0)
        seen += images.size(0)
    return running / max(seen, 1)


# --------------------------------------------------------------------------- #
# Full training run                                                           #
# --------------------------------------------------------------------------- #
def train(cfg) -> Path:
    set_seed(cfg.seed)
    device = get_device()
    logger.info("Device: %s", device)

    train_loader, val_loader, _ = build_dataloaders(cfg)
    pos_weight = compute_pos_weight(resolve_path(cfg.paths.splits_dir) / "train.csv").to(device)

    model = build_model(cfg.model.name, NUM_LABELS, cfg.model.pretrained, cfg.model.dropout)
    model.to(device)
    logger.info("Model '%s': %.2fM trainable params", cfg.model.name, count_parameters(model) / 1e6)

    criterion = build_loss(cfg, pos_weight)
    use_amp = bool(cfg.train.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    optimizer = _build_optimizer(model, cfg)
    scheduler = _build_scheduler(optimizer, cfg)

    tracker = Tracker(cfg)
    tracker.log_params({
        "model": cfg.model.name,
        "pretrained": cfg.model.pretrained,
        "loss": cfg.loss.type,
        "use_pos_weight": cfg.loss.use_pos_weight,
        "batch_size": cfg.data.batch_size,
        "image_size": cfg.data.image_size,
        "lr": cfg.train.lr,
        "epochs": cfg.train.epochs,
        "optimizer": cfg.train.optimizer,
        "scheduler": cfg.train.scheduler,
        "seed": cfg.seed,
    })

    ckpt_dir = resolve_path(cfg.paths.checkpoints_dir)
    best_path = ckpt_dir / f"{cfg.model.name}_best.pt"
    reports_dir = resolve_path(cfg.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    frozen = False
    if cfg.train.freeze_backbone_epochs > 0:
        _set_backbone_requires_grad(model, cfg.model.name, False)
        frozen = True
        logger.info("Backbone frozen for %d warmup epoch(s).", cfg.train.freeze_backbone_epochs)

    best_auroc, patience, history = -1.0, 0, []
    for epoch in range(1, cfg.train.epochs + 1):
        if frozen and epoch > cfg.train.freeze_backbone_epochs:
            _set_backbone_requires_grad(model, cfg.model.name, True)
            frozen = False
            logger.info("Unfroze backbone at epoch %d.", epoch)

        t0 = time.time()
        train_loss = _train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp, cfg.train.grad_clip
        )

        y_true, y_prob, _ = collect_predictions(model, val_loader, device, use_amp)
        mean_auroc = float(np.nanmean(per_label_auroc(y_true, y_prob)))
        thresholds = find_best_thresholds(y_true, y_prob)
        thr_m = thresholded_metrics(y_true, y_prob, thresholds)

        if scheduler is not None:
            if cfg.train.scheduler.lower() == "plateau":
                scheduler.step(mean_auroc)
            else:
                scheduler.step()

        lr = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_mean_auroc": mean_auroc,
            "val_micro_f1": thr_m["micro_f1"],
            "val_macro_f1": thr_m["macro_f1"],
            "lr": lr,
        }
        history.append(row)
        tracker.log_metrics({k: v for k, v in row.items() if k != "epoch"}, step=epoch)
        logger.info(
            "epoch %02d | loss %.4f | val mAUROC %.4f | microF1 %.3f | %.0fs",
            epoch, train_loss, mean_auroc, thr_m["micro_f1"], time.time() - t0,
        )

        if mean_auroc > best_auroc:
            best_auroc = mean_auroc
            patience = 0
            save_checkpoint(best_path, model, cfg, thresholds,
                            {"val_mean_auroc": mean_auroc, **thr_m}, epoch)
            logger.info("  -> saved best checkpoint (mAUROC %.4f)", mean_auroc)
        else:
            patience += 1
            if cfg.train.early_stop_patience and patience >= cfg.train.early_stop_patience:
                logger.info("Early stopping at epoch %d (no val improvement).", epoch)
                break

    hist_csv = reports_dir / f"{cfg.model.name}_history.csv"
    pd.DataFrame(history).to_csv(hist_csv, index=False)
    tracker.log_artifact(best_path)
    tracker.log_artifact(hist_csv)
    tracker.end()
    logger.info("Training done. Best val mean AUROC %.4f -> %s", best_auroc, best_path)
    return best_path
