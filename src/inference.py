"""Inference helpers and checkpoint I/O shared by training, evaluation and the API."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
from omegaconf import OmegaConf
from tqdm import tqdm

from .constants import NUM_LABELS
from .models import build_model


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    loader,
    device: torch.device,
    use_amp: bool = True,
    progress: bool = True,
):
    """Run the model over a DataLoader, returning (y_true, y_prob, image_ids)."""
    model.eval()
    ys, ps, ids = [], [], []
    iterator = tqdm(loader, desc="infer", leave=False) if progress else loader
    amp_on = use_amp and device.type == "cuda"
    for images, labels, image_ids in iterator:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_on):
            logits = model(images)
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(labels.numpy())
        ids.extend(list(image_ids))
    return np.concatenate(ys), np.concatenate(ps), ids


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    cfg,
    thresholds: np.ndarray,
    metrics: dict,
    epoch: int,
) -> None:
    """Persist everything needed to reload and use the model later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_name": cfg.model.name,
            "num_classes": NUM_LABELS,
            "dropout": cfg.model.dropout,
            "thresholds": np.asarray(thresholds, dtype="float32"),
            "metrics": metrics,
            "epoch": epoch,
            "config": OmegaConf.to_container(cfg, resolve=True),
        },
        path,
    )


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> dict:
    return torch.load(Path(path), map_location=map_location, weights_only=False)


@torch.no_grad()
def predict_pil(model, image, image_size: int, device: torch.device, use_amp: bool = True) -> np.ndarray:
    """Run the model on a PIL image, returning a length-14 probability vector."""
    from .data.dataset import build_transforms

    transform = build_transforms(image_size, train=False, augment=False)
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    amp_on = use_amp and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, enabled=amp_on):
        logits = model(tensor)
    return torch.sigmoid(logits.float())[0].cpu().numpy()


@torch.no_grad()
def predict_image(
    model: torch.nn.Module,
    image_path: str,
    image_size: int,
    device: torch.device,
    use_amp: bool = True,
) -> np.ndarray:
    """Run the model on a single image file, returning a length-14 probability vector."""
    from PIL import Image

    return predict_pil(model, Image.open(image_path), image_size, device, use_amp)


def build_model_from_checkpoint(ckpt: dict, device: Optional[torch.device] = None):
    """Reconstruct a model from a checkpoint dict and load its weights."""
    model = build_model(
        name=ckpt["model_name"],
        num_classes=ckpt["num_classes"],
        pretrained=False,
        dropout=ckpt.get("dropout", 0.3),
    )
    model.load_state_dict(ckpt["model_state"])
    if device is not None:
        model.to(device)
    model.eval()
    return model
