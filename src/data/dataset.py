"""PyTorch Dataset, transforms, and DataLoader construction.

Notes on augmentation: chest radiographs have a fixed laterality (the heart sits
on the patient's left), so we deliberately AVOID horizontal flips. We use only
medically plausible jitter: small rotations, mild crops, and brightness/contrast
changes that mimic exposure differences between machines.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from ..config import resolve_path
from ..constants import IMAGENET_MEAN, IMAGENET_STD, LABELS
from ..utils import get_logger

logger = get_logger()


def build_transforms(image_size: int, train: bool, augment: bool) -> transforms.Compose:
    """Return the preprocessing pipeline for a split."""
    resize = int(round(image_size * 1.14))  # resize a bit larger, then crop
    normalize = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    if train and augment:
        return transforms.Compose([
            transforms.Resize(resize),
            transforms.RandomCrop(image_size),
            transforms.RandomRotation(7),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            normalize,
        ])
    return transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ])


class ChestXrayDataset(Dataset):
    """Multi-label chest X-ray dataset backed by a split CSV.

    Each item is ``(image_tensor[3,H,W], label_vector[14], image_index_str)``.
    Grayscale X-rays are replicated to 3 channels so pretrained RGB backbones work.
    """

    def __init__(self, csv_path: str | Path, transform: transforms.Compose):
        self.df = pd.read_csv(resolve_path(str(csv_path)))
        self.transform = transform
        self.labels = self.df[LABELS].values.astype("float32")
        self.paths = self.df["path"].values
        self.ids = self.df["Image Index"].values

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        image = Image.open(self.paths[idx]).convert("RGB")
        image = self.transform(image)
        label = torch.from_numpy(self.labels[idx])
        return image, label, str(self.ids[idx])


def compute_pos_weight(train_csv: str | Path) -> torch.Tensor:
    """pos_weight[c] = (#negatives / #positives) for class c.

    Passed to BCEWithLogitsLoss to counter severe class imbalance: rare findings
    get up-weighted so the model is not rewarded for always predicting 'absent'.
    """
    df = pd.read_csv(resolve_path(str(train_csv)))
    pos = df[LABELS].sum().values.astype("float32")
    neg = len(df) - pos
    pos = pos.clip(min=1.0)  # avoid divide-by-zero for empty classes
    return torch.tensor(neg / pos, dtype=torch.float32)


def build_dataloaders(cfg):
    """Construct train/val/test DataLoaders from the split CSVs."""
    splits_dir = resolve_path(cfg.paths.splits_dir)
    for name in ("train", "val", "test"):
        if not (splits_dir / f"{name}.csv").exists():
            raise FileNotFoundError(
                f"{name}.csv missing in {splits_dir}. Run scripts/02_make_splits.py first."
            )

    size, augment = cfg.data.image_size, cfg.data.augment
    train_ds = ChestXrayDataset(splits_dir / "train.csv", build_transforms(size, True, augment))
    val_ds = ChestXrayDataset(splits_dir / "val.csv", build_transforms(size, False, False))
    test_ds = ChestXrayDataset(splits_dir / "test.csv", build_transforms(size, False, False))

    common = dict(
        batch_size=cfg.data.batch_size,
        num_workers=cfg.data.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=cfg.data.num_workers > 0,
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, shuffle=False, **common)
    test_loader = DataLoader(test_ds, shuffle=False, **common)
    logger.info("Loaders: train=%d val=%d test=%d", len(train_ds), len(val_ds), len(test_ds))
    return train_loader, val_loader, test_loader
