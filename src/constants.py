"""Project-wide constants for NIH ChestX-ray14."""
from __future__ import annotations

# Canonical order of the 14 thoracic findings in ChestX-ray14.
# Keep this order fixed everywhere: model outputs, metrics, and the RAG layer
# all index labels by this list.
LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Effusion",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pneumonia",
    "Pneumothorax",
    "Consolidation",
    "Edema",
    "Emphysema",
    "Fibrosis",
    "Pleural_Thickening",
    "Hernia",
]
NUM_LABELS = len(LABELS)
LABEL_TO_IDX = {label: i for i, label in enumerate(LABELS)}

# "No Finding" marks a study with none of the 14 findings (an all-zero target).
# It is NOT one of the 14 classes.
NO_FINDING = "No Finding"

# ImageNet normalization — pretrained ResNet/VGG backbones expect inputs
# normalized with these per-channel statistics.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
