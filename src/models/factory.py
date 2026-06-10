"""Model factory: build a backbone with a 14-way multi-label head.

All models output raw logits (no sigmoid) — the sigmoid is applied inside the
loss (BCEWithLogits) during training and explicitly at inference time.
"""
from __future__ import annotations

from torch import nn
from torchvision import models

from .custom_cnn import CustomCNN

SUPPORTED = ("resnet18", "vgg19", "custom_cnn")


def build_model(
    name: str,
    num_classes: int = 14,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> nn.Module:
    """Create a model by name with its classification head resized to ``num_classes``."""
    name = name.lower()

    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_features, num_classes))
        return model

    if name == "vgg19":
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vgg19(weights=weights)
        in_features = model.classifier[6].in_features
        model.classifier[6] = nn.Linear(in_features, num_classes)
        return model

    if name == "custom_cnn":
        return CustomCNN(num_classes=num_classes, dropout=dropout)

    raise ValueError(f"Unknown model '{name}'. Supported: {SUPPORTED}")


def get_gradcam_target_layer(model: nn.Module, name: str) -> nn.Module:
    """Return the last convolutional layer to hook for Grad-CAM."""
    name = name.lower()
    if name == "resnet18":
        return model.layer4[-1]          # last residual block
    if name == "vgg19":
        # last Conv2d in the feature extractor
        convs = [m for m in model.features if isinstance(m, nn.Conv2d)]
        return convs[-1]
    if name == "custom_cnn":
        # last conv inside the final block
        last_block = model.features[-1]
        convs = [m for m in last_block if isinstance(m, nn.Conv2d)]
        return convs[-1]
    raise ValueError(f"Unknown model '{name}'. Supported: {SUPPORTED}")


def get_backbone_parameters(model: nn.Module, name: str):
    """Yield backbone (non-head) parameters — used to optionally freeze them."""
    name = name.lower()
    if name == "resnet18":
        head = set(model.fc.parameters())
    elif name == "vgg19":
        head = set(model.classifier[6].parameters())
    elif name == "custom_cnn":
        head = set(model.classifier.parameters())
    else:
        raise ValueError(f"Unknown model '{name}'.")
    for p in model.parameters():
        if p not in head:
            yield p
