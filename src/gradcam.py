"""Grad-CAM explainability.

Grad-CAM highlights the image regions that most increased a class's score. It
hooks the last convolutional layer, weights its feature maps by the gradient of
the chosen class logit, and produces a coarse heatmap upsampled to the image.

For multi-label models we can produce a separate heatmap per predicted finding.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from .constants import IMAGENET_MEAN, IMAGENET_STD, LABELS
from .inference import build_model_from_checkpoint, load_checkpoint
from .models.factory import get_gradcam_target_layer
from .utils import get_device, get_logger

logger = get_logger()


class GradCAM:
    """Grad-CAM for a single target convolutional layer."""

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model
        self.activations = None
        self.gradients = None
        self._fwd = target_layer.register_forward_hook(self._save_activation)
        self._bwd = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inp, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_in, grad_out):
        self.gradients = grad_out[0].detach()

    def __call__(self, x: torch.Tensor, class_idx: int) -> np.ndarray:
        """Return a [H, W] heatmap in [0, 1] for ``class_idx`` given input ``x`` [1,3,H,W]."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[0, class_idx].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)     # GAP over spatial dims
        cam = (weights * self.activations).sum(dim=1, keepdim=True)  # weighted feature sum
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.cpu().numpy()

    def remove(self):
        self._fwd.remove()
        self._bwd.remove()


def _preprocess(image_path, size: int):
    """Return (model_input_tensor[1,3,H,W], display_image[H,W,3] in [0,1])."""
    img = Image.open(image_path).convert("RGB")
    resize = int(round(size * 1.14))
    display_tf = transforms.Compose([transforms.Resize(resize), transforms.CenterCrop(size)])
    display = np.asarray(display_tf(img)).astype("float32") / 255.0

    norm_tf = transforms.Compose([
        transforms.Resize(resize),
        transforms.CenterCrop(size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    tensor = norm_tf(img).unsqueeze(0)
    return tensor, display


def run_gradcam(
    cfg,
    checkpoint_path: str | Path,
    image_path: str | Path,
    out_path: str | Path | None = None,
    class_indices: list[int] | None = None,
    top_n: int = 3,
) -> Path:
    """Generate a Grad-CAM panel (original + top predicted findings) for one image."""
    device = get_device()
    ckpt = load_checkpoint(checkpoint_path, map_location=str(device))
    model = build_model_from_checkpoint(ckpt, device)
    target_layer = get_gradcam_target_layer(model, ckpt["model_name"])

    size = cfg.data.image_size
    tensor, display = _preprocess(image_path, size)
    tensor = tensor.to(device)

    with torch.no_grad():
        probs = torch.sigmoid(model(tensor).float())[0].cpu().numpy()

    if class_indices is None:
        class_indices = list(np.argsort(probs)[::-1][:top_n])

    cam_engine = GradCAM(model, target_layer)
    panels = [("Original", display, None)]
    for idx in class_indices:
        heatmap = cam_engine(tensor, int(idx))
        panels.append((f"{LABELS[idx]}\np={probs[idx]:.2f}", display, heatmap))
    cam_engine.remove()

    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 4))
    if len(panels) == 1:
        axes = [axes]
    for ax, (title, base, heat) in zip(axes, panels):
        ax.imshow(base)
        if heat is not None:
            ax.imshow(heat, cmap="jet", alpha=0.40)
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Grad-CAM — {ckpt['model_name']} — {Path(image_path).name}", fontsize=11)
    fig.tight_layout()

    if out_path is None:
        out_dir = Path(cfg.paths.reports_dir) / "figures" / "gradcam"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"gradcam_{Path(image_path).stem}.png"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    logger.info("Grad-CAM saved -> %s", out_path)
    return Path(out_path)
